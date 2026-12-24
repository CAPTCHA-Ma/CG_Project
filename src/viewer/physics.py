"""Role 1 tetrahedra -> role 2 VBD with role 3 contacts -> viewer surfaces."""

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from src.collision import (
    add_plane_collision,
    add_regularized_coulomb_friction_for_vertex,
    add_sphere_sphere_for_vertex,
    find_spatial_hash_neighbors,
    make_contact_batch,
    make_device_contact,
    make_sdf_query_from_mesh_data,
)
from src.collision.proxies import make_surface_proxies
from src.collision.sdf_gpu import make_sdf_device_contact
from src.collision.sphere_contacts import (
    SphereProxyData, make_sphere_contact_batch, make_sphere_device_contact,
)
from src.geometry import compute_rest_state, extract_boundary_surface, greedy_coloring
from src.geometry.test_meshes import make_icosphere
from src.solver import StableNeoHookean, VBD_Solver

from .core import Body, Grab


MATERIALS = {
    "soft": StableNeoHookean(35, 140),
    "standard": StableNeoHookean(120, 480),
    "firm": StableNeoHookean(480, 1920),
}
GROUND_K = 1800.0
GROUND_MU = 0.32
GROUND_EPS = 0.15
PROXY_RADIUS = 0.32
PROXY_INSET = 0.25


@dataclass
class StepMetrics:
    search_ns: int = 0
    contact_ns: int = 0
    solver_ns: int = 0
    readback_ns: int = 0
    surface_ns: int = 0
    candidate_pairs: int = 0
    active_pairs: int = 0
    ground_contacts: int = 0
    batch_position_readbacks: int = 0


@dataclass
class ContactCounter:
    metrics: StepMetrics
    accumulator: object

    def add_force_hessian(self, vertex, force, hessian):
        self.metrics.active_pairs += 1
        self.accumulator.add_force_hessian(vertex, force, hessian)


def sphere_mesh(center, radius, subdivisions=1):
    # A convex sphere admits a compact tet fan without an external mesher.
    points, faces = make_icosphere(radius, subdivisions=subdivisions)
    vertices = np.vstack((np.zeros(3), points)) + center
    tets = np.column_stack((np.zeros(len(faces), dtype=int), faces + 1))
    inv, volumes, tets = compute_rest_state(vertices, tets)
    colors, _ = greedy_coloring(tets, len(vertices))
    return dict(vertices=vertices, tets=tets, Dm_inv=inv, W=volumes, colors=colors,
                **extract_boundary_surface(vertices, tets))


class Solid(Body):
    """One solver per body keeps material changes independent."""

    def __init__(self, mesh, name, color, stiffness, backend):
        self.rest = np.array(mesh["vertices"], dtype=float)
        # Raw models are often centered at the origin, straddling the floor.
        if self.rest[:, 1].min() < 0:
            self.rest[:, 1] += 0.1 * np.ptp(self.rest[:, 1]) - self.rest[:, 1].min()
        self.surface = np.asarray(mesh["surface_indices"])
        faces = np.asarray(mesh["surface_F"])
        for indices, ndim, limit in ((self.surface, 1, len(self.rest)), (faces, 2, len(self.surface))):
            if (indices.ndim != ndim or not indices.size or indices.dtype.kind not in "iu"
                    or indices.min() < 0 or indices.max() >= limit):
                raise ValueError("Invalid surface_indices or surface_F in mesh archive")
        if faces.shape[1] != 3 or len(np.unique(self.surface)) != len(self.surface):
            raise ValueError("Expected triangles and unique surface vertex indices")
        material = MATERIALS[stiffness]
        self.solver = VBD_Solver.from_mesh_data(
            mesh, mu=material.mu, lambda_=material.lambda_, damping=0.008, backend=backend,
        )
        # Lumped masses at the solver's default density of 1 kg/m³.
        self.masses = np.zeros(len(self.rest))
        np.add.at(self.masses, mesh["tets"].ravel(), np.repeat(mesh["W"] / 4, 4))
        points = self.rest[self.surface]
        self.radius = np.linalg.norm(points - points.mean(axis=0), axis=1).max()
        super().__init__(name, points, faces, np.zeros_like(points), color,
                         float(self.masses.sum()), stiffness, tet_count=len(mesh["tets"]))
        self.proxies = make_surface_proxies(points, faces)
        self.reset()

    @property
    def center(self):
        return np.average(self.x, axis=0, weights=self.masses)

    @property
    def velocity(self):
        return np.average(self.v, axis=0, weights=self.masses)

    def reset(self):
        self.x = self.rest.copy()
        self.v = np.zeros_like(self.x)
        self.sync()

    def sync(self):
        self.positions[:] = self.x[self.surface]
        self.velocities[:] = self.v[self.surface]

    def grab_forces(self, grab: Grab):
        i = self.surface[grab.vertex]
        # Distribute a bounded spring over a material patch, even after deformation.
        r2 = np.sum((self.rest - self.rest[i]) ** 2, axis=1)
        weights = self.masses * (0.05 + np.exp(-r2 / (0.45 * self.radius) ** 2))
        weights /= weights.sum()
        accel = 300 * (grab.target - self.x[i]) - 24 * (weights @ self.v)
        accel *= min(1.0, 65 / max(np.linalg.norm(accel), 1e-8))
        return weights[:, None] * self.mass * accel

    def advance(self, gravity, grab, dt, iterations, host_contact, device_contact, metrics=None,
                *, ground_counts=None):
        self.solver.material = MATERIALS[self.stiffness]
        forces = self.grab_forces(grab) if grab and grab.body is self else None
        # Combined callbacks can count ground forces before adding sphere forces.
        if ground_counts is None:
            ground_counts = []
            if metrics is not None and device_contact is not None:
                device_contact = count_device_ground(device_contact, ground_counts)
        if metrics is not None:
            start = perf_counter_ns()
        x, v = self.solver.step(self.x, self.v, dt, gravity=gravity, iterations=iterations,
                                external_forces=forces, contact_batch=host_contact,
                                device_contact=device_contact)
        if metrics is not None:
            # The CUDA solver synchronizes its final finite-state check before returning.
            metrics.solver_ns += perf_counter_ns() - start
        if self.solver.backend == "cuda":
            if metrics is not None:
                start = perf_counter_ns()
            x, v = x.get(), v.get()
            if metrics is not None:
                metrics.readback_ns += perf_counter_ns() - start
        self.x, self.v = x, v
        if ground_counts:
            import cupy as cp

            metrics.ground_contacts += int(cp.stack(ground_counts).sum().get())
        if metrics is not None:
            start = perf_counter_ns()
        self.sync()
        if metrics is not None:
            metrics.surface_ns += perf_counter_ns() - start


def ground_contact(x, vertices, accumulator, previous, dt):
    touching = vertices[x[vertices, 1] < 0]
    if len(touching):
        add_plane_collision(x, touching, accumulator, k=GROUND_K)
        for i in touching:
            add_regularized_coulomb_friction_for_vertex(
                i, x, previous, dt, (0, 1, 0), accumulator, friction_mu=GROUND_MU,
                normal_load=-GROUND_K * x[i, 1], eps_u=GROUND_EPS,
            )


def sphere_contacts(solids, dt, gravity, metrics=None, *, proxy_model="adaptive",
                    device=False, friction=0., eps=GROUND_EPS, counts=None, grab=None):
    """Freeze the other spheres at a common prediction, independent of solve order."""
    centers, offsets, radii_by_body, bounds = [], [], [], []
    for solid in solids:
        points = solid.positions + dt * solid.velocities + dt**2 * np.asarray(gravity)
        if grab is not None and grab.body is solid:
            forces = solid.grab_forces(grab)
            points += dt**2 * forces[solid.surface] / solid.masses[solid.surface, None]
        if proxy_model == "legacy":
            surface_offset = PROXY_INSET * (points.mean(axis=0) - points)
            radii = np.full(len(points), PROXY_RADIUS * solid.radius)
        else:
            surface_offset = solid.proxies.offsets(points)
            radii = solid.proxies.radius
        offset = np.zeros_like(solid.x)
        offset[solid.surface] = surface_offset
        offsets.append(offset)
        centers.append(points + surface_offset)
        radii_by_body.append(radii)
        r = radii[:, None]
        bounds.append(((centers[-1] - r).min(axis=0), (centers[-1] + r).max(axis=0)))

    # Only hash proxies inside another body's expanded bounding box.
    candidates = [np.zeros(len(p), dtype=bool) for p in centers]
    for a, b in combinations(range(len(solids)), 2):
        for i, j in ((a, b), (b, a)):
            lo, hi = bounds[j]
            r = radii_by_body[i][:, None]
            candidates[i] |= ((r[:, 0] > 0)
                              & np.all((centers[i] >= lo - r) & (centers[i] <= hi + r), axis=1))
    if sum(mask.any() for mask in candidates) < 2:
        return [None] * len(solids)

    proxies = np.vstack([p[mask] for p, mask in zip(centers, candidates)])
    owners = np.repeat(np.arange(len(solids)), [mask.sum() for mask in candidates])
    radii = np.concatenate([r[mask] for r, mask in zip(radii_by_body, candidates)])
    weights = None
    if proxy_model == "adaptive":
        weights = np.concatenate([s.proxies.weight[mask] for s, mask in zip(solids, candidates)])
    neighbors = find_spatial_hash_neighbors(proxies, radii)
    callbacks = []
    start = 0
    if device or friction:
        return shared_contacts(solids, candidates, offsets, proxies, owners, radii, weights,
                               neighbors, metrics, device, friction, eps, counts)
    for index, solid in enumerate(solids):
        pairs = {}
        n = len(solid.x)
        vertices = solid.surface[candidates[index]]
        for local, vertex in enumerate(vertices):
            others = [n + j for j in neighbors[start + local] if owners[j] != index]
            if others:
                pairs[vertex] = others
        if metrics is not None:
            metrics.candidate_pairs += sum(map(len, pairs.values()))
        callbacks.append(proxy_contact(solid, proxies, radii, pairs, offsets[index],
                                       radii_by_body[index], weights, metrics)
                         if pairs else None)
        start += len(vertices)
    return callbacks


def shared_contacts(solids, candidates, offsets, proxies, owners, radii, weights,
                    neighbors, metrics, device, friction, eps, counts):
    """Map independent solver batches into one frozen, global proxy snapshot."""
    pairs = [(i, j) for i, row in enumerate(neighbors) for j in row
             if i < j and owners[i] != owners[j]]
    if not pairs:
        return [None] * len(solids)
    if metrics is not None:
        metrics.candidate_pairs += 2 * len(pairs)
    if device:
        import cupy as xp
    else:
        xp = np

    starts = np.cumsum([0] + [len(s.x) for s in solids[:-1]])
    vertices = np.concatenate([base + s.surface[mask] for base, s, mask
                               in zip(starts, solids, candidates)])
    # Apply normal insets to centers, not radii. Freeze the same offset at
    # both time levels so its change does not add artificial slip velocity.
    data = SphereProxyData(vertices, owners, np.concatenate([np.flatnonzero(m) for m in candidates]),
                           radii, np.zeros_like(radii), np.ones_like(radii) if weights is None
                           else weights, geometric_weights=True)
    build = make_sphere_device_contact if device else make_sphere_contact_batch
    contact = build(data, pairs=pairs, k_normal=650., friction_mu=friction,
                    eps_u=eps, active_counts=counts)
    # Proxy centers from the host hash are float64 even for float32 solvers.
    # Preserve them exactly for the color-batch penetration recheck.
    old = np.vstack([s.x + offset for s, offset in zip(solids, offsets)]).astype(proxies.dtype, copy=False)
    predicted = old.copy()
    predicted[vertices] = proxies
    previous = xp.asarray(old)
    points = xp.asarray(predicted)
    contact.prepare_step(points, previous)

    def bind(base, offset):
        shift = xp.asarray(offset)

        def update(x, batch):
            indices = batch + base
            points[indices] = x[batch] + shift[batch]
            return indices

        def gpu(x, batch, unused_previous, dt):
            return contact(points, update(x, batch), previous, dt)

        def cpu(x, batch, accumulator, unused_previous, dt):
            class LocalAccumulator:
                def add_force_hessian(self, vertex, force, hessian):
                    accumulator.add_force_hessian(vertex - base, force, hessian)

            contact(points, update(x, batch), LocalAccumulator(), previous, dt)

        return gpu if device else cpu

    involved = set(owners[np.asarray(pairs).ravel()])
    return [bind(int(base), offset) if i in involved else None
            for i, (base, offset) in enumerate(zip(starts, offsets))]


def proxy_contact(solid, proxies, radii, pairs, offset, surface_radii, weights, metrics=None):
    # The first n slots use solver indices. Neighbors reference the read-only tail.
    points = np.vstack((solid.x, proxies))
    local_radii = np.zeros(len(solid.x))
    local_radii[solid.surface] = surface_radii
    sizes = np.r_[local_radii, radii]
    pair_weights = None
    if weights is not None:
        local_weights = np.zeros(len(solid.x))
        local_weights[solid.surface] = solid.proxies.weight
        pair_weights = np.r_[local_weights, weights]

    def callback(x, vertices, accumulator, previous, dt):
        pair_accumulator = accumulator
        if metrics is not None:
            pair_accumulator = ContactCounter(metrics, accumulator)
        for i in vertices:
            if i in pairs:
                points[i] = x[i] + offset[i]
                add_sphere_sphere_for_vertex(i, pairs[i], points, sizes, pair_accumulator,
                                             k=650, weights=pair_weights)

    return callback


def combine_contacts(first, second):
    if first is None:
        return second
    if second is None:
        return first

    def callback(x, vertices, accumulator, previous, dt):
        first(x, vertices, accumulator, previous, dt)
        second(x, vertices, accumulator, previous, dt)

    return callback


def timed_contact(contact, metrics, *, cuda):
    def callback(x, vertices, accumulator, previous, dt):
        start = perf_counter_ns()
        if cuda:
            # The CUDA solver copies one current position snapshot per host callback.
            metrics.batch_position_readbacks += 1
        else:
            metrics.ground_contacts += np.count_nonzero(x[vertices, 1] < 0)
        contact(x, vertices, accumulator, previous, dt)
        metrics.contact_ns += perf_counter_ns() - start

    return callback


def count_device_ground(contact, counts):
    def callback(x, vertices, previous, dt):
        force, hessian = contact(x, vertices, previous, dt)
        counts.append((force[:, 1] > 0).sum())
        return force, hessian

    return callback


def device_contacts(ground, sphere, obstacle, ground_counts, events):
    import cupy as cp

    extra = [cb for cb in (sphere, obstacle) if cb is not None]

    def combined(x, vertices, previous, dt):
        force, hessian = ground(x, vertices, previous, dt)
        if events is not None:
            ground_counts.append(cp.count_nonzero(force[:, 1] > 0))
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
        for cb in extra:
            f, h = cb(x, vertices, previous, dt)
            # Match the host path: round each contribution to solver precision
            # before adding it to the ground response.
            force += f.astype(x.dtype, copy=False)
            hessian += h.astype(x.dtype, copy=False)
        if events is not None:
            end.record()
            events.append((start, end))
        return force, hessian

    return combined


class VBDSimulation:
    dt = 1 / 60
    max_steps_per_frame = 1

    def __init__(self, mesh=None, *, backend="cpu", iterations=2, obstacle=None,
                 subdivisions=1, single_sphere=False, proxy_model="adaptive",
                 sphere_friction=0., sphere_eps=GROUND_EPS, host_spheres=False):
        if not np.isfinite(sphere_friction) or sphere_friction < 0:
            raise ValueError("sphere_friction must be finite and nonnegative")
        if not np.isfinite(sphere_eps) or sphere_eps <= 0:
            raise ValueError("sphere_eps must be finite and positive")
        self.sphere_friction = sphere_friction
        self.sphere_eps = sphere_eps
        self.device_spheres = backend == "cuda" and not host_spheres
        if proxy_model not in ("adaptive", "legacy"):
            raise ValueError("proxy_model must be 'adaptive' or 'legacy'")
        self.proxy_model = proxy_model
        self.iterations = iterations
        self.label = f"VBD / {backend.upper()}"
        self.device_ground = None
        self.solids = []
        if mesh is not None:
            with np.load(mesh, allow_pickle=False) as archive:
                self.solids.append(Solid(archive, Path(mesh).stem, (0.2, 0.4, 0.91),
                                         "standard", backend))
        else:
            spheres = [
                ((-1.15, 1.24, 0.08), 0.88, (0.20, 0.40, 0.91), "standard"),
                ((-0.15, 2.76, -0.18), 0.69, (0.99, 0.42, 0.23), "soft"),
                ((1.44, 0.85, 0.23), 0.62, (0.57, 0.39, 0.90), "firm"),
            ]
            if single_sphere:
                spheres = spheres[:1]
            for i, (center, radius, color, stiffness) in enumerate(spheres):
                self.solids.append(Solid(sphere_mesh(center, radius, subdivisions), f"Sphere {i + 1:02}",
                                         color, stiffness, backend))
        self.bodies = list(self.solids)
        if backend == "cuda":
            self.device_ground = make_device_contact(
                plane_y=0.0, k_plane=GROUND_K, plane_friction_mu=GROUND_MU, plane_eps_u=GROUND_EPS,
            )
        self.device_obstacle = None
        self.obstacle_contact = None
        if obstacle is not None:
            with np.load(obstacle, allow_pickle=False) as archive:
                if backend == "cuda":
                    self.device_obstacle = make_sdf_device_contact(
                        archive, friction_mu=0.32, upload_dtype=np.float32)
                else:
                    query = make_sdf_query_from_mesh_data(archive)
                    self.obstacle_contact = make_contact_batch(sdf_query=query, friction_mu=0.32)
                points = archive["vertices"][archive["surface_indices"]]
                self.bodies.append(Body(Path(obstacle).stem, points, archive["surface_F"],
                                        np.zeros_like(points), (0.4, 0.65, 0.75), 0, dynamic=False))

    def reset(self):
        for solid in self.solids:
            solid.reset()

    def step(self, gravity, grab, *, metrics=None):
        counts = [] if metrics is not None else None
        events = [] if metrics is not None else None
        if len(self.solids) > 1:
            if metrics is not None:
                start = perf_counter_ns()
            contacts = sphere_contacts(self.solids, self.dt, gravity, metrics,
                                       proxy_model=self.proxy_model, device=self.device_spheres,
                                       friction=self.sphere_friction, eps=self.sphere_eps,
                                       counts=counts, grab=grab)
            if metrics is not None:
                if self.device_spheres and any(contacts):
                    import cupy as cp
                    cp.cuda.get_current_stream().synchronize()
                metrics.search_ns += perf_counter_ns() - start
        else:
            contacts = [None]
        for solid, proxy in zip(self.solids, contacts):
            cuda = self.device_ground is not None
            sphere = proxy if self.device_spheres else None
            host = None if self.device_spheres else proxy
            if not cuda:
                host = combine_contacts(ground_contact, host)
            host = combine_contacts(host, self.obstacle_contact)
            if metrics is not None and host is not None:
                host = timed_contact(host, metrics, cuda=cuda)
            device = self.device_ground
            ground_counts = None
            if sphere is not None or self.device_obstacle is not None:
                ground_counts = [] if metrics is not None else None
                device = device_contacts(device, sphere, self.device_obstacle, ground_counts, events)
            solid.advance(gravity, grab, self.dt, self.iterations, host, device, metrics,
                          ground_counts=ground_counts)
        if events:
            import cupy as cp
            metrics.contact_ns += round(sum(cp.cuda.get_elapsed_time(a, b)
                                            for a, b in events) * 1e6)
        if counts:
            if self.device_spheres:
                import cupy as cp
                metrics.active_pairs += int(cp.stack(counts).sum().get())
            else:
                metrics.active_pairs += sum(counts)
