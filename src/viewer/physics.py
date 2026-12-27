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
    SphereProxyData, make_sphere_contact_batch,
)
from src.geometry import compute_rest_state, extract_boundary_surface, greedy_coloring
from src.geometry.test_meshes import make_icosphere
from src.solver import StableNeoHookean, VBD_Solver

from .core import Body, Grab, SPHERE_LEVELS, SUBSTEPS


MATERIALS = {
    # Offline pour: low shear resistance with a larger volume penalty.
    "gel": StableNeoHookean(25, 1100),
    "soft": StableNeoHookean(35, 140),
    "standard": StableNeoHookean(120, 480),
    "firm": StableNeoHookean(480, 1920),
}
GROUND_K = 1800.0
GROUND_MU = 0.32
GROUND_EPS = 0.15
AUTO_ITERATIONS = {80: 2, 320: 5, 1280: 12}
LOCAL_GRAB_SHARE = 0.2
GRAB_SPEED = 7.0
GRAB_ACCEL = 65.0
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
    device_reads: int = 0
    read_bytes: int = 0
    device_writes: int = 0
    write_bytes: int = 0

    def read(self, size, count=1):
        self.device_reads += count
        self.read_bytes += size * count

    def write(self, size, count=1):
        self.device_writes += count
        self.write_bytes += size * count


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

    def __init__(self, mesh, name, color, stiffness, backend, *, resident=True, fixed_vertices=()):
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
            min_j=mesh.get("min_j", 1e-6),
            material_scale=mesh.get("material_scale"),
            fixed_vertices=fixed_vertices,
        )
        # Lumped masses at the solver's default density of 1 kg/m鲁.
        self.masses = np.zeros(len(self.rest))
        np.add.at(self.masses, mesh["tets"].ravel(), np.repeat(mesh["W"] / 4, 4))
        points = self.rest[self.surface]
        self.radius = np.linalg.norm(points - points.mean(axis=0), axis=1).max()
        super().__init__(name, points, faces, np.zeros_like(points), color,
                         float(self.masses.sum()), stiffness, tet_count=len(mesh["tets"]))
        self.proxies = make_surface_proxies(points, faces)
        self.proxy_diameter = 2 * float(self.proxies.radius.mean())
        self.xp = np
        self.fixed_mask = None
        self.host_surface = self.surface
        if backend == "cuda" and resident:
            import cupy as cp

            self.xp = cp
            self.rest = cp.asarray(self.rest)
            self.surface = cp.asarray(self.surface, dtype=cp.int32)
            self.masses = cp.asarray(self.masses)
            if self.solver._fixed.any():
                self.fixed_mask = self.solver._cuda._fixed
        self.reset()

    @property
    def center(self):
        return self._center if self.xp is not np else np.average(self.x, axis=0, weights=self.masses)

    @property
    def velocity(self):
        return self._velocity if self.xp is not np else np.average(self.v, axis=0, weights=self.masses)

    def reset(self):
        self.x = self.rest.copy()
        self.v = self.xp.zeros_like(self.x)
        self.sync()

    def sync(self, metrics=None):
        if self.xp is np:
            self.positions[:] = self.x[self.surface]
            self.velocities[:] = self.v[self.surface]
            return
        # Pack both surface fields and the mass-weighted means in one transfer.
        cp = self.xp
        state = cp.concatenate((self.x, self.v), axis=1)
        means = (self.masses[:, None] * state).sum(axis=0) / self.mass
        packet = cp.vstack((state[self.surface], means)).get()
        self.positions[:] = packet[:-1, :3]
        self.velocities[:] = packet[:-1, 3:]
        self._center, self._velocity = packet[-1, :3], packet[-1, 3:]
        if metrics is not None:
            metrics.read(packet.nbytes)

    def grab_forces(self, grab: Grab):
        xp = self.xp
        i = self.host_surface[grab.vertex]
        target = xp.asarray(grab.target)
        # Use live state even when display readback is disabled. A dent at the
        # picked vertex must not cancel the spring moving the whole body.
        mass = self.masses[:, None]
        center = (mass * self.x).sum(axis=0) / self.mass
        velocity = (mass * self.v).sum(axis=0) / self.mass
        if grab.center_offset is None:
            grab.center_offset = self.x[i] - center

        def spring(error, speed):
            # Limit only the velocity requested by the mouse, never the state.
            desired = (300 / 24) * error
            desired *= xp.minimum(1.0, GRAB_SPEED / xp.maximum(xp.linalg.norm(desired), 1e-8))
            accel = 24 * (desired - speed)
            return accel * xp.minimum(1.0, GRAB_ACCEL / xp.maximum(xp.linalg.norm(accel), 1e-8))

        bulk = mass * spring(target - grab.center_offset - center, velocity)
        r2 = xp.sum((self.rest - self.rest[i]) ** 2, axis=1)
        weights = self.masses * xp.exp(-r2 / (0.55 * self.radius) ** 2)
        weights /= weights.sum()
        local = self.mass * weights[:, None] * spring(target - self.x[i], self.v[i])
        return (1 - LOCAL_GRAB_SHARE) * bulk + LOCAL_GRAB_SHARE * local

    def advance(self, gravity, grab, dt, iterations, host_contact, device_contact, metrics=None,
                *, ground_counts=None, sync_display=True, forces=None):
        self.solver.material = MATERIALS[self.stiffness]
        if forces is None and grab and grab.body is self:
            forces = self.grab_forces(grab)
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
        if metrics is not None and self.solver.backend == "cuda":
            metrics.read(1)  # solver finite-state check
        if self.solver.backend == "cuda" and self.xp is np:  # explicit host reference
            if metrics is not None:
                start = perf_counter_ns()
            x, v = x.get(), v.get()
            if metrics is not None:
                metrics.readback_ns += perf_counter_ns() - start
        if ground_counts:
            import cupy as cp

            total = cp.stack(ground_counts).sum().get()
            metrics.read(total.nbytes)
            metrics.ground_contacts += int(total)
        self.finish_step(x, v, metrics, sync_display)

    def finish_step(self, x, v, metrics, sync_display):
        self.x, self.v = x, v
        if self.xp is not np and (not sync_display or not self.visible):
            return
        if metrics is not None:
            start = perf_counter_ns()
        self.sync(metrics)
        if metrics is not None:
            if self.xp is np:
                metrics.surface_ns += perf_counter_ns() - start
            else:
                metrics.readback_ns += perf_counter_ns() - start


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
    if device:
        from .device_scene import DeviceScene
        import cupy as cp

        forces = grab.body.grab_forces(grab) if grab else None
        return DeviceScene(solids, proxy_model, friction, eps).prepare(
            dt, cp.asarray(gravity), grab, forces, counts, metrics)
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
    if friction:
        return shared_contacts(solids, candidates, offsets, proxies, owners, radii, weights,
                               neighbors, metrics, friction, eps, counts)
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
                    neighbors, metrics, friction, eps, counts):
    """Map independent solver batches into one frozen, global proxy snapshot."""
    pairs = [(i, j) for i, row in enumerate(neighbors) for j in row
             if i < j and owners[i] != owners[j]]
    if not pairs:
        return [None] * len(solids)
    if metrics is not None:
        metrics.candidate_pairs += 2 * len(pairs)

    starts = np.cumsum([0] + [len(s.x) for s in solids[:-1]])
    vertices = np.concatenate([base + s.surface[mask] for base, s, mask
                               in zip(starts, solids, candidates)])
    # Apply normal insets to centers, not radii. Freeze the same offset at
    # both time levels so its change does not add artificial slip velocity.
    data = SphereProxyData(vertices, owners, np.concatenate([np.flatnonzero(m) for m in candidates]),
                           radii, np.zeros_like(radii), np.ones_like(radii) if weights is None
                           else weights, geometric_weights=True)
    contact = make_sphere_contact_batch(data, pairs=pairs, k_normal=650., friction_mu=friction,
                                        eps_u=eps, active_counts=counts)
    # Proxy centers from the host hash are float64 even for float32 solvers.
    # Preserve them exactly for the color-batch penetration recheck.
    previous = np.vstack([s.x + offset for s, offset in zip(solids, offsets)])
    points = previous.copy()
    points[vertices] = proxies
    contact.prepare_step(points, previous)

    def bind(base, shift):
        def cpu(x, batch, accumulator, unused_previous, dt):
            class LocalAccumulator:
                def add_force_hessian(self, vertex, force, hessian):
                    accumulator.add_force_hessian(vertex - base, force, hessian)

            indices = batch + base
            points[indices] = x[batch] + shift[batch]
            contact(points, indices, LocalAccumulator(), previous, dt)

        return cpu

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

    # Fused mode computes ground and sphere terms in one call. Include the
    # entire fused kernel in contact_ns because it cannot be timed in pieces.
    extra = [cb for cb in (sphere if ground is not None else None, obstacle) if cb is not None]

    def combined(x, vertices, previous, dt):
        if ground is not None:
            force, hessian = ground(x, vertices, previous, dt)
        if events is not None:
            touching = x[vertices, 1] < 0 if ground is None else force[:, 1] > 0
            ground_counts.append(cp.count_nonzero(touching))
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
        if ground is None:
            force, hessian = sphere(x, vertices, previous, dt)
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

    # Keep programmatic benchmarks at two sweeps. The viewer passes None for auto.
    def __init__(self, mesh=None, *, backend="cpu", iterations=2, obstacle=None,
                 subdivisions=1, single_sphere=False, proxy_model="adaptive",
                 sphere_friction=0., sphere_eps=GROUND_EPS, host_spheres=False, sync_display=True,
                 batch_mode="reference", substeps=1, sphere_specs=None, sphere_factory=sphere_mesh,
                 obstacle_eps=1e-8, obstacle_k=2000., lagged_friction=False):
        self.sphere_factory = sphere_factory
        if sphere_specs is not None and (mesh is not None or single_sphere or not sphere_specs):
            raise ValueError("sphere_specs requires a nonempty, standalone sphere scene")
        if substeps is not None and substeps not in SUBSTEPS:
            raise ValueError("substeps must be 1, 2, 4 or None")
        self.substeps = substeps
        self.last_substeps = 1
        if not np.isfinite(sphere_friction) or sphere_friction < 0:
            raise ValueError("sphere_friction must be finite and nonnegative")
        if not np.isfinite(sphere_eps) or sphere_eps <= 0:
            raise ValueError("sphere_eps must be finite and positive")
        self.sync_display = sync_display
        self._device_scene = None
        self.sphere_friction = sphere_friction
        self.sphere_eps = sphere_eps
        self.device_spheres = backend == "cuda" and not host_spheres
        if batch_mode not in ("reference", "batch", "fused"):
            raise ValueError("unknown batch_mode")
        if batch_mode != "reference" and not self.device_spheres:
            raise ValueError("batching requires resident CUDA bodies")
        self.batch_mode = batch_mode
        if proxy_model not in ("adaptive", "legacy"):
            raise ValueError("proxy_model must be 'adaptive' or 'legacy'")
        self.proxy_model = proxy_model
        self.iteration_override = iterations
        self.label = f"VBD / {backend.upper()}"
        self.device_ground = None
        self.backend = backend
        self.sphere_faces = None
        self.solids = []
        if mesh is not None:
            with np.load(mesh, allow_pickle=False) as archive:
                self.solids.append(Solid(archive, Path(mesh).stem, (0.2, 0.4, 0.91),
                                         "standard", backend, resident=self.device_spheres))
        else:
            spheres = sphere_specs if sphere_specs is not None else [
                ((-1.15, 1.24, 0.08), 0.88, (0.20, 0.40, 0.91), "standard"),
                ((-0.15, 2.76, -0.18), 0.69, (0.99, 0.42, 0.23), "soft"),
                ((1.44, 0.85, 0.23), 0.62, (0.57, 0.39, 0.90), "firm"),
            ]
            if single_sphere:
                spheres = spheres[:1]
            self._spheres = spheres
            self.solids = self._build_spheres(subdivisions)
            self.sphere_faces = len(self.solids[0].faces)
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
                        archive, friction_mu=0.32, upload_dtype=np.float32, eps_u=obstacle_eps,
                        k_sdf=obstacle_k, lagged_friction=lagged_friction)
                else:
                    query = make_sdf_query_from_mesh_data(archive)
                    self.obstacle_contact = make_contact_batch(sdf_query=query, friction_mu=0.32,
                                                               sdf_eps_u=obstacle_eps, k_sdf=obstacle_k,
                                                               lagged_friction=lagged_friction)
                points = archive["vertices"][archive["surface_indices"]]
                self.bodies.append(Body(Path(obstacle).stem, points, archive["surface_F"],
                                        np.zeros_like(points), (0.4, 0.65, 0.75), 0, dynamic=False))

    @property
    def iterations(self):
        if self.iteration_override is not None:
            return self.iteration_override
        return AUTO_ITERATIONS.get(self.sphere_faces, 2)

    @iterations.setter
    def iterations(self, value):
        self.iteration_override = value

    def _build_spheres(self, subdivisions):
        if subdivisions > max(SPHERE_LEVELS.values()):
            raise ValueError("built-in viewer spheres support at most 1280 faces")
        return [Solid(self.sphere_factory(center, radius, subdivisions), f"Sphere {i + 1:02}",
                      color, stiffness, self.backend, resident=self.device_spheres)
                for i, (center, radius, color, stiffness) in enumerate(self._spheres)]

    def rebuild_spheres(self, faces):
        if self.sphere_faces is None or faces not in SPHERE_LEVELS:
            raise ValueError("expected a supported built-in sphere resolution")
        solids = self._build_spheres(SPHERE_LEVELS[faces])
        for old, new in zip(self.solids, solids):
            new.stiffness, new.finish, new.visible = old.stiffness, old.finish, old.visible
        self._device_scene = None
        self.bodies[:len(self.solids)] = solids
        self.solids = solids
        self.sphere_faces = faces
        self.last_substeps = 1

    def reset(self):
        self.last_substeps = 1
        for solid in self.solids:
            solid.reset()

    def _substep_count(self, grab, metrics):
        if self.substeps is not None:
            return self.substeps
        if len(self.solids) < 2:
            return 1
        # Component ranges bound relative speed, including local deformation.
        # Common motion cancels out. Only one scalar crosses the device boundary.
        xp = self.solids[0].xp
        v = xp.concatenate([s.v for s in self.solids])
        speed = xp.linalg.norm(v.max(axis=0) - v.min(axis=0))
        if metrics is not None and xp is not np:
            metrics.read(speed.nbytes)
        travel = self.dt * (float(speed) + (GRAB_ACCEL * self.dt if grab else 0))
        limit = 0.4 * min(s.proxy_diameter for s in self.solids)
        return 1 if travel <= limit else 2 if travel <= 2 * limit else 4

    def step(self, gravity, grab, *, metrics=None):
        count = self._substep_count(grab, metrics)
        self.last_substeps = count
        iterations = self.iterations
        if self.iteration_override is None and count > 1:
            iterations = max(2, (iterations + count - 1) // count)
        for i in range(count):
            self._substep(gravity, grab, metrics, self.dt / count, iterations,
                          self.sync_display and i == count - 1)

    def _substep(self, gravity, grab, metrics, dt, iterations, sync_display):
        batched = len(self.solids) > 1 and self.batch_mode != "reference"
        counts = [] if metrics is not None else None
        events = [] if metrics is not None else None
        forces = None
        if self.device_spheres:
            import cupy as cp
            upload_gravity = not isinstance(gravity, cp.ndarray)
            gravity = cp.asarray(gravity, dtype=cp.float32)
            if metrics is not None and upload_gravity:
                metrics.write(gravity.nbytes)
            if grab is not None:
                forces = grab.body.grab_forces(grab)
                if metrics is not None:
                    metrics.write(np.asarray(grab.target).nbytes)
        if len(self.solids) > 1:
            if metrics is not None:
                start = perf_counter_ns()
            if self.device_spheres:
                from .device_scene import DeviceScene
                settings = (self.proxy_model, self.sphere_friction, self.sphere_eps, self.batch_mode)
                if (self._device_scene is None or self._device_scene.solids != tuple(self.solids)
                        or self._device_scene.settings != settings):
                    self._device_scene = DeviceScene(self.solids, *settings)
                contacts = self._device_scene.prepare(dt, gravity, grab, forces, counts, metrics)
            else:
                contacts = sphere_contacts(self.solids, dt, gravity, metrics,
                                           proxy_model=self.proxy_model, friction=self.sphere_friction,
                                           eps=self.sphere_eps, counts=counts, grab=grab)
            if metrics is not None:
                if self.device_spheres and any(contacts):
                    import cupy as cp
                    cp.cuda.get_current_stream().synchronize()
                metrics.search_ns += perf_counter_ns() - start
        else:
            contacts = [None]
        if batched:
            self._device_scene.advance(self, gravity, grab, forces, contacts[0], metrics, events,
                                       dt, iterations, sync_display)
        else:
            self._advance_individually(contacts, gravity, grab, forces, metrics, events,
                                       dt, iterations, sync_display)
        if events:
            import cupy as cp
            metrics.contact_ns += round(sum(cp.cuda.get_elapsed_time(a, b)
                                            for a, b in events) * 1e6)
        if counts:
            if self.device_spheres:
                import cupy as cp
                total = cp.stack(counts).sum().get()
                metrics.read(total.nbytes)
                metrics.active_pairs += int(total)
            else:
                metrics.active_pairs += sum(counts)

    def _advance_individually(self, contacts, gravity, grab, forces, metrics, events,
                              dt, iterations, sync_display):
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
            solid.advance(gravity, grab, dt, iterations, host, device, metrics,
                          ground_counts=ground_counts, sync_display=sync_display,
                          forces=forces if grab and grab.body is solid else None)
