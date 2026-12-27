"""Collision detection, contact forces, friction, and solver callbacks for VBD."""

from __future__ import annotations

from typing import Callable, Iterable, Optional, Sequence

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros(3, dtype=float)
    return v / n


def add_plane_collision(x, batch, solver, plane_y=0.0, k=1000.0, normal=(0.0, 1.0, 0.0)):
    n = _normalize(normal)
    for raw_i in batch:
        i = int(raw_i)
        signed_dist = float(np.dot(x[i], n) - plane_y)
        if signed_dist < 0.0:
            pen = -signed_dist
            force = k * pen * n
            hessian = k * np.outer(n, n)
            solver.add_force_hessian(i, force, hessian)


def add_sdf_collision(x, batch, solver, query_sdf, k=2000.0):
    for raw_i in batch:
        i = int(raw_i)
        d, grad = query_sdf(x[i])
        d = float(d)
        n = _normalize(grad)
        if d < 0.0 and np.linalg.norm(n) > 0.0:
            pen = -d
            force = k * pen * n
            hessian = k * np.outer(n, n)
            solver.add_force_hessian(i, force, hessian)


def add_sphere_sphere_for_vertex(i, neighbors, x, radii, solver, k=1000.0, *, weights=None):
    i = int(i)
    radii = np.asarray(radii, dtype=float)
    for raw_j in neighbors:
        j = int(raw_j)
        if i == j:
            continue
        dx = x[i] - x[j]
        dist = float(np.linalg.norm(dx))
        if dist < 1e-12:
            continue
        r_sum = float(radii[i] + radii[j])
        pen = r_sum - dist
        if pen <= 0.0:
            continue
        n = dx / dist
        pair_k = k if weights is None else k * np.sqrt(weights[i] * weights[j])
        force_i = pair_k * pen * n
        hessian = pair_k * np.outer(n, n)
        solver.add_force_hessian(i, force_i, hessian)


def add_tangential_friction_for_vertex(
    i, x, x_prev, dt, contact_normal, solver, kf=50.0, eps=1e-12
):
    i = int(i)
    n = _normalize(contact_normal)
    if np.linalg.norm(n) < 1e-12 or dt <= 0.0:
        return

    v = (x[i] - x_prev[i]) / dt
    v_normal = np.dot(v, n) * n
    v_tangent = v - v_normal

    if np.linalg.norm(v_tangent) < eps:
        return

    force = -kf * v_tangent
    hessian = (kf / dt) * (np.eye(3) - np.outer(n, n))
    solver.add_force_hessian(i, force, hessian)


def add_regularized_coulomb_friction_for_vertex(
    i, x, x_prev, dt, contact_normal, solver, friction_mu, normal_load, eps_u=1e-8,
    lagged_friction=False,
):
    i = int(i)
    n = _normalize(contact_normal)
    if (
        np.linalg.norm(n) < 1e-12
        or dt <= 0.0
        or friction_mu <= 0.0
        or normal_load <= 0.0
    ):
        return

    v = (x[i] - x_prev[i]) / dt
    v_tangent = v - np.dot(v, n) * n
    speed = float(np.linalg.norm(v_tangent))
    eps = max(float(eps_u), 1e-12)
    denom = speed + eps

    force = -friction_mu * normal_load * v_tangent / denom
    P_t = np.eye(3) - np.outer(n, n)
    c = friction_mu * normal_load / dt

    if speed > 1e-12 and not lagged_friction:
        v_hat = v_tangent / speed
        hessian = c * (
            P_t / denom
            - (speed / (denom * denom)) * np.outer(v_hat, v_hat)
        )
    else:
        hessian = (c / denom) * P_t

    solver.add_force_hessian(i, force, hessian)

def build_spatial_hash(x, radii, cell_size=None):
    x = np.asarray(x, dtype=float)
    radii = np.asarray(radii, dtype=float)
    positive = radii[radii > 0.0]
    max_radius = float(positive.max()) if positive.size else 0.1
    if cell_size is None:
        cell_size = max(2.0 * max_radius, 1e-3)
    cell_size = float(cell_size)
    if cell_size <= 0.0:
        cell_size = max(2.0 * max_radius, 1e-3)

    keys = np.floor(x / cell_size).astype(np.int64)
    buckets = {}
    for idx, key in enumerate(map(tuple, keys)):
        buckets.setdefault(key, []).append(idx)
    return buckets, cell_size


def find_spatial_hash_neighbors(
    x, radii, query_vertices=None, cell_size=None, margin=0.0
):
    x = np.asarray(x, dtype=float)
    radii = np.asarray(radii, dtype=float)
    n = len(x)
    if n == 0:
        return []
    if len(radii) != n:
        raise ValueError("radii must have the same length as x")

    buckets, cell_size = build_spatial_hash(x, radii, cell_size)
    keys = np.floor(x / cell_size).astype(np.int64)
    max_radius = float(np.max(radii))

    query = range(n) if query_vertices is None else [int(i) for i in query_vertices]
    result = [[] for _ in range(n)]

    for i in query:
        ix, iy, iz = (int(v) for v in keys[i])
        reach = max(
            1,
            int(np.ceil((float(radii[i]) + max_radius + float(margin)) / cell_size)),
        )
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                for dz in range(-reach, reach + 1):
                    cell = (ix + dx, iy + dy, iz + dz)
                    for j in buckets.get(cell, ()):
                        if j == i:
                            continue
                        if np.linalg.norm(x[i] - x[j]) <= radii[i] + radii[j] + margin:
                            result[i].append(j)

    return result

def _neighbors_for(neighbors, i):
    if neighbors is None:
        return ()
    if isinstance(neighbors, dict) or hasattr(neighbors, "get"):
        return neighbors.get(int(i), ())
    try:
        return neighbors[int(i)]
    except (IndexError, TypeError, KeyError):
        return ()


def compute_collision_and_friction(
    x,
    x_prev,
    dt,
    color_batch,
    solver,
    sdf_query=None,
    neighbors=None,
    radii=None,
    k_sdf=2000.0,
    k_sphere=1000.0,
    kf=50.0,
    plane_y=None,
    k_plane=1000.0,
    plane_normal=(0.0, 1.0, 0.0),
    sdf_threshold=0.05,
    friction_mu=None,
    spatial_hash_cell=None,
    spatial_hash_margin=0.0,
    sdf_eps_u=1e-8,
    lagged_friction=False,
):
    """
    Unified role-3 callback.
    When used through VBD_Solver's contact_batch, solver is ContactAccumulator;
    add_force_hessian receives restoring force and energy Hessian.
    """
    batch = [int(v) for v in color_batch]

    if plane_y is not None:
        add_plane_collision(
            x, batch, solver, plane_y=plane_y, k=k_plane, normal=plane_normal
        )

    if sdf_query is not None:
        for i in batch:
            d, grad = sdf_query(x[i])
            d = float(d)
            n = _normalize(grad)
            if np.linalg.norm(n) == 0.0:
                continue

            if d < 0.0:
                force = k_sdf * (-d) * n
                hessian = k_sdf * np.outer(n, n)
                solver.add_force_hessian(i, force, hessian)

            if d < sdf_threshold and (kf > 0.0 or (friction_mu is not None and friction_mu > 0.0)):
                if friction_mu is not None and friction_mu > 0.0:
                    load = k_sdf * max(-d, 0.0)
                    if load > 0.0:
                        add_regularized_coulomb_friction_for_vertex(
                            i, x, x_prev, dt, n, solver, friction_mu, load,
                            eps_u=sdf_eps_u, lagged_friction=lagged_friction
                        )
                else:
                    add_tangential_friction_for_vertex(
                        i, x, x_prev, dt, n, solver, kf=kf
                    )

    if radii is not None:
        radii_arr = np.asarray(radii, dtype=float)
        if neighbors is not None:
            neighbor_map = neighbors
        else:
            neighbor_map = find_spatial_hash_neighbors(
                x,
                radii_arr,
                query_vertices=batch,
                cell_size=spatial_hash_cell,
                margin=spatial_hash_margin,
            )
        for i in batch:
            add_sphere_sphere_for_vertex(
                i, _neighbors_for(neighbor_map, i), x, radii_arr, solver, k=k_sphere
            )


def make_contact_batch(
    sdf_query=None,
    neighbors=None,
    radii=None,
    k_sdf=2000.0,
    k_sphere=1000.0,
    kf=50.0,
    plane_y=None,
    k_plane=1000.0,
    plane_normal=(0.0, 1.0, 0.0),
    sdf_threshold=0.05,
    friction_mu=None,
    spatial_hash_cell=None,
    spatial_hash_margin=0.0,
    sdf_eps_u=1e-8,
    lagged_friction=False,
):
    """
    Build callback for VBD_Solver(..., backend='cpu').step(contact_batch=...).
    """

    class _AccumulatorAdapter:
        def __init__(self, accumulator):
            self.accumulator = accumulator

        def add_force_hessian(self, i, force, hessian):
            self.accumulator.add_force_hessian(int(i), force, hessian)

    def callback(x, vertices, accumulator, previous, dt):
        adapter = _AccumulatorAdapter(accumulator)
        compute_collision_and_friction(
            x=x,
            x_prev=previous,
            dt=dt,
            color_batch=vertices,
            solver=adapter,
            sdf_query=sdf_query,
            neighbors=neighbors,
            radii=radii,
            k_sdf=k_sdf,
            k_sphere=k_sphere,
            kf=kf,
            plane_y=plane_y,
            k_plane=k_plane,
            plane_normal=plane_normal,
            sdf_threshold=sdf_threshold,
            friction_mu=friction_mu,
            spatial_hash_cell=spatial_hash_cell,
            spatial_hash_margin=spatial_hash_margin,
            sdf_eps_u=sdf_eps_u,
            lagged_friction=lagged_friction,
        )

    return callback


def _add_device_plane_contact(x, vertices, previous, dt, force, hessian,
                              plane_y, k_plane, friction_mu, eps):
    positions = x[vertices]
    depth = plane_y - positions[:, 1]
    load = k_plane * cp.maximum(depth, 0)
    force[:, 1] = load
    hessian[:, 1, 1] = cp.where(depth > 0, x.dtype.type(k_plane), 0)
    if friction_mu <= 0 or dt <= 0:
        return

    # The plane normal is +Y, so only X and Z enter the tangential block.
    vx = (positions[:, 0] - previous[vertices, 0]) / dt
    vz = (positions[:, 2] - previous[vertices, 2]) / dt
    speed = cp.hypot(vx, vz)
    denom = speed + eps
    scale = friction_mu * cp.maximum(load, 0)
    force[:, 0] = -scale * (vx / denom)
    force[:, 2] = -scale * (vz / denom)

    moving = speed > 1e-12
    safe_speed = cp.where(moving, speed, 1)
    nx = vx / safe_speed
    nz = vz / safe_speed
    radial = cp.where(moving, speed / denom, 0)
    # Treat the normal load as fixed, matching the CPU friction Hessian.
    stiffness = (scale / denom) / dt
    hessian[:, 0, 0] = stiffness * (1 - radial * nx * nx)
    hessian[:, 2, 2] = stiffness * (1 - radial * nz * nz)
    cross = -stiffness * radial * nx * nz
    hessian[:, 0, 2] = cross
    hessian[:, 2, 0] = cross


def make_device_contact(
    sdf_query=None,
    neighbors=None,
    radii=None,
    k_sdf=2000.0,
    k_sphere=1000.0,
    kf=50.0,
    plane_y=None,
    k_plane=1000.0,
    sdf_threshold=0.05,
    friction_mu=None,
    spatial_hash_cell=None,
    *,
    plane_friction_mu=0.0,
    plane_eps_u=1e-8,
):
    """Build a CUDA VBD contact callback returning force and energy Hessian.

    A plane at `plane_y` can use regularized Coulomb friction configured by
    `plane_friction_mu` and `plane_eps_u`. These are independent of the SDF
    friction parameters. Plane-only callbacks keep batch data on the device.
    """
    if cp is None:
        raise RuntimeError(
            "CuPy is required for device_contact. Install requirements-cuda.txt."
        )

    plane_eps = max(float(plane_eps_u), 1e-12)
    radii_np = None if radii is None else np.asarray(radii, dtype=float)
    neighbor_lists = None
    if neighbors is not None:
        if radii_np is None:
            raise ValueError("neighbors requires radii")
        if isinstance(neighbors, dict) or hasattr(neighbors, "get"):
            neighbor_lists = [
                np.asarray(neighbors.get(i, ()), dtype=np.int64)
                for i in range(len(radii_np))
            ]
        else:
            neighbor_lists = [np.asarray(n, dtype=np.int64) for n in neighbors]

    def callback(x, vertices, previous, dt):
        v_idx = cp.asarray(vertices)
        count = v_idx.size

        force = cp.zeros((count, 3), dtype=x.dtype)
        hessian = cp.zeros((count, 3, 3), dtype=x.dtype)
        if plane_y is not None:
            _add_device_plane_contact(x, v_idx, previous, dt, force, hessian,
                                      plane_y, k_plane, plane_friction_mu, plane_eps)

        if sdf_query is not None:
            eye3 = cp.eye(3, dtype=x.dtype)
            x_v_cpu = cp.asnumpy(x[v_idx])
            prev_v_cpu = cp.asnumpy(previous[v_idx])
            for local_idx in range(count):
                d, grad = sdf_query(x_v_cpu[local_idx])
                d = float(d)
                n = _normalize(grad)
                if np.linalg.norm(n) == 0.0:
                    continue
                n_cp = cp.asarray(n, dtype=x.dtype)

                if d < 0.0:
                    force[local_idx] = force[local_idx] - (k_sdf * d) * n_cp
                    hessian[local_idx] = (
                        hessian[local_idx] + k_sdf * cp.outer(n_cp, n_cp)
                    )

                if d < sdf_threshold and (
                    kf > 0.0 or (friction_mu is not None and friction_mu > 0.0)
                ):
                    v = (x_v_cpu[local_idx] - prev_v_cpu[local_idx]) / dt
                    v_t = v - np.dot(v, n) * n

                    if friction_mu is not None and friction_mu > 0.0:
                        load = k_sdf * max(-d, 0.0)
                        if load > 0.0:
                            speed = float(np.linalg.norm(v_t))
                            eps = 1e-8
                            f_t = -friction_mu * load * v_t / (speed + eps)
                            force[local_idx] = force[local_idx] + cp.asarray(
                                f_t, dtype=x.dtype
                            )
                            denom = speed + eps
                            P_t = eye3 - cp.outer(n_cp, n_cp)
                            c = friction_mu * load / dt
                            if speed > 1e-12:
                                v_hat = cp.asarray(v_t / speed, dtype=x.dtype)
                                H_t = c * (
                                    P_t / denom
                                    - (speed / (denom * denom))
                                    * cp.outer(v_hat, v_hat)
                                )
                            else:
                                H_t = (c / denom) * P_t
                            hessian[local_idx] = hessian[local_idx] + H_t
                    elif kf > 0.0:
                        f_t = -kf * v_t
                        force[local_idx] = force[local_idx] + cp.asarray(
                            f_t, dtype=x.dtype
                        )
                        hessian[local_idx] = hessian[local_idx] + (kf / dt) * (
                            eye3 - cp.outer(n_cp, n_cp)
                        )

        if radii_np is not None:
            vertices_cpu = cp.asnumpy(v_idx).astype(np.int64)
            if neighbor_lists is None:
                x_all_cpu = cp.asnumpy(x)
                neighbor_map = find_spatial_hash_neighbors(
                    x_all_cpu,
                    radii_np,
                    query_vertices=vertices_cpu,
                    cell_size=spatial_hash_cell,
                )
                local_neighbors = [
                    _neighbors_for(neighbor_map, int(i)) for i in vertices_cpu
                ]
            else:
                local_neighbors = [neighbor_lists[int(i)] for i in vertices_cpu]

            for local_idx, i_global in enumerate(vertices_cpu):
                i_global = int(i_global)
                ri = float(radii_np[i_global])
                for raw_j in local_neighbors[local_idx]:
                    j_global = int(raw_j)
                    if i_global == j_global:
                        continue
                    dx = x[i_global] - x[j_global]
                    dist = float(cp.linalg.norm(dx))
                    if dist < 1e-12:
                        continue
                    r_sum = ri + float(radii_np[j_global])
                    pen = r_sum - dist
                    if pen <= 0.0:
                        continue
                    n_cp = dx / dist
                    force[local_idx] = force[local_idx] + k_sphere * pen * n_cp
                    hessian[local_idx] = hessian[local_idx] + k_sphere * cp.outer(
                        n_cp, n_cp
                    )

        return force, hessian

    return callback


def make_sdf_query_from_mesh_data(mesh):
    """
    Build query_sdf from the geometry pipeline's mesh_data.npz mapping.
    """
    from src.geometry.sdf import SDF

    if not all(k in mesh for k in ("sdf_origin", "sdf_cell", "sdf_data")):
        raise KeyError(
            "mesh_data must contain sdf_origin, sdf_cell, and sdf_data"
        )
    sdf = SDF(
        np.asarray(mesh["sdf_origin"], dtype=float),
        float(np.asarray(mesh["sdf_cell"]).item()),
        np.asarray(mesh["sdf_data"], dtype=float),
    )
    return sdf.query_sdf
