"""Sphere-proxy contacts: mapping, CPU spatial hash candidates, CPU reference, and GPU callback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None


@dataclass(frozen=True)
class SphereProxyData:
    """Per-proxy contact data.

    Fields:
        vertex_indices: physical vertex index for each proxy
        object_ids: soft-body object id for each proxy
        proxy_ids: proxy id inside its object
        radii: outer proxy radius
        insets: inward shrink amount; effective radius = radii - insets
        weights: pair weight used symmetrically on both sides
    """

    vertex_indices: np.ndarray
    object_ids: np.ndarray
    proxy_ids: np.ndarray
    radii: np.ndarray
    insets: np.ndarray
    weights: np.ndarray
    geometric_weights: bool = False

    def __post_init__(self):
        vertex_indices = np.asarray(self.vertex_indices, dtype=np.int64).copy()
        object_ids = np.asarray(self.object_ids, dtype=np.int64).copy()
        proxy_ids = np.asarray(self.proxy_ids, dtype=np.int64).copy()
        radii = np.asarray(self.radii, dtype=np.float64).copy()
        insets = np.asarray(self.insets, dtype=np.float64).copy()
        weights = np.asarray(self.weights, dtype=np.float64).copy()

        n = len(radii)
        arrays = {
            "vertex_indices": vertex_indices,
            "object_ids": object_ids,
            "proxy_ids": proxy_ids,
            "radii": radii,
            "insets": insets,
            "weights": weights,
        }
        for name, arr in arrays.items():
            if arr.ndim != 1 or len(arr) != n:
                raise ValueError(f"{name} must be a 1D array of length {n}")
        if np.any(radii < 0.0):
            raise ValueError("radii must be nonnegative")
        if np.any(insets < 0.0):
            raise ValueError("insets must be nonnegative")
        if np.any(radii - insets < -1e-12):
            raise ValueError("effective radius radii - insets must be nonnegative")
        if np.any(weights <= 0.0):
            raise ValueError("weights must be strictly positive")
        if np.any(vertex_indices < 0):
            raise ValueError("vertex_indices must be nonnegative")

        object.__setattr__(self, "vertex_indices", vertex_indices)
        object.__setattr__(self, "object_ids", object_ids)
        object.__setattr__(self, "proxy_ids", proxy_ids)
        object.__setattr__(self, "radii", radii)
        object.__setattr__(self, "insets", insets)
        object.__setattr__(self, "weights", weights)

    @property
    def n_proxies(self) -> int:
        return int(len(self.radii))

    def effective_radii(self) -> np.ndarray:
        return np.maximum(self.radii - self.insets, 0.0)


def _validate_vertex_indices(data: SphereProxyData, n_vertices: int) -> None:
    if data.n_proxies and int(data.vertex_indices.max()) >= n_vertices:
        raise ValueError("proxy vertex index out of range for x")


def generate_candidate_pairs_cpu(
    x,
    data: SphereProxyData,
    *,
    cell_size: Optional[float] = None,
    margin: float = 0.0,
    brute_force: bool = False,
    exclude_same_object: bool = True,
    spatial_hash_cell: Optional[float] = None,
    query_order: Optional[list[int]] = None,
) -> np.ndarray:
    """Generate deduplicated sorted candidate proxy pairs (p, q), p < q.

    Uses CPU spatial hash or brute force. `query_order` only controls traversal
    order; the returned pair set is always deduplicated and sorted.
    """
    x = np.asarray(x, dtype=np.float64)
    _validate_vertex_indices(data, len(x))
    n_proxies = data.n_proxies
    if n_proxies <= 1:
        return np.zeros((0, 2), dtype=np.int64)

    pos = x[data.vertex_indices]
    r_eff = data.effective_radii()
    margin = float(margin)
    if margin < 0.0:
        raise ValueError("margin must be nonnegative")

    if cell_size is None:
        cell_size = spatial_hash_cell
    if cell_size is None:
        max_r = float(np.max(r_eff))
        cell_size = max(2.0 * max_r + margin, 1e-6)
    cell_size = float(cell_size)
    if cell_size <= 0.0:
        raise ValueError("cell_size must be strictly positive")

    order = list(range(n_proxies)) if query_order is None else [int(i) for i in query_order]
    if sorted(order) != list(range(n_proxies)):
        raise ValueError("query_order must be a permutation of range(n_proxies)")

    pairs_set: set[tuple[int, int]] = set()

    if brute_force:
        for a in range(n_proxies):
            for b in range(a + 1, n_proxies):
                if exclude_same_object and data.object_ids[a] == data.object_ids[b]:
                    continue
                if data.vertex_indices[a] == data.vertex_indices[b]:
                    continue
                dist = float(np.linalg.norm(pos[a] - pos[b]))
                if dist <= r_eff[a] + r_eff[b] + margin:
                    pairs_set.add((a, b))
    else:
        keys = np.floor(pos / cell_size).astype(np.int64)
        buckets: dict[tuple[int, int, int], list[int]] = {}
        for idx, key in enumerate(map(tuple, keys)):
            buckets.setdefault(key, []).append(idx)

        max_r = float(np.max(r_eff))
        for i in order:
            ix, iy, iz = (int(v) for v in keys[i])
            reach = max(
                1,
                int(np.ceil((float(r_eff[i]) + max_r + margin) / cell_size)),
            )
            for dx in range(-reach, reach + 1):
                for dy in range(-reach, reach + 1):
                    for dz in range(-reach, reach + 1):
                        cell = (ix + dx, iy + dy, iz + dz)
                        for j in buckets.get(cell, ()):
                            if j == i:
                                continue
                            if exclude_same_object and data.object_ids[i] == data.object_ids[j]:
                                continue
                            if data.vertex_indices[i] == data.vertex_indices[j]:
                                continue
                            dist = float(np.linalg.norm(pos[i] - pos[j]))
                            if dist <= r_eff[i] + r_eff[j] + margin:
                                a, b = (i, j) if i < j else (j, i)
                                pairs_set.add((a, b))

    if not pairs_set:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(sorted(pairs_set), dtype=np.int64)


def build_bidirectional_proxy_adjacency(pairs, n_proxies: int):
    """Build sorted CSR proxy adjacency; each undirected pair appears in both rows."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    n_proxies = int(n_proxies)
    adjacency = [set() for _ in range(n_proxies)]
    for raw_p, raw_q in pairs:
        p, q = int(raw_p), int(raw_q)
        if p == q:
            continue
        if not (0 <= p < n_proxies and 0 <= q < n_proxies):
            raise ValueError("pair index out of range")
        adjacency[p].add(q)
        adjacency[q].add(p)

    indptr = [0]
    indices = []
    for neighbors in adjacency:
        row = sorted(neighbors)
        indices.extend(row)
        indptr.append(len(indices))
    return np.asarray(indptr, dtype=np.int64), np.asarray(indices, dtype=np.int64)


def build_vertex_contact_csr(pairs, data: SphereProxyData, n_vertices: int):
    """Build vertex-accessed bidirectional own-side contact CSR.

    Returns (vertex_indptr, self_proxy, other_proxy). For each physical vertex v,
    entries [indptr[v], indptr[v+1]) are own-side proxy contacts (self_proxy
    maps to v; other_proxy is the opposite proxy).
    """
    n_vertices = int(n_vertices)
    if n_vertices < 0:
        raise ValueError("n_vertices must be nonnegative")
    _validate_vertex_indices(data, n_vertices)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    vi = data.vertex_indices

    lists: list[list[tuple[int, int]]] = [[] for _ in range(n_vertices)]
    for raw_p, raw_q in pairs:
        p, q = int(raw_p), int(raw_q)
        vp, vq = int(vi[p]), int(vi[q])
        if vp == vq:
            continue
        lists[vp].append((p, q))
        lists[vq].append((q, p))

    indptr = [0]
    self_proxy = []
    other_proxy = []
    for entries in lists:
        entries.sort()
        for p, q in entries:
            self_proxy.append(p)
            other_proxy.append(q)
        indptr.append(len(self_proxy))

    return (
        np.asarray(indptr, dtype=np.int64),
        np.asarray(self_proxy, dtype=np.int64),
        np.asarray(other_proxy, dtype=np.int64),
    )


def _pair_response(
    x,
    x_prev,
    dt: float,
    data: SphereProxyData,
    p: int,
    q: int,
    k_normal: float,
    friction_mu: float,
    eps_u: float,
    predicted,
):
    """Return (force_on_self_side, hessian_block) or None if not penetrating."""
    vi = data.vertex_indices
    vp = int(vi[p])
    vq = int(vi[q])
    if vp == vq:
        return None

    pi = x[vp]
    pj = predicted[vq]
    dx = pi - pj
    dist = float(np.linalg.norm(dx))

    r_eff = data.effective_radii()
    r_sum = float(r_eff[p] + r_eff[q])
    pen = r_sum - dist
    if pen <= 0.0:
        return None

    if dist > 1e-12:
        n = dx / dist
    else:
        # CSR contains both orientations. Vertex IDs are distinct even at zero distance.
        n = np.array([1.0 if vp < vq else -1.0, 0.0, 0.0])

    load = float(k_normal) * pen
    f_n = load * n
    H_n = float(k_normal) * np.outer(n, n)

    f_t = np.zeros(3, dtype=np.float64)
    H_t = np.zeros((3, 3), dtype=np.float64)

    if friction_mu > 0.0 and dt > 0.0:
        v_rel = ((pi - x_prev[vp]) - (pj - x_prev[vq])) / float(dt)
        v_t = v_rel - float(np.dot(v_rel, n)) * n
        speed = float(np.linalg.norm(v_t))
        eps = max(float(eps_u), 1e-12)
        denom = speed + eps

        f_t = -float(friction_mu) * load * v_t / denom
        P_t = np.eye(3) - np.outer(n, n)
        c = float(friction_mu) * load / float(dt)

        if speed > 1e-12:
            v_hat = v_t / speed
            H_t = c * (
                P_t / denom
                - (speed / (denom * denom)) * np.outer(v_hat, v_hat)
            )
        else:
            H_t = (c / denom) * P_t

    wp, wq = data.weights[p], data.weights[q]
    w_pair = np.sqrt(wp * wq) if data.geometric_weights else 0.5 * (wp + wq)
    f_on_p = w_pair * (f_n + f_t)
    H_block = w_pair * (H_n + H_t)
    return f_on_p, H_block


def compute_sphere_contact_reference(
    x,
    x_prev,
    dt: float,
    data: SphereProxyData,
    *,
    pairs=None,
    k_normal: float = 1000.0,
    friction_mu: float = 0.0,
    eps_u: float = 1e-8,
    margin: float = 0.0,
    brute_force: bool = False,
    spatial_hash_cell: Optional[float] = None,
):
    """Full-array CPU reference: returns (force, hessian) with equal-opposite pair forces."""
    x = np.asarray(x, dtype=np.float64)
    x_prev = np.asarray(x_prev, dtype=np.float64)
    n_vertices = len(x)
    _validate_vertex_indices(data, n_vertices)

    if pairs is None:
        pairs = generate_candidate_pairs_cpu(
            x,
            data,
            margin=margin,
            brute_force=brute_force,
            spatial_hash_cell=spatial_hash_cell,
        )
    else:
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)

    force = np.zeros((n_vertices, 3), dtype=np.float64)
    hessian = np.zeros((n_vertices, 3, 3), dtype=np.float64)
    vi = data.vertex_indices

    for raw_p, raw_q in pairs:
        p, q = int(raw_p), int(raw_q)
        res = _pair_response(
            x, x_prev, dt, data, p, q, k_normal, friction_mu, eps_u, x
        )
        if res is None:
            continue
        f_on_p, H_block = res
        vp, vq = int(vi[p]), int(vi[q])
        force[vp] += f_on_p
        force[vq] -= f_on_p
        hessian[vp] += H_block
        hessian[vq] += H_block

    return force, hessian


def make_sphere_contact_batch(
    data: SphereProxyData,
    *,
    active_counts=None,
    pairs=None,
    k_normal: float = 1000.0,
    friction_mu: float = 0.0,
    eps_u: float = 1e-8,
    spatial_hash_margin: float = 0.0,
    brute_force: bool = False,
    spatial_hash_cell: Optional[float] = None,
):
    """Build CPU callback for VBD_Solver(..., backend='cpu').step(contact_batch=...)."""
    state = {"prev_ref": None, "csr": None, "n_vertices": None}

    def prepare_step(x, previous):
        # Solver updates x in place between colors. Only the own side follows x.
        predicted = np.array(x, dtype=np.float64, copy=True)
        n_vertices = len(predicted)
        if pairs is None or state["csr"] is None or state["n_vertices"] != n_vertices:
            candidates = pairs
            if candidates is None:
                candidates = generate_candidate_pairs_cpu(
                    predicted, data, margin=spatial_hash_margin,
                    brute_force=brute_force, spatial_hash_cell=spatial_hash_cell,
                )
            state["csr"] = build_vertex_contact_csr(candidates, data, n_vertices)
            state["n_vertices"] = n_vertices
        state["predicted"] = predicted
        state["prev_ref"] = previous

    def callback(x, vertices, accumulator, previous, dt):
        x_arr = np.asarray(x, dtype=np.float64)
        if state["prev_ref"] is not previous:
            prepare_step(x_arr, previous)

        indptr, self_proxy, other_proxy = state["csr"]
        x_prev = np.asarray(previous, dtype=np.float64)

        for raw_v in vertices:
            v = int(raw_v)
            f_total = np.zeros(3, dtype=np.float64)
            H_total = np.zeros((3, 3), dtype=np.float64)
            start = int(indptr[v])
            end = int(indptr[v + 1])
            for idx in range(start, end):
                p = int(self_proxy[idx])
                q = int(other_proxy[idx])
                res = _pair_response(
                    x_arr,
                    x_prev,
                    dt,
                    data,
                    p,
                    q,
                    k_normal,
                    friction_mu,
                    eps_u,
                    state["predicted"],
                )
                if res is None:
                    continue
                if active_counts is not None:
                    active_counts.append(1)
                f_self, H_block = res
                f_total += f_self
                H_total += H_block
            accumulator.add_force_hessian(v, f_total, H_total)

    callback.prepare_step = prepare_step
    return callback


def _cupy_available() -> bool:
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def make_sphere_device_contact(
    data: SphereProxyData,
    *,
    active_counts=None,
    pairs=None,
    k_normal: float = 1000.0,
    friction_mu: float = 0.0,
    eps_u: float = 1e-8,
    spatial_hash_margin: float = 0.0,
    brute_force: bool = False,
    spatial_hash_cell: Optional[float] = None,
):
    """Build GPU callback for VBD_Solver(..., backend='cuda').step(device_contact=...).

    Dynamic candidates and vertex CSR stay on the device. Explicit brute
    force is a CPU reference path. Fixed host pairs are uploaded once.
    """
    if cp is None:
        raise RuntimeError(
            "CuPy is required for make_sphere_device_contact. "
            "Install requirements-cuda.txt on an NVIDIA CUDA machine."
        )
    if not _cupy_available():
        raise RuntimeError(
            "CUDA device is not available for make_sphere_device_contact."
        )

    fixed_pairs = (
        None
        if pairs is None
        else np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    )

    state = {
        "prev_ref": None,
        "n_vertices": None,
        "csr_g": None,
        "vertex_indices_g": cp.asarray(data.vertex_indices, dtype=cp.int32),
        "dtype_cache": {},
    }

    def get_dtype_arrays(dtype):
        key = np.dtype(dtype)
        cached = state["dtype_cache"].get(key)
        if cached is not None:
            return cached
        r_eff = cp.asarray(data.effective_radii(), dtype=key)
        weights = cp.asarray(data.weights, dtype=key)
        cached = (r_eff, weights)
        state["dtype_cache"][key] = cached
        return cached

    def rebuild_csr(pairs_arr, n_vertices):
        indptr, self_proxy, other_proxy = build_vertex_contact_csr(
            pairs_arr, data, n_vertices
        )
        counts = np.diff(indptr)
        max_deg = int(counts.max()) if len(counts) else 0
        state["csr_g"] = {
            "indptr": cp.asarray(indptr, dtype=cp.int32),
            "self_proxy": cp.asarray(self_proxy, dtype=cp.int32),
            "other_proxy": cp.asarray(other_proxy, dtype=cp.int32),
            "max_deg": max_deg,
        }
        state["n_vertices"] = n_vertices

    grid = None
    if fixed_pairs is None and not brute_force:
        from .spatial_hash_gpu import DeviceGrid, device_csr
        grid = DeviceGrid(data, spatial_hash_cell, spatial_hash_margin)
        state["vertex_indices_g"] = grid.vertices

    def prepare_step(x, previous):
        n_vertices = len(x)
        _validate_vertex_indices(data, n_vertices)
        state["predicted"] = x[state["vertex_indices_g"]]
        if grid is not None:
            candidates = grid.pairs(state["predicted"])
            state["csr_g"] = device_csr(candidates, grid.vertices, n_vertices)
            callback.pair_count = len(candidates)
            callback.count_reads = grid.readbacks
        elif fixed_pairs is None:
            candidates = generate_candidate_pairs_cpu(
                cp.asnumpy(x), data, margin=spatial_hash_margin, brute_force=True)
            rebuild_csr(candidates, n_vertices)
        elif state["csr_g"] is None or state["n_vertices"] != n_vertices:
            rebuild_csr(fixed_pairs, n_vertices)
        state["prev_ref"] = previous

    def callback(x, vertices, previous, dt):
        # Direct callers can also start a step by supplying a new previous array.
        if state["prev_ref"] is not previous:
            prepare_step(x, previous)
        dtype = x.dtype
        r_eff_g, weights_g = get_dtype_arrays(dtype)
        n_batch = int(vertices.shape[0])

        csr = state["csr_g"]
        max_deg = int(csr["max_deg"])
        if max_deg == 0:
            return (
                cp.zeros((n_batch, 3), dtype=dtype),
                cp.zeros((n_batch, 3, 3), dtype=dtype),
            )

        verts = vertices.astype(cp.int32, copy=False)
        indptr = csr["indptr"]
        self_proxy_g = csr["self_proxy"]
        other_proxy_g = csr["other_proxy"]
        vertex_indices_g = state["vertex_indices_g"]

        start = indptr[verts]
        end = indptr[verts + 1]
        offsets = cp.arange(max_deg, dtype=cp.int32)
        idx = start[:, None] + offsets[None, :]
        entry_mask = idx < end[:, None]
        idx_safe = cp.where(entry_mask, idx, 0)

        self_p = self_proxy_g[idx_safe]
        other_p = other_proxy_g[idx_safe]
        vq = vertex_indices_g[other_p]

        vp_x = x[verts][:, None, :]
        vq_x = state["predicted"][other_p]
        vp_prev = previous[verts][:, None, :]
        vq_prev = previous[vq]

        dx = vp_x - vq_x
        dist = cp.sqrt(cp.maximum(cp.sum(dx * dx, axis=-1), 0.0))

        r_sum = r_eff_g[self_p] + r_eff_g[other_p]
        pen = r_sum - dist
        pair_mask = entry_mask & (pen > 0.0)
        if callback.active_counts is not None:
            # Benchmark counters stay on device until the step finishes.
            callback.active_counts.append(cp.count_nonzero(pair_mask))

        safe_dist = cp.where(dist > 1e-12, dist, cp.ones_like(dist))
        n = dx / safe_dist[..., None]
        fallback = cp.zeros_like(n)
        fallback[..., 0] = cp.where(verts[:, None] < vq, 1.0, -1.0)
        n = cp.where((dist > 1e-12)[..., None], n, fallback)

        load = float(k_normal) * pen
        f_n = load[..., None] * n
        H_n = float(k_normal) * (n[..., :, None] * n[..., None, :])

        if friction_mu > 0.0 and dt > 0.0:
            v_rel = ((vp_x - vp_prev) - (vq_x - vq_prev)) / float(dt)
            vn = cp.sum(v_rel * n, axis=-1)
            v_t = v_rel - vn[..., None] * n
            speed = cp.sqrt(cp.maximum(cp.sum(v_t * v_t, axis=-1), 0.0))

            eps = max(float(eps_u), 1e-12)
            denom = speed + eps

            f_t = -float(friction_mu) * load[..., None] * v_t / denom[..., None]

            eye3 = cp.eye(3, dtype=dtype)
            P_t = eye3[None, None, :, :] - n[..., :, None] * n[..., None, :]
            c = float(friction_mu) * load / float(dt)

            safe_speed = cp.where(speed > 1e-12, speed, cp.ones_like(speed))
            v_hat = v_t / safe_speed[..., None]
            outer_vh = v_hat[..., :, None] * v_hat[..., None, :]

            H_t_slide = c[..., None, None] * (
                P_t / denom[..., None, None]
                - (speed / (denom * denom))[..., None, None] * outer_vh
            )
            H_t_zero = (c / denom)[..., None, None] * P_t
            H_t = cp.where(
                (speed > 1e-12)[..., None, None], H_t_slide, H_t_zero
            )
        else:
            f_t = cp.zeros_like(f_n)
            H_t = cp.zeros_like(H_n)

        wp, wq = weights_g[self_p], weights_g[other_p]
        w_pair = cp.sqrt(wp * wq) if data.geometric_weights else 0.5 * (wp + wq)
        f_items = w_pair[..., None] * (f_n + f_t)
        H_items = w_pair[..., None, None] * (H_n + H_t)

        f_items = cp.where(
            pair_mask[..., None], f_items, cp.zeros_like(f_items)
        )
        H_items = cp.where(
            pair_mask[..., None, None], H_items, cp.zeros_like(H_items)
        )

        force = cp.sum(f_items, axis=1)
        hessian = cp.sum(H_items, axis=1)
        return force, hessian

    callback.prepare_step = prepare_step
    callback.active_counts = active_counts
    return callback
