"""GPU SDF trilinear query, SDF contact callback, and combined GPU contacts."""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None


def _cupy_available() -> bool:
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def extract_sdf_arrays(sdf):
    """Extract (origin, cell, data) from SDF instance or mesh-data mapping."""
    if hasattr(sdf, "origin") and hasattr(sdf, "cell") and hasattr(sdf, "data"):
        return (
            np.asarray(sdf.origin, dtype=np.float64),
            float(sdf.cell),
            np.asarray(sdf.data, dtype=np.float64),
        )
    if isinstance(sdf, Mapping):
        if "sdf_origin" in sdf and "sdf_cell" in sdf and "sdf_data" in sdf:
            return (
                np.asarray(sdf["sdf_origin"], dtype=np.float64),
                float(np.asarray(sdf["sdf_cell"]).item()),
                np.asarray(sdf["sdf_data"], dtype=np.float64),
            )
        if "origin" in sdf and "cell" in sdf and "data" in sdf:
            return (
                np.asarray(sdf["origin"], dtype=np.float64),
                float(np.asarray(sdf["cell"]).item()),
                np.asarray(sdf["data"], dtype=np.float64),
            )
    raise ValueError("sdf must provide origin/cell/data or sdf_origin/sdf_cell/sdf_data")


def trilinear_sdf_batch(xp, x, origin, cell, data):
    """Batched trilinear SDF query matching CPU SDF.query_sdf rules.

    xp can be numpy or cupy.
    Returns (d, grad), with grad analytic and unnormalized.
    """
    x = xp.asarray(x)
    single = x.ndim == 1
    if single:
        x = x[None, :]

    work_dtype = xp.float64 if x.dtype == xp.float64 else x.dtype
    x = x.astype(work_dtype, copy=False)
    origin = xp.asarray(origin, dtype=work_dtype)
    data = xp.asarray(data, dtype=work_dtype)
    cell = float(cell)

    nx, ny, nz = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])
    g = (x - origin[None, :]) / cell
    upper = xp.asarray([nx - 1.0, ny - 1.0, nz - 1.0], dtype=work_dtype)
    g = xp.minimum(xp.maximum(g, 0.0), upper)

    i = xp.floor(g).astype(xp.int64)
    f = g - i.astype(work_dtype)

    i0, j0, k0 = i[:, 0], i[:, 1], i[:, 2]
    i1 = xp.minimum(i0 + 1, nx - 1)
    j1 = xp.minimum(j0 + 1, ny - 1)
    k1 = xp.minimum(k0 + 1, nz - 1)

    c000 = data[i0, j0, k0]
    c100 = data[i1, j0, k0]
    c010 = data[i0, j1, k0]
    c110 = data[i1, j1, k0]
    c001 = data[i0, j0, k1]
    c101 = data[i1, j0, k1]
    c011 = data[i0, j1, k1]
    c111 = data[i1, j1, k1]

    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    w000 = (1 - fx) * (1 - fy) * (1 - fz)
    w100 = fx * (1 - fy) * (1 - fz)
    w010 = (1 - fx) * fy * (1 - fz)
    w110 = fx * fy * (1 - fz)
    w001 = (1 - fx) * (1 - fy) * fz
    w101 = fx * (1 - fy) * fz
    w011 = (1 - fx) * fy * fz
    w111 = fx * fy * fz

    d = (
        c000 * w000 + c100 * w100 + c010 * w010 + c110 * w110
        + c001 * w001 + c101 * w101 + c011 * w011 + c111 * w111
    )

    gx = (
        (c100 - c000) * (1 - fy) * (1 - fz)
        + (c110 - c010) * fy * (1 - fz)
        + (c101 - c001) * (1 - fy) * fz
        + (c111 - c011) * fy * fz
    ) / cell
    gy = (
        (c010 - c000) * (1 - fx) * (1 - fz)
        + (c110 - c100) * fx * (1 - fz)
        + (c011 - c001) * (1 - fx) * fz
        + (c111 - c101) * fx * fz
    ) / cell
    gz = (
        (c001 - c000) * (1 - fx) * (1 - fy)
        + (c101 - c100) * fx * (1 - fy)
        + (c011 - c010) * (1 - fx) * fy
        + (c111 - c110) * fx * fy
    ) / cell

    grad = xp.stack([gx, gy, gz], axis=1)
    if single:
        return d[0], grad[0]
    return d, grad


def sdf_contact_terms_xp(
    xp,
    x,
    x_prev,
    dt,
    origin,
    cell,
    data,
    *,
    k_sdf=2000.0,
    kf=50.0,
    friction_mu=None,
    sdf_threshold=0.05,
    eps_u=1e-8,
    lagged_friction=False,
):
    """Vectorized SDF contact force and Hessian for a batch of points.

    Works with xp=numpy for CPU reference/tests and xp=cupy for GPU callback.
    Returns (force, hessian) with shapes (B, 3) and (B, 3, 3).
    """
    x = xp.asarray(x)
    x_prev = xp.asarray(x_prev)
    work_dtype = x.dtype if x.dtype in (xp.float32, xp.float64) else xp.float64
    x = x.astype(work_dtype, copy=False)
    x_prev = x_prev.astype(work_dtype, copy=False)

    d, grad = trilinear_sdf_batch(xp, x, origin, cell, data)
    B = int(x.shape[0])

    zeros_f = xp.zeros((B, 3), dtype=work_dtype)
    zeros_H = xp.zeros((B, 3, 3), dtype=work_dtype)

    grad_sq = xp.sum(grad * grad, axis=1)
    norm = xp.sqrt(xp.maximum(grad_sq, 0.0))
    valid_n = norm > 1e-12
    safe_norm = xp.where(valid_n, norm, xp.ones_like(norm))
    n = grad / safe_norm[:, None]
    n = xp.where(valid_n[:, None], n, zeros_f)

    pen = xp.maximum(-d, 0.0)
    load = float(k_sdf) * pen
    mask_n = (d < 0.0) & valid_n

    outer_nn = n[:, :, None] * n[:, None, :]
    f_n = xp.where(mask_n[:, None], load[:, None] * n, zeros_f)
    H_n = xp.where(
        mask_n[:, None, None],
        float(k_sdf) * outer_nn,
        zeros_H,
    )

    f_t = zeros_f
    H_t = zeros_H

    if dt > 0.0 and (kf > 0.0 or (friction_mu is not None and friction_mu > 0.0)):
        v = (x - x_prev) / float(dt)
        vn = xp.sum(v * n, axis=1)
        v_t = v - vn[:, None] * n
        speed = xp.sqrt(xp.maximum(xp.sum(v_t * v_t, axis=1), 0.0))
        eps = max(float(eps_u), 1e-12)
        denom = speed + eps

        eye3 = xp.eye(3, dtype=work_dtype)
        P_t = eye3[None, :, :] - outer_nn

        if friction_mu is not None and friction_mu > 0.0:
            mu = float(friction_mu)
            f_t_raw = -mu * load[:, None] * v_t / denom[:, None]
            c = mu * load / float(dt)
            H_zero = (c / denom)[:, None, None] * P_t
            if lagged_friction:
                # Freeze the slip denominator for this local Newton block.
                # This majorizes the sliding Hessian without changing force.
                H_raw = H_zero
            else:
                safe_speed = xp.where(speed > 1e-12, speed, xp.ones_like(speed))
                v_hat = v_t / safe_speed[:, None]
                outer_vh = v_hat[:, :, None] * v_hat[:, None, :]
                H_slide = c[:, None, None] * (
                    P_t / denom[:, None, None]
                    - (speed / (denom * denom))[:, None, None] * outer_vh
                )
                H_raw = xp.where(
                    (speed > 1e-12)[:, None, None], H_slide, H_zero
                )
            active = (d < float(sdf_threshold)) & valid_n & (load > 0.0)
            f_t = xp.where(active[:, None], f_t_raw, zeros_f)
            H_t = xp.where(active[:, None, None], H_raw, zeros_H)
        elif kf > 0.0:
            f_t_raw = -float(kf) * v_t
            H_raw = (float(kf) / float(dt)) * P_t
            active = (d < float(sdf_threshold)) & valid_n
            f_t = xp.where(active[:, None], f_t_raw, zeros_f)
            H_t = xp.where(active[:, None, None], H_raw, zeros_H)

    force = f_n + f_t
    hessian = H_n + H_t
    return force, hessian


def compute_sdf_contact_reference_np(
    x,
    x_prev,
    dt,
    sdf,
    *,
    k_sdf=2000.0,
    kf=50.0,
    friction_mu=None,
    sdf_threshold=0.05,
    eps_u=1e-8,
    plane_y=None,
    k_plane=1000.0,
):
    """CPU NumPy reference for SDF contact with optional Y-plane contact."""
    origin, cell, data = extract_sdf_arrays(sdf)
    force, hessian = sdf_contact_terms_xp(
        np,
        np.asarray(x, dtype=np.float64),
        np.asarray(x_prev, dtype=np.float64),
        dt,
        origin,
        cell,
        data,
        k_sdf=k_sdf,
        kf=kf,
        friction_mu=friction_mu,
        sdf_threshold=sdf_threshold,
        eps_u=eps_u,
    )

    if plane_y is not None:
        y = np.asarray(x, dtype=np.float64)[:, 1]
        pen = float(plane_y) - y
        mask = pen > 0.0
        force[:, 1] += np.where(mask, float(k_plane) * pen, 0.0)
        hessian[:, 1, 1] += np.where(mask, float(k_plane), 0.0)

    return force, hessian


def make_sdf_device_contact(
    sdf=None,
    *,
    upload_dtype=None,
    k_sdf=2000.0,
    kf=50.0,
    friction_mu=None,
    sdf_threshold=0.05,
    eps_u=1e-8,
    plane_y=None,
    k_plane=1000.0,
    lagged_friction=False,
):
    """Build pure-GPU device contact callback for SDF and optional Y-plane.

    Pass upload_dtype to upload at construction, otherwise cache on first use.
    Callback performs no CPU SDF query and no host-device synchronization.
    """
    if cp is None:
        raise RuntimeError(
            "CuPy is required for make_sdf_device_contact. "
            "Install requirements-cuda.txt on an NVIDIA CUDA machine."
        )
    if not _cupy_available():
        raise RuntimeError(
            "CUDA device is not available for make_sdf_device_contact."
        )

    origin_np, cell, data_np = (
        (None, 1.0, None)
        if sdf is None
        else extract_sdf_arrays(sdf)
    )

    dtype_cache = {}

    def get_arrays(dtype):
        key = np.dtype(dtype)
        cached = dtype_cache.get(key)
        if cached is not None:
            return cached
        if data_np is None:
            cached = (None, None)
        else:
            cached = (
                cp.asarray(origin_np, dtype=key),
                cp.asarray(data_np, dtype=key),
            )
        dtype_cache[key] = cached
        return cached

    if upload_dtype is not None:
        get_arrays(upload_dtype)

    def callback(x, vertices, previous, dt):
        dtype = x.dtype
        verts = cp.asarray(vertices, dtype=cp.int32)
        B = int(verts.size)
        force = cp.zeros((B, 3), dtype=dtype)
        hessian = cp.zeros((B, 3, 3), dtype=dtype)

        x_batch = x[verts]
        prev_batch = previous[verts]

        if data_np is not None:
            origin_g, data_g = get_arrays(dtype)
            f_sdf, H_sdf = sdf_contact_terms_xp(
                cp,
                x_batch,
                prev_batch,
                dt,
                origin_g,
                cell,
                data_g,
                k_sdf=k_sdf,
                kf=kf,
                friction_mu=friction_mu,
                sdf_threshold=sdf_threshold,
                eps_u=eps_u,
                lagged_friction=lagged_friction,
            )
            force = force + f_sdf
            hessian = hessian + H_sdf

        if plane_y is not None:
            y = x_batch[:, 1]
            pen = float(plane_y) - y
            mask = pen > 0.0
            force[:, 1] = force[:, 1] + cp.where(
                mask, float(k_plane) * pen, 0.0
            )
            hessian[:, 1, 1] = hessian[:, 1, 1] + cp.where(
                mask, float(k_plane), 0.0
            )

        return force, hessian

    return callback


def make_combined_device_contact(
    *,
    sdf=None,
    sphere_data=None,
    pairs=None,
    plane_y=None,
    k_plane=1000.0,
    k_sdf=2000.0,
    kf=50.0,
    friction_mu=None,
    sdf_threshold=0.05,
    eps_u=1e-8,
    k_sphere=1000.0,
    sphere_friction_mu=0.0,
    sphere_eps_u=1e-8,
    spatial_hash_margin=0.0,
    brute_force=False,
    spatial_hash_cell=None,
):
    """Combine SDF/plane GPU callback with sphere-contact GPU callback."""
    if cp is None or not _cupy_available():
        raise RuntimeError(
            "CUDA/CuPy is required for make_combined_device_contact."
        )

    callbacks = []

    if sdf is not None or plane_y is not None:
        callbacks.append(
            make_sdf_device_contact(
                sdf,
                k_sdf=k_sdf,
                kf=kf,
                friction_mu=friction_mu,
                sdf_threshold=sdf_threshold,
                eps_u=eps_u,
                plane_y=plane_y,
                k_plane=k_plane,
            )
        )

    if sphere_data is not None:
        from .sphere_contacts import make_sphere_device_contact

        sphere_callback = make_sphere_device_contact(
            sphere_data,
            pairs=pairs,
            k_normal=k_sphere,
            friction_mu=sphere_friction_mu,
            eps_u=sphere_eps_u,
            spatial_hash_margin=spatial_hash_margin,
            brute_force=brute_force,
            spatial_hash_cell=spatial_hash_cell,
        )
        callbacks.append(sphere_callback)

    if not callbacks:
        raise ValueError("At least one contact source must be configured")

    def combined(x, vertices, previous, dt):
        total_f = None
        total_H = None
        for cb in callbacks:
            f, H = cb(x, vertices, previous, dt)
            if total_f is None:
                total_f, total_H = f, H
            else:
                total_f = total_f + f
                total_H = total_H + H
        return total_f, total_H

    if sphere_data is not None:
        combined.prepare_step = sphere_callback.prepare_step
    return combined
