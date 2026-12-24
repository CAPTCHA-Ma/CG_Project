"""G01 three-ball CUDA device-contact benchmark with no static obstacles."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.collision.sphere_contacts import (
    SphereProxyData,
    compute_sphere_contact_reference,
    generate_candidate_pairs_cpu,
    make_sphere_device_contact,
)
from src.solver import VBD_Solver


def _cuda_available():
    try:
        import cupy as cp
    except ImportError:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def _three_tet_scene():
    base = np.array(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        dtype=np.float64,
    )
    centers = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.15, 0.0, 0.0]),
        np.array([0.0, 0.15, 0.0]),
    ]
    rests = []
    tets = []
    vi = []
    obj = []
    for k, c in enumerate(centers):
        offset = 4 * k
        rests.append(base + c)
        tets.append(np.array([[0, 1, 2, 3]], dtype=np.int64) + offset)
        vi.append(offset)
        obj.append(k)
    return (
        np.vstack(rests),
        np.vstack(tets),
        SphereProxyData(
            vertex_indices=np.array(vi, dtype=np.int64),
            object_ids=np.array(obj, dtype=np.int64),
            proxy_ids=np.zeros(3, dtype=np.int64),
            radii=np.array([0.15, 0.15, 0.15], dtype=np.float64),
            insets=np.zeros(3),
            weights=np.ones(3),
        ),
    )


def main():
    if not _cuda_available():
        print("[G01] CUDA/CuPy unavailable; skipping GPU three-ball benchmark.")
        return 0

    import cupy as cp

    rest, tets, data = _three_tet_scene()
    pairs = generate_candidate_pairs_cpu(rest, data)
    print(f"[G01] three-ball candidate pairs: {len(pairs)}")

    k_normal = 1000.0
    friction_mu = 0.3
    dt = 0.01

    # CPU reference response timing on fixed snapshot
    x_cpu = rest.copy()
    x_prev_cpu = rest.copy()
    for _ in range(3):
        compute_sphere_contact_reference(
            x_cpu, x_prev_cpu, dt, data,
            pairs=pairs, k_normal=k_normal, friction_mu=friction_mu,
        )
    t0 = perf_counter()
    repeats = 50
    for _ in range(repeats):
        compute_sphere_contact_reference(
            x_cpu, x_prev_cpu, dt, data,
            pairs=pairs, k_normal=k_normal, friction_mu=friction_mu,
        )
    cpu_ms = (perf_counter() - t0) * 1000.0 / repeats

    # GPU device_contact callback timing on same fixed snapshot
    cb = make_sphere_device_contact(
        data, pairs=pairs, k_normal=k_normal, friction_mu=friction_mu
    )
    x_gpu = cp.asarray(x_cpu, dtype=cp.float64)
    prev_gpu = cp.asarray(x_prev_cpu, dtype=cp.float64)
    vertices_gpu = cp.arange(len(x_cpu), dtype=cp.int32)
    for _ in range(5):
        cb(x_gpu, vertices_gpu, prev_gpu, dt)
        cp.cuda.Stream.null.synchronize()
    t0 = perf_counter()
    for _ in range(repeats):
        cb(x_gpu, vertices_gpu, prev_gpu, dt)
    cp.cuda.Stream.null.synchronize()
    gpu_ms = (perf_counter() - t0) * 1000.0 / repeats

    print(f"[G01] CPU reference response: {cpu_ms:.4f} ms/call")
    print(f"[G01] CUDA device_contact response: {gpu_ms:.4f} ms/call")
    if gpu_ms > 0.0:
        print(f"[G01] speedup: {cpu_ms / gpu_ms:.2f}x")

    # Full CUDA solver three-ball scene with device_contact only
    solver = VBD_Solver(
        rest,
        tets,
        mu=100.0,
        lambda_=500.0,
        damping=0.01,
        backend="cuda",
        cuda_dtype="float64",
    )
    solver_cb = make_sphere_device_contact(
        data, pairs=None, k_normal=k_normal, friction_mu=friction_mu
    )
    x = cp.asarray(rest, dtype=cp.float64)
    v = cp.zeros_like(x)
    t0 = perf_counter()
    steps = 5
    for _ in range(steps):
        x, v = solver.step(
            x,
            v,
            dt,
            iterations=3,
            gravity=(0.0, 0.0, 0.0),
            device_contact=solver_cb,
        )
    cp.cuda.Stream.null.synchronize()
    total_ms = (perf_counter() - t0) * 1000.0
    print(f"[G01] CUDA VBD three-ball steps: {total_ms:.3f} ms total, "
          f"{total_ms / steps:.3f} ms/step")
    print(f"[G01] finite={bool(cp.all(cp.isfinite(x)) and cp.all(cp.isfinite(v)))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())