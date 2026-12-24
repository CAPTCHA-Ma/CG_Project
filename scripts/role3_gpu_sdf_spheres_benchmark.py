"""Benchmark combined GPU SDF and sphere device contacts.

Reports SDF resolution, GPU SDF memory, and callback timing.
Verifies no CPU SDF query occurs during GPU color-iteration callbacks.
"""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.collision.sdf_gpu import (
    _cupy_available,
    make_combined_device_contact,
)
from src.collision.sphere_contacts import SphereProxyData
from src.geometry.sdf import SDF
from src.solver import VBD_Solver


def _build_sphere_sdf(resolution=64):
    origin = np.zeros(3, dtype=np.float64)
    extent = 1.0
    cell = extent / max(resolution - 1, 1)
    xs = np.arange(resolution) * cell
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    center = 0.5
    data = np.sqrt((X - center) ** 2 + (Y - center) ** 2 + (Z - center) ** 2) - 0.3
    return SDF(origin, cell, data.astype(np.float64))


class _SDFSpy:
    def __init__(self, sdf):
        self.origin = sdf.origin
        self.cell = sdf.cell
        self.data = sdf.data
        self.query_calls = 0

    def query_sdf(self, x):
        self.query_calls += 1
        raise AssertionError("CPU SDF query invoked during GPU contact")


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
    rest = np.vstack(rests)
    tets = np.vstack(tets)
    data = SphereProxyData(
        vertex_indices=np.array(vi, dtype=np.int64),
        object_ids=np.array(obj, dtype=np.int64),
        proxy_ids=np.zeros(3, dtype=np.int64),
        radii=np.array([0.15, 0.15, 0.15], dtype=np.float64),
        insets=np.zeros(3),
        weights=np.ones(3),
    )
    return rest, tets, data


def main():
    if not _cupy_available():
        print("[Issue7] CUDA/CuPy unavailable; skipping GPU SDF+sphere benchmark.")
        return 0

    import cupy as cp

    resolution = 64
    base_sdf = _build_sphere_sdf(resolution=resolution)
    spy = _SDFSpy(base_sdf)
    rest, tets, sphere_data = _three_tet_scene()

    cb = make_combined_device_contact(
        sdf=spy,
        sphere_data=sphere_data,
        pairs=None,
        plane_y=-1.0,
        k_plane=500.0,
        k_sdf=1000.0,
        kf=50.0,
        friction_mu=0.3,
        k_sphere=1000.0,
        sphere_friction_mu=0.3,
        spatial_hash_margin=0.02,
    )

    # Measure device_contact callback timing on full vertex batch
    x_gpu = cp.asarray(rest, dtype=cp.float64)
    prev_gpu = x_gpu.copy()
    verts = cp.arange(len(rest), dtype=cp.int32)
    for _ in range(5):
        cb(x_gpu, verts, prev_gpu, 0.01)
        cp.cuda.Stream.null.synchronize()
    repeats = 50
    t0 = perf_counter()
    for _ in range(repeats):
        cb(x_gpu, verts, prev_gpu, 0.01)
    cp.cuda.Stream.null.synchronize()
    cb_ms = (perf_counter() - t0) * 1000.0 / repeats

    sdf_gpu_bytes = int(spy.data.nbytes)  # CPU bytes; GPU uploaded dtype may match float64
    print(f"[Issue7] SDF resolution: {base_sdf.data.shape}")
    print(f"[Issue7] SDF array bytes: {sdf_gpu_bytes}")
    print(f"[Issue7] device_contact callback time: {cb_ms:.4f} ms/call")

    # Full CUDA VBD run: SDF + spheres in same scene, no CPU SDF query during iterations
    solver = VBD_Solver(
        rest,
        tets,
        mu=100.0,
        lambda_=500.0,
        damping=0.01,
        backend="cuda",
        cuda_dtype="float64",
    )
    x = cp.asarray(rest, dtype=cp.float64)
    v = cp.zeros_like(x)
    for _ in range(3):
        x, v = solver.step(
            x,
            v,
            0.01,
            iterations=3,
            gravity=(0.0, 0.0, 0.0),
            device_contact=cb,
        )
    cp.cuda.Stream.null.synchronize()
    print(f"[Issue7] CPU SDF query calls during GPU iterations: {spy.query_calls}")
    print(f"[Issue7] finite={bool(cp.all(cp.isfinite(x)) and cp.all(cp.isfinite(v)))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())