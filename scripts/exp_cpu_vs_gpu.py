"""Experiment 5: CPU vs. CUDA single-mesh and batched multi-body VBD scaling benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from scripts.benchmark_vbd import make_grid
from src.geometry.tentacle_ball import tentacle_ball
from src.solver import BatchedCudaSolver, VBD_Solver
from src.viewer.physics import sphere_mesh


def _bench_solver(solver, x0, v0, *, dt=1.0 / 60.0, iterations=5, warmup=5, steps=30,
                  sync=None, readback=None):
    x, v = x0.copy(), v0.copy()
    for _ in range(warmup):
        x, v = solver.step(x, v, dt, iterations=iterations)
        if readback is not None:
            readback(x)
    if sync is not None:
        sync()
    times = []
    for _ in range(steps):
        t0 = perf_counter()
        x, v = solver.step(x, v, dt, iterations=iterations)
        if readback is not None:
            readback(x)
        if sync is not None:
            sync()
        times.append((perf_counter() - t0) * 1000.0)
    return dict(
        mean_ms=round(float(np.mean(times)), 4),
        median_ms=round(float(median(times)), 4),
        p95_ms=round(float(np.percentile(times, 95)), 4),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/report_data"))
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--steps", type=int, default=25)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import cupy as cp

    device_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf8", errors="replace")
    print(f"GPU: {device_name}")

    def gpu_sync():
        cp.cuda.Stream.null.synchronize()

    # Part A: Single-mesh CPU vs CUDA scaling across project meshes + structured tet grids
    cases = []
    for name, label, m in (
        ("sphere_80", "光滑球 80面", sphere_mesh(np.zeros(3), 0.88, subdivisions=1)),
        ("sphere_320", "光滑球 320面", sphere_mesh(np.zeros(3), 0.88, subdivisions=2)),
        ("sphere_1280", "光滑球 1280面", sphere_mesh(np.zeros(3), 0.88, subdivisions=3)),
        ("tentacle_80", "触须球 80基面", tentacle_ball(np.zeros(3), 0.74, subdivisions=1)),
        ("tentacle_320", "触须球 320基面", tentacle_ball(np.zeros(3), 0.74, subdivisions=2)),
    ):
        cases.append((name, label, m["vertices"], m["tets"], m))

    for side in (10, 15, 20, 25):
        rest, tets = make_grid(side)
        cases.append((f"grid_{side}", f"四面体网格 {side}³", rest, tets, None))

    single_rows = []
    for name, label, rest, tets, mesh_dict in cases:
        cfg = dict(mu=480.0, lambda_=1920.0, density=1.0, damping=0.008)
        if mesh_dict is not None:
            cpu_solver = VBD_Solver.from_mesh_data(mesh_dict, backend="cpu", **cfg)
            gpu_solver = VBD_Solver.from_mesh_data(mesh_dict, backend="cuda", **cfg)
        else:
            fixed = np.flatnonzero(rest[:, 1] == 0)
            cpu_solver = VBD_Solver(rest, tets, fixed_vertices=fixed, backend="cpu", **cfg)
            gpu_solver = VBD_Solver(rest, tets, fixed_vertices=fixed, backend="cuda", **cfg)

        v0_cpu = np.zeros_like(rest)
        x0_gpu = cp.asarray(rest, dtype=cp.float32)
        v0_gpu = cp.zeros_like(x0_gpu)

        cpu_steps = args.steps if len(tets) <= 20000 else 8
        cpu_stat = _bench_solver(cpu_solver, rest, v0_cpu, iterations=args.iterations, warmup=2, steps=cpu_steps)
        gpu_stat = _bench_solver(gpu_solver, x0_gpu, v0_gpu, iterations=args.iterations, warmup=5, steps=args.steps, sync=gpu_sync)
        gpu_rb = _bench_solver(gpu_solver, x0_gpu, v0_gpu, iterations=args.iterations, warmup=3, steps=args.steps, sync=gpu_sync, readback=cp.asnumpy)

        speedup = round(cpu_stat["median_ms"] / max(gpu_stat["median_ms"], 1e-6), 2)
        row = dict(
            name=name,
            label=label,
            vertices=len(rest),
            tets=len(tets),
            num_colors=len(cpu_solver._batches),
            iterations=args.iterations,
            cpu_median_ms=cpu_stat["median_ms"],
            cpu_mean_ms=cpu_stat["mean_ms"],
            cuda_median_ms=gpu_stat["median_ms"],
            cuda_mean_ms=gpu_stat["mean_ms"],
            cuda_readback_median_ms=gpu_rb["median_ms"],
            speedup_x=speedup,
        )
        single_rows.append(row)
        print(f"  {name:14s} | V={len(rest):6d} T={len(tets):6d} K={len(cpu_solver._batches):2d} "
              f"| CPU={cpu_stat['median_ms']:8.3f} ms | CUDA={gpu_stat['median_ms']:6.3f} ms "
              f"| Speedup={speedup:6.1f}x")

    # Part B: BatchedCudaSolver elastic scaling on hero 320-base tentacle balls (1..216 balls = up to 1.1M tets)
    print("\n=== Hero Tentacle Ball Batched CUDA Scaling (5 VBD iters, pure elastic solve) ===")
    base_ball = tentacle_ball(np.zeros(3), 0.74, subdivisions=2)
    batched_rows = []
    for count in (1, 9, 36, 72, 144, 216):
        solvers = [
            VBD_Solver.from_mesh_data(
                base_ball, mu=40.0, lambda_=600.0, damping=0.008, min_j=0.10, backend="cuda"
            )
            for _ in range(count)
        ]
        batched = BatchedCudaSolver(solvers)
        x_all = cp.tile(cp.asarray(base_ball["vertices"], dtype=cp.float32), (count, 1))
        v_all = cp.zeros_like(x_all)
        stat = _bench_solver(batched, x_all, v_all, iterations=args.iterations, warmup=4, steps=20, sync=gpu_sync)
        pool_mib = round(cp.get_default_memory_pool().used_bytes() / (1024 ** 2), 1)
        row = dict(
            balls=count,
            vertices=count * len(base_ball["vertices"]),
            tets=count * len(base_ball["tets"]),
            tentacles=count * 320,
            num_colors=len(batched._batches),
            iterations=args.iterations,
            cuda_batched_median_ms=stat["median_ms"],
            cuda_batched_mean_ms=stat["mean_ms"],
            cuda_batched_p95_ms=stat["p95_ms"],
            throughput_mtets_per_s=round((count * len(base_ball["tets"]) / 1e6) / (stat["median_ms"] / 1000.0), 2),
            pool_used_mib=pool_mib,
        )
        batched_rows.append(row)
        print(f"  {count:3d} balls | V={row['vertices']:7,d} T={row['tets']:9,d} "
              f"| {stat['median_ms']:7.3f} ms/step | {row['throughput_mtets_per_s']:6.2f} Mtets/s")
        del batched, solvers, x_all, v_all
        cp.get_default_memory_pool().free_all_blocks()

    out = dict(device=device_name, single_mesh=single_rows, hero_batched=batched_rows)
    (args.out_dir / "exp5_cpu_vs_gpu.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    with (args.out_dir / "exp5_single_mesh.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(single_rows[0].keys()))
        w.writeheader()
        w.writerows(single_rows)
    with (args.out_dir / "exp5_hero_batched.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(batched_rows[0].keys()))
        w.writeheader()
        w.writerows(batched_rows)


if __name__ == "__main__":
    main()
