"""Compare warmed-up CPU and CUDA solver step time on a fixed tetrahedral grid."""

from argparse import ArgumentParser
from itertools import permutations, product
from statistics import median
from time import perf_counter

import numpy as np

from src.solver import VBD_Solver


def make_grid(side):
    indices = np.arange(side ** 3).reshape((side,) * 3)
    rest = np.indices(indices.shape).reshape(3, -1).T / (side - 1)
    axes = np.eye(3, dtype=int)
    corners = np.stack([np.vstack((np.zeros(3, dtype=int), axes[list(order)].cumsum(axis=0)))
                        for order in permutations(range(3))])
    cells = np.array(list(product(range(side - 1), repeat=3)))
    coordinates = cells[:, None, None, :] + corners[None, :, :, :]
    tets = indices[tuple(coordinates.reshape(-1, 4, 3).transpose(2, 0, 1))]
    return rest, tets


def measure(solver, positions, velocities, steps, iterations, readback=None):
    dt = 1 / 120
    for _ in range(3):
        positions, velocities = solver.step(positions, velocities, dt, iterations=iterations)
        if readback is not None:
            readback(positions)
    timings = []
    for _ in range(steps):
        start = perf_counter()
        positions, velocities = solver.step(positions, velocities, dt, iterations=iterations)
        if readback is not None:
            readback(positions)
        timings.append(perf_counter() - start)
    return median(timings) * 1000


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=15, help="vertices per axis")
    parser.add_argument("--steps", type=int, default=20, help="timed steps per measurement")
    parser.add_argument("--iterations", type=int, default=8, help="VBD sweeps per step")
    args = parser.parse_args()
    if args.side < 2 or min(args.steps, args.iterations) < 1:
        parser.error("side must be at least 2 and steps/iterations must be positive")

    rest, tets = make_grid(args.side)
    config = dict(mu=1e4, lambda_=5e4, density=1000, damping=0.005,
                  fixed_vertices=np.flatnonzero(rest[:, 1] == 0))
    cuda = VBD_Solver(rest, tets, backend="cuda", **config)
    import cupy as cp

    cpu = VBD_Solver(rest, tets, **config)
    initial_v = np.zeros_like(rest)
    x_gpu = cp.asarray(rest, dtype=cp.float32)
    v_gpu = cp.zeros_like(x_gpu)
    cpu_ms = measure(cpu, rest, initial_v, args.steps, args.iterations)
    cuda_ms = measure(cuda, x_gpu, v_gpu, args.steps, args.iterations)
    readback_ms = measure(cuda, x_gpu, v_gpu, args.steps, args.iterations, cp.asnumpy)
    print(f"{len(rest):,} vertices; {len(tets):,} tetrahedra; {args.iterations} sweeps; no collision or rendering")
    print(f"CPU float64: {cpu_ms:.3f} ms/step")
    print(f"CUDA float32, device state: {cuda_ms:.3f} ms/step ({cpu_ms / cuda_ms:.1f}x)")
    print(f"CUDA float32, with position readback: {readback_ms:.3f} ms/step")


if __name__ == "__main__":
    main()
