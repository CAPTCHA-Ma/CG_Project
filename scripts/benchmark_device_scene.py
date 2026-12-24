"""Run with python -m scripts.benchmark_device_scene on a CUDA machine."""

import argparse
import json
from dataclasses import asdict

import numpy as np

from scripts.benchmark_viewer import GRAVITY, positive
from src.viewer.physics import Solid, StepMetrics, VBDSimulation, sphere_mesh


def run(count, steps):
    import cupy as cp

    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        scene = VBDSimulation(backend="cuda", sync_display=False)
        scene.solids.clear()
        scene.bodies.clear()
        for i in range(count):
            center = (1.9*(i % 5 - 2), 1.1 + 1.9*(i // 25), 1.9*((i // 5) % 5 - 2))
            scene.solids.append(Solid(sphere_mesh(center, 1.), str(i), (0., 0., 1.),
                                      "standard", "cuda"))
        scene.bodies.extend(scene.solids)
        for _ in range(2):
            scene.step(GRAVITY, None, metrics=StepMetrics())
        scene.reset()
        samples = []
        for _ in range(steps):
            metrics = StepMetrics()
            scene.step(GRAVITY, None, metrics=metrics)
            samples.append(asdict(metrics))
        return dict(balls=count, peak_pool_bytes=pool.total_bytes(),
                    mean_search_ms=np.mean([s["search_ns"] for s in samples])/1e6,
                    mean_pairs=np.mean([s["candidate_pairs"] for s in samples])/2,
                    samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=positive, default=5)
    args = parser.parse_args()
    for n in (3, 10, 20, 50):
        print(json.dumps(run(n, args.steps)), flush=True)
