"""G01 headless comparison of host and device sphere contacts on CUDA VBD."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter_ns


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_viewer import (
    GRAVITY, LEVELS, cuda_unavailable, hardware, physics_summary, positive,
)
from src.viewer.physics import StepMetrics, VBDSimulation


def run_case(faces, device, steps, warmup):
    scene = VBDSimulation(backend="cuda", iterations=2, subdivisions=LEVELS[faces],
                          host_spheres=not device)
    samples = []

    def advance():
        metrics = StepMetrics()
        start = perf_counter_ns()
        scene.step(GRAVITY, None, metrics=metrics)
        elapsed = perf_counter_ns() - start
        return dict(asdict(metrics), total_ns=elapsed)

    for _ in range(warmup):
        advance()
    scene.reset()
    for _ in range(steps):
        samples.append(advance())
    return dict(backend="cuda", sphere_callback="device" if device else "host",
                faces_per_ball=faces, dt_seconds=scene.dt, iterations=scene.iterations,
                physics_steps=steps, physics=physics_summary(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", type=int, nargs="+", choices=LEVELS, default=list(LEVELS))
    parser.add_argument("--steps", type=positive, default=90)
    parser.add_argument("--warmup-steps", type=positive, default=35)
    parser.add_argument("--output", type=Path, default=Path("outputs/role3_g01.json"))
    args = parser.parse_args()
    reason = cuda_unavailable()
    report = dict(hardware=hardware(), warmup_steps=args.warmup_steps, runs=[], skipped=reason)
    if reason:
        print("Skipping CUDA comparison:", reason)
    else:
        import cupy as cp

        report["hardware"]["cupy"] = cp.__version__
        for faces in args.faces:
            for device in (False, True):
                row = run_case(faces, device, args.steps, args.warmup_steps)
                report["runs"].append(row)
                totals = row["physics"]["all"]["total_ms"]
                print(f"{faces:4} {row['sphere_callback']:6} mean {totals['mean']:.3f} ms "
                      f"P95 {totals['p95']:.3f} ms", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
