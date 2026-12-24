"""G01 headless comparison of host and device sphere contacts on CUDA VBD."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_viewer import (
    GRAVITY, LEVELS, cuda_unavailable, hardware, physics_summary, positive,
)
from src.collision.sphere_contacts import SphereProxyData, make_sphere_device_contact
from src.viewer.physics import StepMetrics, VBDSimulation, sphere_contacts


class DeviceScene(VBDSimulation):
    """Keep the viewer's independent solvers, adaptive proxies and ground response."""

    def device_pairs(self, solid, proxies, radii, pairs, offset, surface_radii, weights, metrics):
        import cupy as cp

        # Local vertices precede a frozen tail of predicted neighbor centers.
        n = len(solid.x)
        left, right = np.array([(i, j) for i, js in pairs.items() for j in js]).T
        local = np.zeros(n)
        local[solid.surface] = surface_radii
        local_weight = np.zeros(n)
        local_weight[solid.surface] = solid.proxies.weight
        # Duplicate endpoints per edge to reproduce the viewer's geometric
        # mean with the device callback's arithmetic weight reduction.
        pair_weight = np.sqrt(local_weight[left] * weights[right - n])
        count = len(left)
        ids = np.arange(count)
        data = SphereProxyData(
            vertex_indices=np.r_[left, right],
            object_ids=np.repeat([0, 1], count),
            proxy_ids=np.tile(ids, 2),
            radii=np.r_[local[left], radii[right - n]],
            insets=np.zeros(2 * count),
            weights=np.tile(pair_weight, 2),
        )
        sphere = make_sphere_device_contact(
            data, pairs=np.column_stack((ids, ids + count)), k_normal=650.,
            friction_mu=0., active_counts=self.counts,
        )
        points = cp.asarray(np.vstack((solid.x + offset, proxies)))
        offsets = cp.asarray(offset)
        # The tail already contains all predicted neighbors. No relative
        # velocities are needed for the viewer's frictionless sphere pairs.
        sphere.prepare_step(points, points)

        def combined(x, vertices, previous, dt):
            force, hessian = self.device_ground(x, vertices, previous, dt)
            self.ground_counts.append(cp.count_nonzero(force[:, 1] > 0))
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            points[vertices] = x[vertices] + offsets[vertices]
            f, h = sphere(points, vertices, points, dt)
            result = force + f, hessian + h
            end.record()
            self.events.append((start, end))
            return result

        return combined

    def step(self, gravity, grab, *, metrics=None):
        import cupy as cp

        if metrics is None:
            metrics = StepMetrics()
        self.events, self.counts = [], []
        start = perf_counter_ns()
        callbacks = sphere_contacts(self.solids, self.dt, gravity, metrics,
                                    factory=self.device_pairs)
        cp.cuda.get_current_stream().synchronize()
        metrics.search_ns = perf_counter_ns() - start
        for solid, cb in zip(self.solids, callbacks):
            self.ground_counts = []
            solid.advance(gravity, grab, self.dt, self.iterations, None,
                          cb or self.device_ground, metrics,
                          ground_counts=self.ground_counts if cb else None)
        metrics.contact_ns = round(sum(cp.cuda.get_elapsed_time(a, b)
                                       for a, b in self.events) * 1e6)
        if self.counts:
            metrics.active_pairs = int(cp.stack(self.counts).sum().get())


def run_case(faces, device, steps, warmup):
    cls = DeviceScene if device else VBDSimulation
    scene = cls(backend="cuda", iterations=2, subdivisions=LEVELS[faces])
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
