"""Compare complete CUDA physics steps, separately sampling instrumented costs."""

import argparse
from collections import Counter
import ctypes
import gc
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from scripts.benchmark_viewer import GRAVITY, cuda_unavailable, positive, stats
from src.solver.vbd_cuda import CudaSolver
from src.viewer.physics import Solid, StepMetrics, VBDSimulation, sphere_mesh


def build(count, mode, obstacle, subdivisions):
    scene = VBDSimulation(backend="cuda", sync_display=False, obstacle=obstacle,
                          sphere_friction=.3, subdivisions=subdivisions, batch_mode=mode)
    if count != 3:
        # Same topology at all scales, with overlapping proxies from step one.
        scene.solids.clear()
        for i in range(count):
            center = (1.85*(i % 5 - 2), 1.01 + 1.85*(i // 25), 1.85*((i // 5) % 5 - 2))
            scene.solids.append(Solid(sphere_mesh(center, 1., subdivisions), str(i),
                                      (0., 0., 1.), "standard", "cuda"))
        scene.bodies = [*scene.solids, *[b for b in scene.bodies if not b.dynamic]]
    return scene


def trace_driver(scene, path, steps):
    """Optional CUPTI driver callbacks. Keep Python instrumentation outside timed runs."""
    class CallbackData(ctypes.Structure):
        _fields_ = [("site", ctypes.c_int), ("name", ctypes.c_char_p)]

    callback_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint,
                                    ctypes.POINTER(CallbackData))
    counts = Counter()

    @callback_type
    def on_driver_call(user, domain, cbid, data):
        if data.contents.site == 0:  # CUPTI_API_ENTER
            counts[data.contents.name.decode()] += 1

    lib = ctypes.CDLL(str(Path(path).resolve()))
    handle = ctypes.c_void_p()
    scene.reset()
    if lib.cuptiSubscribe(ctypes.byref(handle), on_driver_call, None):
        raise RuntimeError("CUPTI subscription failed")
    try:
        if lib.cuptiEnableDomain(1, handle, 1):  # CUPTI_CB_DOMAIN_DRIVER_API
            raise RuntimeError("CUPTI driver tracing failed")
        for _ in range(steps):
            scene.step(GRAVITY, None)
    finally:
        lib.cuptiUnsubscribe(handle)
    return {name: n / steps for name, n in counts.items()
            if name.startswith(("cuLaunchKernel", "cuMemcpyDtoH", "cuMemAlloc"))
            or "Synchronize" in name}


def profile(scene, pool, steps):
    import cupy as cp

    class Allocations(cp.cuda.MemoryHook):
        requests = 0
        requested_bytes = 0
        peak = pool.used_bytes()

        def malloc_postprocess(self, *, size, **kwargs):
            self.requests += 1
            self.requested_bytes += size
            self.peak = max(self.peak, pool.used_bytes())

    scene.reset()
    samples = []
    alloc = Allocations()
    launch = CudaSolver._launch
    launches = 0

    def counted(*args):
        nonlocal launches
        launches += 1
        launch(*args)

    with alloc, patch.object(CudaSolver, "_launch", staticmethod(counted)):
        for _ in range(steps):
            scene.step(GRAVITY, None)
    pool_bytes = pool.total_bytes()
    # Events, contact counters and their reductions add launches and allocation
    # requests. Capture these diagnostics in a separate replay.
    scene.reset()
    for _ in range(steps):
        metrics = StepMetrics()
        scene.step(GRAVITY, None, metrics=metrics)
        samples.append(metrics)
    fields = ("device_reads", "candidate_pairs", "active_pairs",
              "contact_ns", "search_ns", "solver_ns")
    return dict(vbd_launches=launches / steps, peak_used_bytes=alloc.peak, pool_bytes=pool_bytes,
                allocations_per_step=alloc.requests / steps,
                requested_bytes_per_step=alloc.requested_bytes / steps,
                **{k: np.mean([getattr(m, k) for m in samples]) for k in fields})


def measure(count, mode, args):
    import cupy as cp

    gc.collect()
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        scene = build(count, mode, args.obstacle, args.subdivisions)
        sync = cp.cuda.get_current_stream().synchronize
        for _ in range(args.warmup):
            scene.step(GRAVITY, None)
        sync()
        times = []
        runs = []
        for _ in range(args.repeats):
            scene.reset()
            sync()
            start = len(times)
            for _ in range(args.steps):
                t = perf_counter_ns()
                scene.step(GRAVITY, None)
                sync()
                times.append((perf_counter_ns() - t) / 1e6)
            runs.append(stats(times[start:]))
        steps = args.profile_steps or args.steps
        row = dict(balls=count, mode=mode, step_ms=stats(times), runs=runs,
                   profile=profile(scene, pool, steps))
        if args.cupti:
            row["driver_calls_per_step"] = trace_driver(scene, args.cupti, steps)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balls", type=positive, nargs="+", default=[3, 10, 20, 50])
    parser.add_argument("--steps", type=positive, default=30)
    parser.add_argument("--profile-steps", type=positive, help="replay this many steps for counters")
    parser.add_argument("--warmup", type=positive, default=5)
    parser.add_argument("--repeats", type=positive, default=2)
    parser.add_argument("--subdivisions", type=positive, default=1)
    modes = ["reference", "batch", "fused"]
    parser.add_argument("--modes", choices=modes, nargs="+", default=modes)
    parser.add_argument("--cupti", help="optional path to the NVIDIA CUPTI shared library")
    parser.add_argument("--obstacle")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if reason := cuda_unavailable():
        print(json.dumps({"skipped": reason}))
        return
    import cupy as cp

    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    options = {**vars(args), "cupti": bool(args.cupti)}
    report = dict(gpu=device["name"].decode(), cupy=cp.__version__,
                  runtime=cp.cuda.runtime.runtimeGetVersion(), options=options, results=[])
    for count in args.balls:
        for mode in args.modes:
            row = measure(count, mode, args)
            report["results"].append(row)
            print(json.dumps(row), flush=True)
            if args.output:
                args.output.parent.mkdir(exist_ok=True, parents=True)
                args.output.write_text(json.dumps(report, default=str, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
