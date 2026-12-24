"""Measure VBD scene physics and optional Polyscope frame cadence."""

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from src.viewer.core import Controller
from src.viewer.physics import StepMetrics, VBDSimulation


LEVELS = {80: 1, 320: 2, 1280: 3}
GRAVITY = np.array([0.0, -9.81, 0.0])


class BenchmarkedScene(VBDSimulation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.samples = []
        self.record = False

    def step(self, gravity, grab):
        if not self.record:
            return super().step(gravity, grab)
        metrics = StepMetrics()
        start = perf_counter_ns()
        super().step(gravity, grab, metrics=metrics)
        total_ns = perf_counter_ns() - start
        self.samples.append(dict(asdict(metrics), total_ns=total_ns))


def stats(values):
    if not values:
        return {"samples": 0, "mean": None, "p95": None, "max": None}
    return {"samples": len(values), "mean": float(np.mean(values)),
            "p95": float(np.percentile(values, 95)), "max": float(max(values))}


def physics_summary(samples):
    phases = {"all": samples, "free_fall": [], "ground_only": [], "interbody_contact": [],
              "candidates_only": []}
    for row in samples:
        if row["active_pairs"]:
            phase = "interbody_contact"
        elif row["ground_contacts"]:
            phase = "ground_only"
        elif row["candidate_pairs"]:
            phase = "candidates_only"
        else:
            phase = "free_fall"
        phases[phase].append(row)
    fields = (*StepMetrics.__dataclass_fields__, "total_ns")
    return {
        phase: {
            **{key.removesuffix("_ns") + "_ms": stats([row[key] / 1e6 for row in rows])
               for key in fields if key.endswith("_ns")},
            **{key: stats([row[key] for row in rows])
               for key in fields if not key.endswith("_ns")},
        }
        for phase, rows in phases.items()
    }


def measure_window(scene, frame_count):
    import polyscope as ps
    import polyscope.imgui as ui

    from src.viewer.polyscope_backend import PolyscopeBackend

    warm_frames = 12

    class MeasuredWindow(PolyscopeBackend):
        def __init__(self):
            self.timestamps = []
            self.sync_times = []

        def keys(self):
            pass

        def mouse(self, io):
            pass

        def tick(self):
            if min(ui.GetIO().DisplaySize) <= 0:
                return
            if len(self.timestamps) == warm_frames:
                scene.record = True
                self.c.playing = True
            self.timestamps.append(perf_counter_ns())
            if len(self.timestamps) <= warm_frames + frame_count:
                super().tick()

        def sync(self):
            start = perf_counter_ns()
            super().sync()
            if scene.record:
                self.sync_times.append((perf_counter_ns() - start) / 1e6)

    window = MeasuredWindow()
    ps.set_verbosity(0)
    window.run(Controller(scene), warm_frames + frame_count + 1)
    durations = np.diff(window.timestamps[warm_frames:]) / 1e6
    if not len(durations):
        raise RuntimeError("No window frame intervals were recorded")
    elapsed = float(durations.sum()) / 1000
    return {"frames": len(durations), "requested_frames": frame_count,
            "viewport_px": list(window.camera.size), "elapsed_seconds": elapsed,
            "fps": len(durations) / elapsed, "physics_steps_per_second": len(scene.samples) / elapsed,
            "frame_ms": stats(durations.tolist()), "viewer_sync_ms": stats(window.sync_times)}


def cpu_name():
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if sys.platform == "linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def hardware():
    try:
        query = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, check=True, timeout=5)
        gpus = query.stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        gpus = []
    return {"cpu": cpu_name(), "nvidia_gpus_and_drivers": gpus, "os": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__}


def cuda_unavailable():
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() == 0:
            return "No visible NVIDIA CUDA device"
    except (ImportError, RuntimeError, OSError) as exc:
        return str(exc)
    return None


def run_case(args, backend, scenario, faces):
    scene = BenchmarkedScene(backend=backend, iterations=args.iterations,
                             subdivisions=LEVELS[faces], single_sphere=scenario == "single",
                             proxy_model=args.proxy_model, sync_display=args.window)
    scene.record = True
    for _ in range(args.warmup_steps):
        scene.step(GRAVITY, None)
    scene.samples.clear()
    scene.record = False
    scene.reset()
    if args.window:
        window = measure_window(scene, args.frames)
    else:
        window = None
        scene.record = True
        for _ in range(args.steps):
            scene.step(GRAVITY, None)
    result = {"backend": backend, "scene": scenario, "faces_per_ball": faces,
              "proxy_model": args.proxy_model,
              "tetrahedra": sum(body.tet_count for body in scene.bodies),
              "dt_seconds": scene.dt, "iterations": scene.iterations,
              "physics_steps": len(scene.samples), "physics": physics_summary(scene.samples)}
    if window is not None:
        result["window"] = window
    return result


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda", "both"), default="cpu")
    parser.add_argument("--scene", choices=("single", "three", "both"), default="three")
    parser.add_argument("--faces", type=int, choices=LEVELS, nargs="+", default=list(LEVELS))
    parser.add_argument("--proxy-model", choices=("adaptive", "legacy"), default="adaptive")
    parser.add_argument("--iterations", type=positive, default=2)
    parser.add_argument("--warmup-steps", type=positive, default=3)
    parser.add_argument("--steps", type=positive, default=90, help="physics steps in headless mode")
    parser.add_argument("--window", action="store_true", help="run the regular Polyscope controller")
    parser.add_argument("--frames", type=positive, default=180, help="measured frames in window mode")
    parser.add_argument("--output", type=Path, help="write JSON here instead of standard output")
    args = parser.parse_args()
    backends = ("cpu", "cuda") if args.backend == "both" else (args.backend,)
    scenes = ("single", "three") if args.scene == "both" else (args.scene,)
    report = {"hardware": hardware(), "warmup_steps": args.warmup_steps, "runs": [], "skipped": []}
    if "cuda" in backends and (reason := cuda_unavailable()) is not None:
        report["skipped"].append({"backend": "cuda", "reason": reason})
        backends = tuple(backend for backend in backends if backend != "cuda")
    for backend, scenario, faces in product(backends, scenes, args.faces):
        print(f"Measuring {backend}, {scenario}, {faces} faces per ball", file=sys.stderr)
        report["runs"].append(run_case(args, backend, scenario, faces))
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)
    return 0 if report["runs"] else 1


if __name__ == "__main__":
    sys.exit(main())
