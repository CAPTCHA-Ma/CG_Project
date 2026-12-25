"""Benchmark CUDA guides on a baked teapot pour. Run from the repository root."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

from src.geometry.io_mesh import load_surface_mesh
from src.collision.sdf_gpu import trilinear_sdf_batch
from src.io.mdd import mdd_writer
from src.solver.guide_dynamics import Guides


def read_shot(root):
    shot = json.loads((root/"scene.json").read_text())
    frames = shot["frames"]
    starts = np.array([o["start_frame"] for o in shot["objects"]])
    if starts[0] != 1 or np.any(np.diff(starts) < 0):
        raise ValueError("Expected sequentially released objects")
    v, f = load_surface_mesh(root/shot["objects"][0]["mesh"])
    def read(o):
        if not np.array_equal(load_surface_mesh(root/o["mesh"])[1], f):
            raise ValueError("Expected uniform topology")
        return np.memmap(root/o["cache"], ">f4", "r", offset=8+4*frames,
                         shape=(frames, len(v), 3))
    return shot, starts, v, f, np.stack([read(o) for o in shot["objects"]], axis=1).astype("f")


def sync():
    cp.cuda.get_current_stream().synchronize()
    return perf_counter()


def bodies(root, faces, steps):
    """Controlled dense-start stress test, not a replay of the full drop."""
    from scripts.simulate_scene import make_scene
    shot, _, _, _, samples = read_shot(root)
    cfg = shot["config"]
    cfg["sphere_faces"] = faces
    for item, center in zip(cfg["spheres"], samples[-1].mean(axis=1)):
        item.update(position=[center[0], center[2], -center[1]], velocity=[0, 0, 0])
    sim = make_scene(cfg, "cuda")
    timings = []
    for i in range(steps+3):
        t = sync()
        sim.step(np.array(cfg["gravity"]), None)
        elapsed = sync()-t
        if i >= 3:
            timings.append(elapsed*1000)
    if not cp.isfinite(cp.vstack([s.x for s in sim.solids])).all():
        raise ValueError("Nonfinite VBD result")
    print(json.dumps(dict(faces=faces, bodies=len(sim.solids), steps=steps,
                          median_ms=float(np.median(timings)), p95_ms=float(np.percentile(timings,95)),
                          pool_MiB=cp.get_default_memory_pool().total_bytes()/2**20)))


def bench(root, guides, nodes, window, export, collide):
    shot, starts, v, f, samples = read_shot(root)
    first = max(0, len(samples)-window)
    with np.load(shot["config"]["teapot"]) as archive:
        if str(archive["source_sha256"]) != shot["static"][0]["source_sha256"] or float(archive["scale"]) != shot["static"][0]["scale"]:
            raise ValueError("SDF and shot differ")
        solver = Guides(v, f, guides, nodes, archive)
    if export:
        export.mkdir(parents=True, exist_ok=False)
    times, writes, counts = [], [], []
    active = np.searchsorted(starts, np.arange(1, len(samples)+1), side="right")
    # Warm up kernels and allocations. Full exports still start in the rest pose.
    warm = samples[first, :active[first]]
    for _ in range(6):
        solver.step(cp.asarray(warm), collide)
    sync()
    if first == 0:
        solver.x = solver.previous = None
    with ExitStack() as stack:
        if export:
            writers = [stack.enter_context(mdd_writer(export/(o["id"]+".mdd"),
                         len(samples)-s+1, guides*nodes, shot["fps"]))
                       for s, o in zip(starts, shot["objects"])]
        for i in range(first, len(samples)):
            t = sync()
            x, rest, hits = solver.step(cp.asarray(samples[i, :active[i]]), collide)
            t1 = sync()
            times.append(1000*(t1-t))
            counts.append(hits)
            if export:
                data = x.get().reshape(-1, guides*nodes, 3)
                for write, positions in zip(writers, data):
                    write(positions)
                writes.append(1000*(perf_counter()-t1))
            if not (i+1) % 150:
                print(f"{i+1}/{len(samples)} guides: {times[-1]:.2f} ms", flush=True)
    offset = cp.linalg.norm(x[:, -1]-rest[:, -1], axis=-1).get()
    ratio = (cp.linalg.norm(cp.diff(x, axis=1), axis=2) /
             cp.linalg.norm(cp.diff(rest, axis=1), axis=2)).get()
    if not np.isfinite(ratio).all():
        raise ValueError("Nonfinite chain")
    free = cp.ascontiguousarray(x[:, 1:]).reshape(-1, 3)
    distances, _ = trilinear_sdf_batch(cp, free, *solver.sdf)
    pairs = solver.grid.pairs(free)
    gaps = cp.linalg.norm(free[pairs[:, 0]]-free[pairs[:, 1]], axis=1)
    # Freeze all roots and remove obstacles to measure recovery without new impacts.
    for _ in range(30):
        relaxed, _, _ = solver.step(cp.asarray(samples[-1]), False)
    residual = cp.linalg.norm(relaxed[:, -1]-rest[:, -1], axis=-1).get()
    report = dict(guides=guides, nodes=nodes, frames=len(times), contacts=collide,
                  median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                  mean_ms=float(np.mean(times)), total_s=sum(times)/1000,
                  write_s=sum(writes)/1000, mean_node_pairs=float(np.mean(counts)),
                  pool_MiB=cp.get_default_memory_pool().total_bytes()/2**20,
                  tip_mm_p95=float(np.percentile(offset, 95)*1000),
                  tip_mm_max=float(offset.max()*1000),
                  relaxed_mm_p95=float(np.percentile(residual, 95)*1000),
                  nodes_inside_glass=int((distances < 0).sum()), free_nodes=len(free),
                  remaining_pairs=int((gaps < .0459).sum()),
                  deep_pairs=int((gaps < .023).sum()),
                  length_error_p95=float(np.percentile(abs(ratio-1), 95)),
                  length_error_max=float(abs(ratio-1).max()))
    if export:
        report["bytes"] = sum(p.stat().st_size for p in export.glob("*.mdd"))
        (export/"guides.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=Path)
    parser.add_argument("--guides", type=int, default=162)
    parser.add_argument("--nodes", type=int, default=6)
    parser.add_argument("--window", type=int, default=60, help="trailing samples to time")
    parser.add_argument("--export", type=Path, help="new directory, export the complete shot")
    parser.add_argument("--no-contact", action="store_true")
    parser.add_argument("--body-faces", type=int, choices=[80,320,1280], help="time VBD only")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("window must be positive")
    if args.body_faces:
        bodies(args.shot, args.body_faces, args.window)
    else:
        bench(args.shot, args.guides, args.nodes, 10**9 if args.export else args.window,
              args.export, not args.no_contact)
