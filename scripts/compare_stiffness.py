"""Bake matched short tests and compare a common subset of the integrated pour."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.measure_tentacles import bends, root_count

PRESETS = {
    "reference": ([120, 480], [120, 480]),
    "uniform": ([40, 600], [40, 600]),
    "flex": ([40, 600], [12, 180]),
    "pliable": ([28, 440], [7, 105]),
}


def run_shots(root, config):
    from scripts.simulate_scene import bake
    cfg = json.loads(config.read_text(encoding="utf8"))
    cfg["pour"]["layers"] = 4
    cfg["frames"] = 200
    for name, (core, tips) in PRESETS.items():
        region = dict(core=core, tentacles=tips)
        bake(dict(cfg, regional_material=region), root/name)


def metrics(root, frame, count, sdf=None):
    shot = json.loads((root/"scene.json").read_text(encoding="utf8"))
    objects = shot["objects"][:count]
    if (not shot["config"].get("tentacles") or not 1 <= frame <= shot["frames"]
            or count < 2 or len(objects) != count or any(o["start_frame"] > frame for o in objects)):
        raise ValueError("Select at least two released integrated balls at a valid frame")
    size = objects[0]["vertices"]
    base = root_count(size)//2 + 2
    first = [i for i, o in enumerate(objects) if o["start_frame"] == 1]
    def read(index):
        offset = 8 + 4*shot["frames"] + 12*size*(index-1)
        return np.stack([np.fromfile(root/o["cache"], dtype=">f4", offset=offset,
                                     count=size*3).reshape(size, 3) for o in objects]).astype(float)
    current = read(frame)
    rest = read(1)
    center = current[:, :base].mean(axis=1)
    d = np.linalg.norm(center[:, None]-center[None, :], axis=2)
    np.fill_diagonal(d, np.inf)
    height = np.ptp(current[first, :base, 2], axis=1)/np.ptp(rest[first, :base, 2], axis=1)
    angles = bends(current[first])
    result = dict(shot=root.name, frame=frame, count=count, max_center_z=center[:, 2].max(),
                mean_center_z=center[:, 2].mean(), median_nearest_m=np.median(d.min(axis=1)),
                mean_neighbors_1_03_diameters=(d < 1.03*2*shot["config"]["spheres"][0]["radius"]).sum(axis=1).mean(),
                first_core_compression_pct=100*(1-height.mean()),
                first_bend_p95_deg=np.percentile(angles, 95), first_over_30=int((angles > 30).sum()))
    if sdf is not None:
        from src.collision.sdf_gpu import trilinear_sdf_batch
        # Undo the Y-up to Z-up cache rotation before querying the collision grid.
        world = current.reshape(-1, 3)[:, [0, 2, 1]] * [1., 1., -1.]
        distance, _ = trilinear_sdf_batch(np, world, *sdf)
        result.update(negative_sdf_pct=100*(distance < 0).mean(),
                      deepest_wall_penetration_m=max(0., -distance.min()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--bake", type=Path, help="base teapot spread config for a new sweep")
    parser.add_argument("--shots", nargs="+", type=Path, help="existing shot directories instead")
    parser.add_argument("--frame", type=int, default=200)
    parser.add_argument("--count", type=int, default=36)
    parser.add_argument("--sdf", type=Path, help="also check penetration against this teapot NPZ")
    args = parser.parse_args()
    if args.bake:
        run_shots(args.root, args.bake)
    shots = args.shots or [args.root/name for name in PRESETS]
    sdf = None
    if args.sdf:
        from src.collision.sdf_gpu import extract_sdf_arrays
        with np.load(args.sdf) as asset:
            sdf = extract_sdf_arrays(asset)
    rows = [metrics(path, args.frame, args.count, sdf) for path in shots]
    args.root.mkdir(exist_ok=True, parents=True)
    with (args.root/f"comparison_{args.frame}.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
