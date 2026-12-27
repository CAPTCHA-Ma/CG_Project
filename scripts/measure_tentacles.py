"""Measure physical bending on a baked integrated ball, using the four material rings."""

import argparse
import csv
import json
from pathlib import Path
import struct

import numpy as np


def root_count(n):
    # Icosphere V=F/2+2, plus four sets of three vertices for each of F roots.
    faces = (n-2)*2//25
    if faces not in (80,320) or n != (faces//2+2) + 12*faces:
        raise ValueError("Expected an integrated ball surface")
    return faces


def bends(surface):
    """Angle between first and last ring segments, invariant to rigid rotation."""
    faces = root_count(surface.shape[-2])
    centers = surface[..., -12*faces:, :].reshape(*surface.shape[:-2], 4, faces, 3, 3).mean(axis=-2)
    u = centers[...,1,:,:]-centers[...,0,:,:]
    v = centers[...,3,:,:]-centers[...,2,:,:]
    angle = np.arctan2(np.linalg.norm(np.cross(u,v), axis=-1), np.sum(u*v, axis=-1))
    return np.degrees(angle)


def measure(path):
    with path.open("rb") as stream:
        frames, count = struct.unpack(">ii", stream.read(8))
    data = np.memmap(path, mode="r", dtype=">f4", offset=8+4*frames, shape=(frames,count,3))
    angles = bends(data.astype(float))
    out = path.parent.parent/(path.stem+"_bending.csv")
    with out.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame","p50_deg","p95_deg","max_deg","over_30_deg","height_m"])
        for i, values in enumerate(angles):
            writer.writerow([i+1, *np.percentile(values,[50,95,100]), int((values>30).sum()),
                             np.ptp(data[i,:,2])])
    print(out)


def measure_stack(root):
    """Read one ball at a time and track the first batch separately from the pile."""
    shot = json.loads((root/"scene.json").read_text(encoding="utf8"))
    frames = shot["frames"]
    if not shot["config"].get("tentacles") or not shot["static"]:
        raise ValueError("Expected an integrated teapot scene")
    with (root/shot["static"][0]["mesh"]).open(encoding="utf8") as mesh:
        rim = max(float(line.split()[3]) for line in mesh if line.startswith("v "))
    centers, heights, tips = [], [], []
    for item in shot["objects"]:
        count = item["vertices"]
        data = np.memmap(root/item["cache"], mode="r", dtype=">f4", offset=8+4*frames,
                         shape=(frames, count, 3))
        core = data[:, :root_count(count)//2+2, :].astype(float)
        center = core.mean(axis=1)
        center[:item["start_frame"]-1] = np.nan
        centers.append(center)
        if item["start_frame"] == 1:
            h = np.ptp(core[:,:,2], axis=1)
            heights.append(h/h[0])
            tips.append(bends(data.astype(float)))
    out = root/"stack.csv"
    angles = np.concatenate(tips, axis=1)
    with out.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "active", "centers_below_rim", "highest_center_m",
                         "min_center_distance_m", "first_batch_core_height_ratio",
                         "first_batch_bend_p95_deg", "first_batch_over_30_deg"])
        for i, state in enumerate(np.stack(centers, axis=1)):
            active = state[np.isfinite(state[:,2])]
            a, b = np.triu_indices(len(active), 1)
            distance = np.linalg.norm(active[a]-active[b], axis=1)
            writer.writerow([i+1, len(active), int((active[:,2] < rim).sum()), active[:,2].max(),
                             distance.min() if len(distance) else "", np.mean(np.asarray(heights)[:,i]),
                             np.percentile(angles[i], 95), int((angles[i] > 30).sum())])
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="one ball MDD or a completed teapot directory")
    path = parser.parse_args().path
    if path.is_dir():
        measure_stack(path)
    else:
        measure(path)
