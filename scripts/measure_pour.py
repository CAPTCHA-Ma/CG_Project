"""Summarize shape changes from a fixed, closed triangle surface and its MDD."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.geometry.io_mesh import load_surface_mesh


def shape_metrics(samples, faces):
    """Height, horizontal width and enclosed volume, normalized by initial pose."""
    x = samples.astype(np.float64)
    spans = np.ptp(x, axis=1)
    a, b, c = (x[:, indices] for indices in faces.T)
    volume = np.einsum("ijk,ijk->i", a, np.cross(b, c)) / 6
    if abs(volume[0]) < 1e-10 or np.any(spans[0] == 0):
        raise ValueError("Degenerate reference surface")
    return np.column_stack((x[:, :, 2].mean(axis=1), spans[:, 2]/spans[0, 2],
                            (spans[:, :2]/spans[0, :2]).mean(axis=1), volume/volume[0]))


def measure(root, cutoff=2.):
    shot = json.loads((root/"scene.json").read_text(encoding="utf8"))
    frames = shot["frames"]
    stats = []
    for item in shot["objects"]:
        _, faces = load_surface_mesh(root/item["mesh"])
        data = np.memmap(root/item["cache"], mode="r", dtype=">f4", offset=8+4*frames,
                         shape=(frames, item["vertices"], 3))
        values = shape_metrics(data, faces)
        values[:item["start_frame"]-1] = np.nan
        stats.append(values)
    with (root/"deformation.csv").open("w", newline="", encoding="utf8") as output:
        writer = csv.writer(output)
        writer.writerow(["frame", "active", "bottom_count", "mean_height_ratio",
                         "mean_horizontal_span_ratio", "median_volume_ratio"])
        for i, state in enumerate(np.stack(stats, axis=1)):
            bottom = state[state[:, 0] < cutoff]
            row = [i+1, np.isfinite(state[:, 0]).sum(), len(bottom)]
            if len(bottom):
                row.extend([bottom[:, 1].mean(), bottom[:, 2].mean(), np.median(bottom[:, 3])])
            else:
                row.extend(["", "", ""])
            writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=Path)
    parser.add_argument("--cutoff", type=float, default=2., help="maximum bottom-layer center Z")
    args = parser.parse_args()
    measure(args.shot, args.cutoff)
