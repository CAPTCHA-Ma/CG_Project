"""Build one Y-up static surface and SDF from the role 1 Z-up teapot."""

import argparse
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from src.geometry.io_mesh import load_surface_mesh
from src.geometry.sdf import build_sdf


ASSET = "assets/raw/teapot.obj"


def prepare(source, output, scale=3., resolution=96):
    if not np.isfinite(scale) or scale <= 0 or resolution < 8:
        raise ValueError("Expected positive scale and resolution >= 8")
    vertices, faces = load_surface_mesh(source)
    if not len(faces) or faces.min() < 0 or faces.max() >= len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Invalid teapot surface")
    # Inverse of blender_positions. Keep the mouth centred on the vertical axis.
    points = vertices[:, [0, 2, 1]] * scale
    points[:, 2] *= -1
    points[:, 1] -= points[:, 1].min()
    sdf = build_sdf(points, faces, resolution=resolution, padding=.05)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez(stream, vertices=points, surface_indices=np.arange(len(points)), surface_F=faces,
                 sdf_origin=sdf.origin, sdf_cell=sdf.cell, sdf_data=sdf.data,
                 source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(), scale=scale)
    print(f"{output}: {len(points)} vertices, grid {sdf.shape}, cell {sdf.cell:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, default=Path(ASSET))
    source.add_argument("--ref", help="Read assets/raw/teapot.obj from this local Git ref")
    parser.add_argument("--output", type=Path, default=Path("assets/processed/teapot_render.npz"))
    parser.add_argument("--scale", type=float, default=3.)
    parser.add_argument("--resolution", type=int, default=96)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output path: {args.output}")
    if args.ref:
        with TemporaryDirectory() as tmp:
            obj = Path(tmp) / "teapot.obj"
            obj.write_bytes(subprocess.check_output(["git", "show", "--end-of-options", f"{args.ref}:{ASSET}"]))
            prepare(obj, args.output, args.scale, args.resolution)
    else:
        prepare(args.input, args.output, args.scale, args.resolution)
