#!/usr/bin/env python
"""命令行入口：预处理一个表面网格 → mesh_data.npz。

用法：
    python scripts/preprocess.py --input assets/raw/sphere.obj \\
        --output assets/processed/sphere_mesh_data.npz --backend auto --sdf-resolution 64

无 --input 时，会在内存中生成一个球并直接演示全流程（无需外部模型）。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.geometry import preprocess  # noqa: E402
from src.geometry.test_meshes import make_icosphere  # noqa: E402
from src.geometry.io_mesh import save_obj  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="几何预处理 → mesh_data.npz")
    ap.add_argument("--input", "-i", default=None, help="表面网格路径 (.obj/.ply/.off/.stl)")
    ap.add_argument("--output", "-o", default="assets/processed/mesh_data.npz")
    ap.add_argument("--backend", "-b", default="auto",
                    help="auto / fTetWild / tetgen / pygalmesh / delaunay")
    ap.add_argument("--sdf-resolution", type=int, default=64, help="SDF 体素分辨率（0 关闭）")
    args = ap.parse_args()

    if args.input is None:
        print("[demo] 未提供 --input，生成演示用 icosphere 网格")
        os.makedirs("assets/raw", exist_ok=True)
        V, F = make_icosphere(1.0, 3)
        demo = "assets/raw/_demo_icosphere.obj"
        save_obj(demo, V, F)
        args.input = demo

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    preprocess(args.input, args.output, backend=args.backend,
               sdf_resolution=args.sdf_resolution)


if __name__ == "__main__":
    main()
