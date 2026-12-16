#!/usr/bin/env python
"""命令行入口：为静态障碍物（碰撞组）生成独立的 3D SDF 场 → *.npz。

与 scripts/preprocess.py 的分工：
- preprocess.py : 四面体化 + 静息量 + 图着色 + 边界 + SDF，产出 mesh_data.npz（**软体**用）。
- build_sdf.py  : 仅 SDF 体素化，产出 *_sdf.npz（**静态碰撞体**用，无需四面体化）。

用法：
    # 从已有表面网格生成 SDF
    python scripts/build_sdf.py --input assets/raw/teapot.obj \
        --output assets/processed/teapot_sdf.npz --resolution 64

    # 无 --input 时程序化生成茶壶并体素化（可复现，不依赖仓库中的外部模型文件）
    python scripts/build_sdf.py --demo teapot \
        --output assets/processed/teapot_sdf.npz --resolution 64

产物可用 SDF.from_npz 读回：
    from src.geometry.sdf import SDF
    sdf = SDF.from_npz("assets/processed/teapot_sdf.npz")
    d, grad = sdf.query_sdf(x)
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.geometry.sdf import build_sdf, SDF  # noqa: E402
from src.geometry.io_mesh import load_surface_mesh, save_obj  # noqa: E402
from src.geometry.test_meshes import make_teapot  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="静态障碍物 SDF 体素化 → *_sdf.npz")
    ap.add_argument("--input", "-i", default=None, help="表面网格路径 (.obj/.ply/.off/.stl)")
    ap.add_argument("--output", "-o", default="assets/processed/teapot_sdf.npz",
                    help="SDF npz 输出路径")
    ap.add_argument("--resolution", type=int, default=64, help="体素分辨率（最长轴）")
    ap.add_argument("--padding", type=float, default=0.15, help="包围盒外扩比例")
    ap.add_argument("--sign-method", default="nearest_normal",
                    choices=["nearest_normal", "raycast"],
                    help="闭合网格符号判定：nearest_normal（共享顶点、法线朝外）/ raycast（面朝向不一致时，较慢）")
    ap.add_argument("--demo", default=None, choices=[None, "teapot"],
                    help="无 --input 时程序化生成演示网格（目前支持 teapot）")
    args = ap.parse_args()

    if args.input is None:
        if args.demo == "teapot":
            os.makedirs("assets/raw", exist_ok=True)
            V, F = make_teapot()
            demo_obj = "assets/raw/teapot.obj"
            save_obj(demo_obj, V, F)
            args.input = demo_obj
            print(f"[build_sdf] 程序化生成茶壶：{V.shape[0]} 顶点, {F.shape[0]} 三角形 → {demo_obj}")
        else:
            ap.error("请提供 --input，或使用 --demo teapot 程序化生成茶壶")

    V, F = load_surface_mesh(args.input)
    sdf = build_sdf(V, F, resolution=args.resolution, padding=args.padding,
                    sign_method=args.sign_method)

    out = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sdf.to_npz(out)
    print(f"[build_sdf] 已写出 {out}（SDF 分辨率 {sdf.shape}，cell={sdf.cell:.4g}）")

    # 自检：产物能被 SDF.from_npz 直接读回
    s2 = SDF.from_npz(out)
    assert s2.shape == sdf.shape and abs(s2.cell - sdf.cell) < 1e-12
    print(f"[build_sdf] 自检通过：SDF.from_npz 读回 shape={s2.shape}，cell={s2.cell:.4g}")


if __name__ == "__main__":
    main()
