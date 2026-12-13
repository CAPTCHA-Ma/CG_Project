"""角色一（几何预处理与并行拓扑组）单元测试。

覆盖：
- 静息形状矩阵逆 / 静息体积（解析校验）
- 贪心图着色正确性（同组顶点不共四面体）
- SDF query_sdf 距离符号与梯度（有限差分校验）
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.geometry.rest_state import compute_rest_state  # noqa: E402
from src.geometry.graph_coloring import greedy_coloring, verify_coloring  # noqa: E402
from src.geometry.sdf import build_sdf, SDF  # noqa: E402
from src.geometry.test_meshes import make_sphere, make_box  # noqa: E402


# --------------------------------------------------------------------------- #
# 静息量
# --------------------------------------------------------------------------- #
def test_rest_state_reference_tet():
    # 正四面体：体积 = sqrt(2)/12 ≈ 0.11785
    V = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    T = np.array([[0, 1, 2, 3]])
    Dm_inv, W, T_out = compute_rest_state(V, T)
    # 该四面体体积 = 1/6
    assert np.isclose(W[0], 1.0 / 6.0)
    # 静息矩阵 = 单位阵 → 逆也是单位阵
    assert np.allclose(Dm_inv[0], np.eye(3))
    # 定向未变（det > 0）
    assert np.linalg.det(Dm_inv[0]) > 0


def test_rest_state_orientation_flip():
    # 交换后两点 → det 为负 → 应被自动翻转
    V = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    T = np.array([[0, 1, 3, 2]])  # 奇数交换 → 负定向
    _, W, T_out = compute_rest_state(V, T)
    assert W[0] > 0


# --------------------------------------------------------------------------- #
# 图着色
# --------------------------------------------------------------------------- #
def test_coloring_no_shared_tet():
    rng = np.random.default_rng(0)
    # 随机顶点 + Delaunay 四面体
    from scipy.spatial import Delaunay
    pts = rng.normal(size=(200, 3))
    T = Delaunay(pts).simplices
    colors, batches = greedy_coloring(T, pts.shape[0])
    ok, n_color = verify_coloring(T, colors)
    assert ok, "同一四面体内出现了相同颜色顶点"
    # 每个顶点恰好属于一个批次
    assert sum(len(b) for b in batches) == pts.shape[0]


def test_coloring_known_graph():
    # 两个共享一条边的四面体 → 该边两端点必须不同色
    T = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    colors, batches = greedy_coloring(T, 5)
    assert colors[0] != colors[1]
    assert colors[0] != colors[2]
    assert colors[1] != colors[2]
    assert verify_coloring(T, colors)[0]


# --------------------------------------------------------------------------- #
# SDF
# --------------------------------------------------------------------------- #
def test_sdf_sphere_sign_and_distance():
    V, F = make_sphere(1.0, 24, 48)
    sdf = build_sdf(V, F, resolution=32, padding=0.3)
    # 球心：内部 → d < 0，约 -1
    d, g = sdf.query_sdf(np.array([0.0, 0.0, 0.0]))
    assert d < 0
    assert np.isclose(d, -1.0, atol=0.08)
    # 远处：外部 → d > 0
    d2, _ = sdf.query_sdf(np.array([3.0, 0.0, 0.0]))
    assert d2 > 0


def test_sdf_gradient_finite_difference():
    V, F = make_sphere(1.0, 24, 48)
    sdf = build_sdf(V, F, resolution=32, padding=0.3)
    rng = np.random.default_rng(1)
    for p in rng.uniform(-1.4, 1.4, size=(20, 3)):
        d, g = sdf.query_sdf(p)
        eps = 1e-3
        gnum = np.array([
            sdf.query_sdf(p + np.array([eps, 0, 0]))[0] - sdf.query_sdf(p - np.array([eps, 0, 0]))[0],
            sdf.query_sdf(p + np.array([0, eps, 0]))[0] - sdf.query_sdf(p - np.array([0, eps, 0]))[0],
            sdf.query_sdf(p + np.array([0, 0, eps]))[0] - sdf.query_sdf(p - np.array([0, 0, eps]))[0],
        ]) / (2 * eps)
        assert np.allclose(g, gnum, atol=0.05), f"梯度不符 @ {p}: {g} vs {gnum}"


def test_sdf_batch_and_single():
    V, F = make_box(2.0)
    sdf = build_sdf(V, F, resolution=24, padding=0.3)
    pts = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    d, g = sdf.query_sdf(pts)
    assert d.shape == (2,)
    assert g.shape == (2, 3)
    d1, g1 = sdf.query_sdf(pts[0])
    assert np.isclose(d1, d[0])
    assert np.allclose(g1, g[0])


def test_sdf_save_load():
    V, F = make_sphere(1.0, 16, 32)
    sdf = build_sdf(V, F, resolution=16, padding=0.3)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.npz")
        sdf.to_npz(p)
        s2 = SDF.from_npz(p)
        assert np.allclose(sdf.data, s2.data)
        assert np.isclose(sdf.cell, s2.cell)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
