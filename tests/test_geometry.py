"""角色一（几何预处理与并行拓扑组）单元测试。

覆盖：
- 静息形状矩阵逆 / 静息体积（解析校验）
- 贪心图着色正确性（同组顶点不共四面体）
- SDF query_sdf 距离符号与梯度（有限差分校验）
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.geometry.rest_state import compute_rest_state  # noqa: E402
from src.geometry.graph_coloring import greedy_coloring, verify_coloring  # noqa: E402
from src.geometry.sdf import build_sdf, SDF, _raycast_sign, _point_triangle_distance  # noqa: E402
from src.geometry.io_mesh import load_surface_mesh  # noqa: E402
from src.geometry.tetrahedralize import _load_gmsh_msh, tetrahedralize, extract_boundary_surface  # noqa: E402
from src.geometry.pipeline import preprocess  # noqa: E402
from src.geometry.test_meshes import make_sphere, make_box, make_urchin, make_teapot  # noqa: E402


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


def test_rest_state_degenerate_tet():
    # 4 点共面（det=0）：应返回有限量，而不是 np.linalg.inv 抛 LinAlgError
    V = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])
    T = np.array([[0, 1, 2, 3]])
    Dm_inv, W, _ = compute_rest_state(V, T)
    assert W[0] > 0
    assert np.all(np.isfinite(Dm_inv))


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


# --------------------------------------------------------------------------- #
# 网格读写（回归：OFF 首行头 / Gmsh 4.1 / make_urchin 索引）
# --------------------------------------------------------------------------- #
def test_off_loading():
    V, F = make_box(1.0)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "box.off")
        with open(p, "w") as f:
            f.write("OFF\n")
            f.write(f"{len(V)} {len(F)} 0\n")
            for v in V:
                f.write(f"{v[0]} {v[1]} {v[2]}\n")
            for t in F:
                f.write(f"3 {t[0]} {t[1]} {t[2]}\n")
        Vo, Fo = load_surface_mesh(p)
        assert np.allclose(Vo, V)
        assert np.array_equal(Fo, F)


def test_gmsh_msh41():
    # fTetWild 默认输出的 Gmsh 4.1 格式：头行 4 个整数挤在同一行
    msh = (
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
        "$Nodes\n1 4 1 4\n1 1 0 4\n"
        "1\n0 0 0\n2\n1 0 0\n3\n0 1 0\n4\n0 0 1\n$EndNodes\n"
        "$Elements\n1 1 1 4\n1 1 4 1\n1 1 2 3 4\n$EndElements\n"
    )
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.msh")
        with open(p, "w") as f:
            f.write(msh)
        V, T = _load_gmsh_msh(p)
        assert V.shape == (4, 3)
        assert T.shape == (1, 4)
        assert T.tolist() == [[0, 1, 2, 3]]


def test_make_urchin_indices():
    V, F = make_urchin(1.0, n_spikes=10)
    assert F.min() >= 0
    assert F.max() < len(V)


# --------------------------------------------------------------------------- #
# 修复项回归测试
# --------------------------------------------------------------------------- #
def test_point_triangle_distance_exact():
    # 单个三角形位于 z=0 平面：验证真实点到三角形距离（非顶点/面心近似）
    V = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    F = np.array([[0, 1, 2]])
    pts = np.array([
        [0.5, 0.5, 0.0],    # 面内 → 0
        [0.5, 0.5, 1.0],    # 正上方 → 1
        [-1.0, -1.0, 0.0],  # 顶点外 → sqrt(2)
    ])
    dist, _, _ = _point_triangle_distance(V, F, pts)
    assert np.isclose(dist[0], 0.0, atol=1e-8)
    assert np.isclose(dist[1], 1.0, atol=1e-8)
    assert np.isclose(dist[2], np.sqrt(2.0), atol=1e-8)


def test_sdf_cube_distance_precision():
    # 边长 2 的立方体：点 (0.99,0,0) 理论距离 -0.01，旧实现曾返回 +0.376
    V, F = make_box(2.0)
    sdf = build_sdf(V, F, resolution=96, padding=0.15)
    d, _ = sdf.query_sdf(np.array([0.99, 0.0, 0.0]))
    assert np.isclose(d, -0.01, atol=0.02), f"立方体近距离误差过大：{d}"
    dc, _ = sdf.query_sdf(np.array([0.0, 0.0, 0.0]))
    assert dc < 0
    do, _ = sdf.query_sdf(np.array([1.5, 0.0, 0.0]))
    assert do > 0


def test_sdf_raycast_sign_box():
    # 旧实现 sign_method="raycast" 在 einsum 维度不匹配处报错；现应正确判定内外
    V, F = make_box(2.0)
    sdf = build_sdf(V, F, resolution=16, padding=0.15, sign_method="raycast")
    d_in, _ = sdf.query_sdf(np.array([0.0, 0.0, 0.0]))
    d_out, _ = sdf.query_sdf(np.array([1.5, 0.0, 0.0]))
    assert d_in < 0
    assert d_out > 0
    sign = _raycast_sign(V, F, np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]))
    assert np.array_equal(sign, [-1.0, 1.0])


def test_sdf_from_npz_pipeline_fields():
    # pipeline 保存 sdf_origin/sdf_cell/sdf_data，SDF.from_npz 应能直接读取
    V, F = make_sphere(1.0, 16, 32)
    sdf = build_sdf(V, F, resolution=16, padding=0.3)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "mesh_data.npz")
        np.savez_compressed(p, sdf_origin=sdf.origin, sdf_cell=np.array(sdf.cell),
                            sdf_data=sdf.data, vertices=V, tets=np.zeros((0, 4), dtype=np.int64))
        s2 = SDF.from_npz(p)
        assert np.allclose(sdf.data, s2.data)
        assert np.isclose(sdf.cell, s2.cell)
        assert np.allclose(sdf.origin, s2.origin)


def test_preprocess_sdf_and_boundary_roundtrip():
    # 端到端：preprocess 产出的 mesh_data.npz 可直接被 SDF.from_npz 读取，且含边界字段
    from src.geometry.io_mesh import save_obj
    V, F = make_sphere(1.0, 12, 24)
    with tempfile.TemporaryDirectory() as d:
        obj = os.path.join(d, "s.obj")
        out = os.path.join(d, "mesh_data.npz")
        save_obj(obj, V, F)
        preprocess(obj, out, backend="delaunay", sdf_resolution=16, sdf_padding=0.3)
        with np.load(out) as z:
            for k in ("surface_indices", "surface_faces", "boundary_mask",
                      "sdf_origin", "sdf_cell", "sdf_data"):
                assert k in z.files, f"mesh_data.npz 缺少字段 {k}"
        sdf = SDF.from_npz(out)
        d, _ = sdf.query_sdf(np.array([0.0, 0.0, 0.0]))
        assert d < 0


def test_boundary_surface_extraction():
    # Delaunay 四面体化立方体后提取边界：应还原 8 顶点 / 12 三角面
    V, F = make_box(1.0)
    Vt, T = tetrahedralize(V, F, backend="delaunay")
    _, _, T = compute_rest_state(Vt, T)
    b = extract_boundary_surface(Vt, T)
    assert b["surface_V"].shape[0] == 8
    assert b["surface_F"].shape[0] == 12
    assert int(b["boundary_mask"].sum()) == 8
    # 局部/全局索引一致性：surface_faces = surface_indices[surface_F]
    assert np.array_equal(b["surface_faces"], b["surface_indices"][b["surface_F"]])
    # 边界面法线朝外（有符号体积 > 0）
    Vf, Ff = b["surface_V"], b["surface_F"]
    vol = (Vf[Ff[:, 0]] * np.cross(Vf[Ff[:, 1]], Vf[Ff[:, 2]])).sum(1).sum() / 6.0
    assert vol > 0


def test_teapot_sdf_sign_convention():
    # 茶壶 SDF 符号约定：外部空气 d>0、内腔 d>0、实体壁 d<0、表面 d≈0
    V, F = make_teapot()
    sdf = build_sdf(V, F, resolution=40, padding=0.15, sign_method="nearest_normal")
    probes = {
        "exterior_air": ([1.5, 0.0, 1.6], 1.0),
        "cavity":       ([0.0, 0.0, 0.7], 1.0),
        "wall":         ([0.87, 0.0, 0.7], -1.0),
        "bottom_slab":  ([0.0, 0.0, 0.1], -1.0),
        "below_bottom": ([0.0, 0.0, -0.5], 1.0),
    }
    for name, (p, want) in probes.items():
        d, _ = sdf.query_sdf(np.asarray(p, dtype=np.float64))
        assert np.sign(d) == want, f"{name}: d={d}, 期望符号 {want}"
    d_s, _ = sdf.query_sdf(np.array([1.0, 0.0, 0.7]))
    assert abs(d_s) < 0.05


def test_teapot_raycast_sign():
    # raycast 奇偶法同样应给出正确的空腔/壁符号
    V, F = make_teapot()
    pts = np.array([[1.5, 0.0, 1.6], [0.0, 0.0, 0.7], [0.87, 0.0, 0.7], [0.0, 0.0, -0.5]])
    sign = _raycast_sign(V, F, pts)
    assert np.array_equal(sign, [1.0, 1.0, -1.0, 1.0])


def test_teapot_ball_drops_in():
    # 软球沿开口中心轴下落：路径上（除底部实体外）SDF 应为正（可通行）
    V, F = make_teapot()
    sdf = build_sdf(V, F, resolution=40, padding=0.15, sign_method="nearest_normal")
    for z in np.linspace(1.3, 0.35, 8):
        d, _ = sdf.query_sdf(np.array([0.0, 0.0, z]))
        assert d > 0.0, f"下落路径 z={z:.2f} 处应可通行，但 d={d}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
