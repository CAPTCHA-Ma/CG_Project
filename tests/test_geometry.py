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
    # 4 点共面（det=0）：必须按网格尺度识别为退化并报出单元索引，而不是返回伪有限值
    from src.geometry.rest_state import DegenerateTetrahedraError
    V = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])
    # 前两个有效（第二个体积很小但仍高于阈值），最后一个为共面退化 → 报索引 2
    V = np.vstack([V, [[0.0, 0.0, 1.0]]])
    T = np.array([
        [0, 1, 2, 4],
        [0, 1, 2, 3],  # 退化共面
    ])
    with pytest.raises(DegenerateTetrahedraError) as exc:
        compute_rest_state(V, T)
    assert np.array_equal(exc.value.indices, [1])
    assert "1" in str(exc.value)
    assert isinstance(exc.value, ValueError)


def test_rest_state_degenerate_scale_invariant():
    # 退化判定按网格尺度归一化：同一共面单元整体缩放到 1e-4 仍应被检出
    from src.geometry.rest_state import DegenerateTetrahedraError
    V = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ]) * 1e-4
    with pytest.raises(DegenerateTetrahedraError) as exc:
        compute_rest_state(V, np.array([[0, 1, 2, 3]]))
    assert np.array_equal(exc.value.indices, [0])


def test_rest_state_valid_dm_dm_inv_identity():
    # 所有有效单元必须满足 Dm @ Dm_inv ≈ I（含非对角、各向异性与定向翻转）
    V = np.array([
        [0.0, 0.0, 0.0],
        [2.0, 0.2, 0.1],
        [0.3, 1.5, -0.2],
        [-0.1, 0.4, 1.2],
        [1.0, 1.0, 1.0],
    ])
    T = np.array([
        [0, 1, 2, 3],
        [0, 2, 1, 4],  # 负定向，应被自动翻转为正
    ])
    Dm_inv, W, T_out = compute_rest_state(V, T)
    assert np.all(W > 0)
    X = V[T_out]                                    # (M, 4, 3)
    Dm = np.transpose(X[:, 1:4, :] - X[:, 0:1, :], (0, 2, 1))
    prod = np.matmul(Dm, Dm_inv)
    assert np.allclose(prod, np.tile(np.eye(3), (len(T), 1, 1)), atol=1e-12)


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
def test_sdf_sharp_edge_and_vertex_independent_of_face_order():
    # 外部点分别投影到棱 0-3 和顶点 0；单取面 0 的法线会把两点都判为内部。
    V = np.array([[0., 0., 0.], [1., 0., 0.], [.9, .2, 0.], [0., 0., 1.]])
    F = np.array([[0, 1, 3], [0, 3, 2], [0, 2, 1], [1, 2, 3]])
    points = np.array([[-.1, .1, .4], [-.1, .1, -.1]])
    sdf = build_sdf(V, F, resolution=64)
    reordered = build_sdf(V, F[[1, 0, 2, 3]], resolution=64)
    d, grad = sdf.query_sdf(points)
    np.testing.assert_allclose(d, np.sqrt([.02, .03]), atol=1e-3)
    assert np.all(grad[:, 0] < 0) and np.all(grad[:, 1] > 0)
    assert sdf.query_sdf(V.mean(axis=0))[0] < 0
    np.testing.assert_allclose(sdf.data, reordered.data, atol=1e-12)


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


@pytest.mark.parametrize("name", ["fTetWild", "FloatTetwild_bin", "FloatTetWild", "tetwild"])
def test_ftetwild_auto_runs_detected_executable(name, monkeypatch, tmp_path):
    from importlib import import_module

    backend = import_module("src.geometry.tetrahedralize")
    exe = str(tmp_path / name)
    monkeypatch.setattr(backend.shutil, "which", lambda candidate: exe if candidate == name else None)
    monkeypatch.setattr(backend.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    commands = []
    monkeypatch.setattr(backend.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    V, F = make_box()
    monkeypatch.setattr(backend, "_load_gmsh_msh", lambda path: (V, np.array([[0, 1, 2, 3]])))
    tetrahedralize(V, F, backend="auto")
    assert commands[0][0] == exe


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


def test_teapot_watertight_parts():
    # make_teapot 各部分应为水密曲面：每条边恰好被 2 个三角形共享（无开裂/非流形边），
    # 且壶嘴/壶把不再与壶身自相交（因此可用作正确的 SDF 碰撞体）。
    V, F = make_teapot()
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0), axis=1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    bad = int((cnt != 2).sum())
    assert bad == 0, f"存在 {bad} 条非流形边（cnt!=2）"


def test_point_triangle_distance_uneven_triangle_sizes():
    # 回归：不能只精算质心最近的 k=64 个三角形。
    # 大三角形贴近查询点但质心远（~3.34），大量小三角形质心更近（1.9）但表面更远。
    # 旧实现返回 1.9，全量精确结果为 0.1。
    verts = [[-10.0, -10.0, -0.1], [10.0, -10.0, -0.1], [0.0, 10.0, -0.1]]
    faces = [[0, 1, 2]]
    rng = np.random.default_rng(7)
    n_small = 300  # M=301 > 256，确保走 BVH 加速路径而非小网格暴力
    dirs = rng.normal(size=(n_small, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for d in dirs:
        c = 1.9 * d
        ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(d, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        base = len(verts)
        verts.extend([
            (c + 0.01 * e1).tolist(),
            (c - 0.005 * e1 + 0.01 * e2).tolist(),
            (c - 0.005 * e1 - 0.01 * e2).tolist(),
        ])
        faces.append([base, base + 1, base + 2])
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    assert F.shape[0] > 64  # 确保会触发 KD 候选筛选路径

    p = np.array([[0.0, 0.0, 0.0]])
    dist, _, nearest = _point_triangle_distance(V, F, p)
    assert np.isclose(dist[0], 0.1, atol=1e-6), f"最近距离应为 0.1，实际 {dist[0]}"
    assert int(nearest[0]) == 0


def test_query_sdf_outside_grid_rule_and_gradient():
    # 回归：网格外距离按边界值常数延拓，梯度必须与有限差分一致（夹紧轴分量为 0）
    V, F = make_sphere(1.0, 16, 32)
    sdf = build_sdf(V, F, resolution=16, padding=0.3)
    lo = sdf.origin
    hi = sdf.origin + (np.asarray(sdf.shape, dtype=float) - 1.0) * sdf.cell
    mid = 0.5 * (lo + hi)
    eps = 1e-4

    # 切向坐标避开网格节点（节点处三线性插值有折点，中心差分不等于单侧导数）
    in_plane = mid + 0.37 * sdf.cell
    outside_pts = [
        np.array([lo[0] - 3.0 * sdf.cell, in_plane[1], in_plane[2]]),
        np.array([hi[0] + 3.0 * sdf.cell, in_plane[1], in_plane[2]]),
        np.array([in_plane[0], lo[1] - 3.0 * sdf.cell, in_plane[2]]),
        np.array([in_plane[0], in_plane[1], hi[2] + 3.0 * sdf.cell]),
    ]
    for p in outside_pts:
        d, g = sdf.query_sdf(p)
        # 距离等于夹紧到边界后的查询值（域外常数延拓）
        p_clamped = np.clip(p, lo, hi)
        d_clamped, _ = sdf.query_sdf(p_clamped)
        assert np.isclose(d, d_clamped, atol=1e-12)
        # 解析梯度与中心有限差分逐分量一致
        for ax in range(3):
            e = np.zeros(3)
            e[ax] = eps
            fd = (sdf.query_sdf(p + e)[0] - sdf.query_sdf(p - e)[0]) / (2.0 * eps)
            assert np.isclose(g[ax], fd, atol=1e-5), (
                f"p={p} axis={ax}: grad={g[ax]} vs finite-diff={fd}"
            )
        # 越界轴梯度必须为 0（旧实现低侧边界返回 1）
        out_axes = (p < lo) | (p > hi)
        assert np.all(np.abs(g[out_axes]) < 1e-10)


def test_requirements_ascii_for_windows_gbk():
    # 回归：pip 24.2 在 Windows 默认 GBK 编码下解析 requirements.txt，
    # 非 ASCII 注释会触发解码错误；requirements.txt 必须全为 ASCII。
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "requirements.txt"), "rb") as f:
        raw = f.read()
    non_ascii = [b for b in raw if b >= 128]
    assert not non_ascii, "requirements.txt 含非 ASCII 字节，Windows GBK 下 pip 可能解码失败"


def test_teapot_sdf_npz_roundtrip():
    # 碰撞组：make_teapot → build_sdf → SDF.to_npz → SDF.from_npz 可读回，符号约定正确
    V, F = make_teapot()
    sdf = build_sdf(V, F, resolution=40, padding=0.15)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "teapot_sdf.npz")
        sdf.to_npz(p)
        s2 = SDF.from_npz(p)
        assert s2.shape == sdf.shape
        assert np.isclose(s2.cell, sdf.cell)
        assert np.allclose(s2.data, sdf.data)
        # 内腔可通行（d>0）、实体壁为负（d<0）
        d_cav, _ = s2.query_sdf(np.array([0.0, 0.0, 0.7]))
        d_wall, _ = s2.query_sdf(np.array([0.87, 0.0, 0.7]))
        assert d_cav > 0.0 and d_wall < 0.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
