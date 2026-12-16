"""四面体网格化：把闭合表面网格转成高质量四面体网格。

支持后端（按优先级自动探测）：
- fTetWild   : 外部可执行文件（FloatTetwild_bin / fTetWild），读 .msh 输出
- tetgen     : 外部可执行文件，读 .node/.ele 输出
- pygalmesh  : pip 安装的 CGAL 封装（跨平台 wheel）
- delaunay   : scipy Delaunay 回退（仅适合近凸/星形简单形状，茶壶请用前三者）

返回 (V_tet, T)：V_tet (N,3)、T (M,4) 0 基索引。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np


def tetrahedralize(vertices, faces, backend: str = "auto", cell_size: float | None = None,
                   out_prefix: str | None = None, **kwargs):
    """主入口。backend="auto" 时按 fTetWild → tetgen → pygalmesh → delaunay 探测。"""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)

    if backend == "auto":
        backend = _detect_backend()
        print(f"[tetrahedralize] 自动选择后端：{backend}")

    b = backend.lower()
    if b in ("ftetwild", "float_tetwild", "float-tetwild"):
        return _ftetwild(V, F, out_prefix=out_prefix, **kwargs)
    if b == "tetgen":
        return _tetgen(V, F, cell_size=cell_size, **kwargs)
    if b == "pygalmesh":
        return _pygalmesh(V, F, cell_size=cell_size, **kwargs)
    if b == "delaunay":
        return _delaunay(V, F, **kwargs)
    raise ValueError(f"未知后端：{backend}（可选 auto/fTetWild/tetgen/pygalmesh/delaunay）")


def _find_ftetwild() -> str | None:
    for name in ("fTetWild", "FloatTetwild_bin", "FloatTetWild", "tetwild"):
        path = shutil.which(name)
        if path:
            return path
    return None


def _detect_backend() -> str:
    if _find_ftetwild():
        return "fTetWild"
    if shutil.which("tetgen"):
        return "tetgen"
    try:
        import tetgen  # noqa: F401
        return "tetgen"
    except ImportError:
        pass
    try:
        import pygalmesh  # noqa: F401
        return "pygalmesh"
    except ImportError:
        pass
    return "delaunay"


# --------------------------------------------------------------------------- #
# fTetWild
# --------------------------------------------------------------------------- #
def _ftetwild(V, F, out_prefix=None, extra_args=None):
    exe = _find_ftetwild()
    if exe is None:
        raise FileNotFoundError("未找到 fTetWild 可执行文件，请安装并加入 PATH（https://github.com/wildmeshing/fTetWild）")

    tmp = tempfile.mkdtemp(prefix="ftetwild_")
    in_obj = os.path.join(tmp, "input.obj")
    out_msh = os.path.join(tmp, "output.msh")
    _write_surface_obj(in_obj, V, F)

    cmd = [exe, "-i", in_obj, "-o", out_msh]
    if extra_args:
        cmd += list(extra_args)
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"fTetWild 运行失败：{e.stderr}") from e

    Vt, T = _load_gmsh_msh(out_msh)
    if out_prefix:
        np.savez_compressed(f"{out_prefix}_raw_tets.npz", vertices=Vt, tets=T)
    return Vt.astype(np.float64), T


def _load_gmsh_msh(path: str):
    """解析 Gmsh .msh（2.2 与 4.1 ASCII）中的 4 节点四面体（element type 4）。"""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()

    version = None
    nodes = {}
    tets = []
    n_nodes = n_elems = 0
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("$MeshFormat"):
            version = lines[i + 1].strip()
            i += 2
            continue
        if line.startswith("$Nodes"):
            # 4.1 格式带块计数
            if version and version.split(".")[0] == "4":
                # 头行：<numEntityBlocks> <numNodes> <minNodeTag> <maxNodeTag>（同一行）
                n_blocks, n_nodes, _, _ = map(int, lines[i + 1].split())
                i += 2
                for _ in range(n_blocks):
                    entity, tag, parametric, num = map(int, lines[i].split())
                    i += 1
                    for _ in range(num):
                        # node_id x y z [u [v [w]]]
                        node_id = int(lines[i])
                        coords = lines[i + 1].split()
                        x, y, z = map(float, coords[:3])
                        nodes[node_id] = (x, y, z)
                        i += 2
            else:
                n_nodes = int(lines[i + 1])
                i += 2
                for _ in range(n_nodes):
                    node_id, x, y, z = map(float, lines[i].split())
                    nodes[int(node_id)] = (x, y, z)
                    i += 1
            continue
        if line.startswith("$Elements"):
            if version and version.split(".")[0] == "4":
                # 头行：<numEntityBlocks> <numElements> <minElementTag> <maxElementTag>（同一行）
                n_blocks, n_elems, _, _ = map(int, lines[i + 1].split())
                i += 2
                for _ in range(n_blocks):
                    _, _, elem_type, num = map(int, lines[i].split())
                    i += 1
                    if elem_type == 4:
                        for _ in range(num):
                            _, ids = _parse_elem_line(lines[i], int)
                            tets.append(ids[:4])
                            i += 1
                    else:
                        i += num
            else:
                n_elems = int(lines[i + 1])
                i += 2
                for _ in range(n_elems):
                    eid, etype, _ntags, *rest = lines[i].split()
                    if int(etype) == 4:
                        # 前 3 个是 tags，之后是 4 个节点
                        tags = int(_ntags)
                        ids = list(map(int, rest[tags:tags + 4]))
                        tets.append(ids)
                    i += 1
            continue
        i += 1

    if not tets:
        raise RuntimeError("Gmsh .msh 中未找到四面体（element type 4）")

    order = sorted(nodes.keys())
    lookup = {nid: k for k, nid in enumerate(order)}
    Vt = np.array([nodes[nid] for nid in order], dtype=np.float64)
    T = np.array([[lookup[i] for i in tet] for tet in tets], dtype=np.int64)
    return Vt, T


def _parse_elem_line(line, cast):
    parts = line.split()
    eid = cast(parts[0])
    tags = [int(x) for x in parts[1:]]
    return eid, tags


# --------------------------------------------------------------------------- #
# tetgen
# --------------------------------------------------------------------------- #
def _tetgen(V, F, cell_size=None, extra_args=None, **kwargs):
    """优先使用 pip 安装的 tetgen Python 包（Windows 有预编译 wheel），
    否则回退到系统 tetgen 可执行文件。"""
    try:
        import tetgen as _tg
    except ImportError:
        return _tetgen_exe(V, F, cell_size=cell_size, extra_args=extra_args)

    tg = _tg.TetGen(np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64))
    opts = dict(order=1, quality=True)
    if cell_size is not None:
        opts["maxvolume"] = float(cell_size)  # 最大四面体体积约束（-a）
    if kwargs.get("minratio") is not None:
        opts["minratio"] = float(kwargs["minratio"])
    if kwargs.get("mindihedral") is not None:
        opts["mindihedral"] = float(kwargs["mindihedral"])
    tg.tetrahedralize(**opts)
    Vt = np.asarray(tg.node, dtype=np.float64)
    T = np.asarray(tg.elem, dtype=np.int64)   # 已是 0 基索引
    return Vt, T


def _tetgen_exe(V, F, cell_size=None, extra_args=None):
    exe = shutil.which("tetgen")
    if exe is None:
        raise FileNotFoundError("未找到 tetgen，请 `pip install tetgen` 或安装可执行文件并加入 PATH")

    tmp = tempfile.mkdtemp(prefix="tetgen_")
    in_stl = os.path.join(tmp, "input.stl")
    _write_surface_stl(in_stl, V, F)

    cmd = [exe, "-p", "-q"]
    if cell_size is not None:
        cmd += ["-a", str(cell_size)]
    if extra_args:
        cmd += list(extra_args)
    cmd += [in_stl]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=tmp)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"tetgen 运行失败：{e.stderr}") from e

    node = os.path.join(tmp, "input.1.node")
    ele = os.path.join(tmp, "input.1.ele")
    Vt, T = _load_tetgen(node, ele)
    return Vt.astype(np.float64), T


def _load_tetgen(node_path, ele_path):
    with open(node_path) as f:
        lines = f.read().splitlines()
    n_nodes = int(lines[0].split()[0])
    Vt = np.array([[float(x) for x in lines[1 + i].split()[1:4]] for i in range(n_nodes)],
                  dtype=np.float64)
    with open(ele_path) as f:
        lines = f.read().splitlines()
    n_ele = int(lines[0].split()[0])
    T = np.array([[int(x) for x in lines[1 + i].split()[1:5]] for i in range(n_ele)],
                 dtype=np.int64) - 1  # tetgen 1 基 → 0 基
    return Vt, T


# --------------------------------------------------------------------------- #
# pygalmesh
# --------------------------------------------------------------------------- #
def _pygalmesh(V, F, cell_size=None, max_edge=None, **kwargs):
    import pygalmesh

    if cell_size is None:
        cell_size = _bbox_diag(V) * 0.05
    mesh = pygalmesh.generate_from_arrays(V, F, max_cell_circumradius=cell_size, **kwargs)
    Vt = np.asarray(mesh.points, dtype=np.float64)
    T = np.asarray(mesh.cells_dict["tetra"], dtype=np.int64)
    return Vt, T


# --------------------------------------------------------------------------- #
# Delaunay 回退
# --------------------------------------------------------------------------- #
def _delaunay(V, F, max_edge=None, **kwargs):
    """scipy Delaunay 回退：表面顶点 + 均匀内部采样 → 4 单纯形 → 保留质心在内者。

    仅对近凸/星形简单形状可靠；复杂凹模型（茶壶）请使用 fTetWild/tetgen/pygalmesh。
    """
    from scipy.spatial import Delaunay

    lo, hi = V.min(axis=0), V.max(axis=0)
    center = (lo + hi) / 2.0
    diag = (hi - lo).max()

    # 内部采样：球状排布 + 抖动，密度与表面顶点数匹配
    n_inner = max(64, V.shape[0] // 4)
    rng = np.random.default_rng(0)
    inner = []
    k = 0
    while len(inner) < n_inner and k < 1000:
        p = center + (rng.random(3) - 0.5) * diag
        if _point_inside(V, F, p):
            inner.append(p)
        k += 1
    inner = np.array(inner).reshape(-1, 3)

    pts = np.concatenate([V, inner], axis=0)
    tri = Delaunay(pts)
    simplices = tri.simplices  # (K, 4)

    # 过滤：质心在网格内部的四面体保留
    cent = pts[simplices].mean(axis=1)
    inside = np.array([_point_inside(V, F, c) for c in cent])
    T = simplices[inside]
    if T.shape[0] == 0:
        raise RuntimeError("Delaunay 回退生成 0 个四面体，请改用 fTetWild/tetgen/pygalmesh")

    # 剔除共球/共面退化单纯形（按网格尺度判定），避免退化单元进入静息量/导出
    from .rest_state import degenerate_tet_indices
    bad = degenerate_tet_indices(pts, T)
    if bad.size:
        T = np.delete(T, bad, axis=0)
        print(f"[tetrahedralize] Delaunay 回退剔除 {bad.size} 个退化四面体，索引: {bad.tolist()}")
        if T.shape[0] == 0:
            raise RuntimeError("Delaunay 回退剔除退化单元后剩余 0 个四面体，请改用 fTetWild/tetgen/pygalmesh")

    Vt = pts
    # 去除未使用的顶点，重建索引
    used = np.unique(T)
    remap = np.full(Vt.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(used.shape[0])
    return Vt[used], remap[T]


def _point_inside(V, F, p, n_rays=8):
    """射线法判断点是否在闭合网格内（多方向投票）。"""
    inside_votes = 0
    rng = np.random.default_rng(123)
    for _ in range(n_rays):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        hits = 0
        a = V[F[:, 0]]
        b = V[F[:, 1]]
        c = V[F[:, 2]]
        e1 = b - a
        e2 = c - a
        pvec = np.cross(d[None, :], e2)
        det = np.einsum("ij,ij->i", pvec, e1)
        valid = np.abs(det) > 1e-12
        if not valid.any():
            continue
        inv = 1.0 / det[valid]
        tvec = p[None, :] - a[valid]
        u = np.einsum("ij,ij->i", tvec, pvec[valid]) * inv
        q = np.cross(tvec, e1[valid])
        v = np.einsum("ij,ij->i", d[None, :] * np.ones_like(q), q) * inv
        t = np.einsum("ij,ij->i", q, e2[valid]) * inv
        hits = int(((u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)).sum())
        if hits % 2 == 1:
            inside_votes += 1
    return inside_votes > n_rays // 2


# --------------------------------------------------------------------------- #
# 边界表面提取
# --------------------------------------------------------------------------- #
# 正定向四面体 (det(D_m) > 0) 的 4 个外表面（顶点相对顺序，法线朝外）。
# 推导：对 v0=(0,0,0), v1=(1,0,0), v2=(0,1,0), v3=(0,0,1)（det=+1），
# 外表面依次为 (v0,v2,v1)、(v0,v1,v3)、(v1,v2,v3)、(v0,v3,v2)。
_TET_FACES = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int64)


def extract_boundary_surface(vertices, tets):
    """从四面体网格提取实际边界表面（角色三/四联调用）。

    参数
    ----
    vertices : (N, 3) 四面体网格顶点（物理顶点）
    tets     : (M, 4) 四面体索引（须已正定向，det(D_m) > 0，见 compute_rest_state）

    返回
    ----
    dict，字段：
    - surface_indices : (Ns,)   int64   表面顶点对应的物理（四面体网格）顶点编号
    - surface_V       : (Ns, 3) float64 表面顶点坐标 = vertices[surface_indices]
    - surface_F       : (Ms, 3) int64   边界三角面，**局部**表面索引（索引 surface_V）
    - surface_faces   : (Ms, 3) int64   边界三角面，**全局**物理顶点索引（索引 vertices）
    - boundary_mask   : (N,)    bool    表面顶点标记（True = 该物理顶点在表面上）

    索引约定（重要）：
    ``surface_faces = surface_indices[surface_F]``。即 ``surface_F`` 使用局部表面
    索引（配合 ``surface_V`` 直接使用），``surface_faces`` 使用全局物理顶点索引。
    边界面的法线朝外（相对实体）。
    """
    V = np.asarray(vertices, dtype=np.float64)
    T = np.asarray(tets, dtype=np.int64)

    # 每个四面体贡献 4 个外表面（相对顺序已保证法线朝外）
    faces = T[:, _TET_FACES].reshape(-1, 3)          # (4M, 3) 全局索引，有向
    key = np.sort(faces, axis=1)                     # 无序键（识别共面）
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    is_boundary = counts[inverse] == 1               # 只出现一次的面 = 边界
    surface_faces = faces[is_boundary]               # 有向（外法线）

    surface_indices = np.unique(surface_faces)       # 表面顶点全局编号（升序）
    local = np.full(V.shape[0], -1, dtype=np.int64)
    local[surface_indices] = np.arange(surface_indices.shape[0])
    surface_F = local[surface_faces]                 # 边界面转局部表面索引

    surface_V = V[surface_indices]
    boundary_mask = np.zeros(V.shape[0], dtype=bool)
    boundary_mask[surface_indices] = True

    return dict(
        surface_indices=surface_indices,
        surface_V=surface_V,
        surface_F=surface_F,
        surface_faces=surface_faces,
        boundary_mask=boundary_mask,
    )


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _bbox_diag(V):
    return float((V.max(axis=0) - V.min(axis=0)).max())


def _write_surface_obj(path, V, F):
    with open(path, "w") as f:
        for v in V:
            f.write(f"v {v[0]:.8g} {v[1]:.8g} {v[2]:.8g}\n")
        for t in F:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


def _write_surface_stl(path, V, F):
    a = V[F[:, 0]]
    b = V[F[:, 1]]
    c = V[F[:, 2]]
    n = np.cross(b - a, c - a)
    nl = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(nl < 1e-14, 1.0, nl)
    with open(path, "w") as f:
        f.write("solid cg_project\n")
        for (na, pa, pb, pc) in zip(n, a, b, c):
            f.write(f"  facet normal {na[0]:.6g} {na[1]:.6g} {na[2]:.6g}\n")
            f.write("    outer loop\n")
            for p in (pa, pb, pc):
                f.write(f"      vertex {p[0]:.6g} {p[1]:.6g} {p[2]:.6g}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write("endsolid cg_project\n")
