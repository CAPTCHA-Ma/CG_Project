"""极简网格读写：仅依赖 numpy。

统一返回格式 ``(vertices, faces)``：
- vertices: (N, 3) float32
- faces:    (M, 3) int64 三角形顶点索引（0 基）
"""

from __future__ import annotations

import numpy as np


def load_surface_mesh(path: str):
    """按扩展名分发给对应解析器，返回 (vertices, faces)。"""
    ext = str(path).lower().rsplit(".", 1)[-1]
    if ext == "obj":
        return _load_obj(path)
    if ext == "ply":
        return _load_ply(path)
    if ext == "off":
        return _load_off(path)
    if ext == "stl":
        return _load_stl(path)
    raise ValueError(f"不支持的网格格式：.{ext}（支持 obj / ply / off / stl）")


def save_obj(path: str, vertices, faces):
    """导出三角形网格为 .obj。"""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    with open(path, "w", encoding="utf-8") as f:
        for v in V:
            f.write(f"v {v[0]:.8g} {v[1]:.8g} {v[2]:.8g}\n")
        for tri in F:
            f.write(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}\n")


# --------------------------------------------------------------------------- #
# .obj
# --------------------------------------------------------------------------- #
def _load_obj(path: str):
    vs: list[list[float]] = []
    fs: list[list[int]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                vs.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = []
                for p in parts:
                    # 兼容 f v 、f v/vt 、f v/vt/vn
                    idx.append(int(p.split("/")[0]))
                # 负索引相对当前顶点数（1 基）
                idx = [i if i > 0 else i + len(vs) + 1 for i in idx]
                # 多边形扇形三角化
                for k in range(1, len(idx) - 1):
                    fs.append([idx[0], idx[k], idx[k + 1]])
    V = np.asarray(vs, dtype=np.float32).reshape(-1, 3)
    F = np.asarray(fs, dtype=np.int64).reshape(-1, 3) - 1
    return V, F


# --------------------------------------------------------------------------- #
# .ply (ascii)
# --------------------------------------------------------------------------- #
def _load_ply(path: str):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    assert lines[0].strip() == "ply", "不是合法的 ply 文件"
    n_vert = n_face = 0
    i = 1
    while lines[i].strip() != "end_header":
        tok = lines[i].split()
        if tok and tok[0] == "element":
            if tok[1] == "vertex":
                n_vert = int(tok[2])
            elif tok[1] == "face":
                n_face = int(tok[2])
        i += 1
    data_start = i + 1

    V = np.array(
        [[float(x) for x in lines[data_start + k].split()[:3]] for k in range(n_vert)],
        dtype=np.float32,
    )
    faces = []
    for k in range(n_face):
        parts = lines[data_start + n_vert + k].split()
        n = int(parts[0])  # 面顶点数
        vidx = [int(x) for x in parts[1 : 1 + n]]
        for j in range(1, n - 1):
            faces.append([vidx[0], vidx[j], vidx[j + 1]])
    F = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    return V, F


# --------------------------------------------------------------------------- #
# .off
# --------------------------------------------------------------------------- #
def _load_off(path: str):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    if not lines[0].strip().upper().startswith("OFF"):
        lines = lines[1:]  # 有的 off 首行是 OFF，有的是 COFF
    n_vert, n_face, _ = map(int, lines[0].split())
    V = np.array(
        [[float(x) for x in lines[1 + k].split()[:3]] for k in range(n_vert)],
        dtype=np.float32,
    )
    faces = []
    for k in range(n_face):
        parts = lines[1 + n_vert + k].split()
        n = int(parts[0])
        vidx = [int(x) for x in parts[1 : 1 + n]]
        for j in range(1, n - 1):
            faces.append([vidx[0], vidx[j], vidx[j + 1]])
    F = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    return V, F


# --------------------------------------------------------------------------- #
# .stl (ascii)
# --------------------------------------------------------------------------- #
def _load_stl(path: str):
    vs: list[list[float]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    i = 0
    while i < len(lines):
        if "facet normal" in lines[i]:
            verts = []
            for _ in range(3):
                i += 1
                while "vertex" not in lines[i]:
                    i += 1
                parts = lines[i].split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            vs.append(verts)
        i += 1
    # 去重顶点（stl 每个三角形独立存顶点）
    V, F = _weld(np.asarray(vs, dtype=np.float32).reshape(-1, 3))
    return V, F


def _weld(verts: np.ndarray):
    """把重复顶点焊接成 (unique_V, faces)。"""
    uniq, inverse = np.unique(verts, axis=0, return_inverse=True)
    F = inverse.reshape(-1, 3).astype(np.int64)
    return uniq.astype(np.float32), F
