"""3D 有符号距离场（SDF）体素化与 O(1) 三线性插值查询。

将复杂静态障碍物网格（如茶壶）离线体素化为 3D SDF 网格，
提供常数时间复杂度的三线性插值查询接口 ``query_sdf(x)``。

约定：
- 距离 ``d`` 在物体内部为负、外部为正。
- 梯度 ``grad`` 为距离场的解析梯度；接近表面时其方向 ≈ 单位外法线。
"""

from __future__ import annotations

import numpy as np


class SDF:
    """体素 SDF 场。由 :func:`build_sdf` 构造，也可从 npz 恢复。"""

    def __init__(self, origin: np.ndarray, cell: float, data: np.ndarray):
        self.origin = np.asarray(origin, dtype=np.float64)  # 网格第 0 个采样点坐标
        self.cell = float(cell)                             # 体素边长
        self.data = np.asarray(data, dtype=np.float64)      # (nx, ny, nz)
        self.shape = self.data.shape

    def query_sdf(self, x):
        """查询有符号距离与梯度。O(1) 三线性插值。

        参数
        ----
        x : (3,) 或 (N, 3) 世界坐标

        返回
        ----
        (d, grad)
        d    : 标量 或 (N,)     有符号距离（内负外正）
        grad : (3,) 或 (N, 3)   距离场梯度（解析，接近表面时 ≈ 外法线）
        """
        x = np.asarray(x, dtype=np.float64)
        single = x.ndim == 1
        x = np.atleast_2d(x)

        nx, ny, nz = self.shape
        g = (x - self.origin) / self.cell            # 网格局部坐标
        g = np.clip(g, 0.0, [nx - 1.0, ny - 1.0, nz - 1.0])

        i = np.floor(g).astype(np.int64)
        f = g - i                                    # 小数部分 ∈ [0, 1)
        i0, j0, k0 = i[:, 0], i[:, 1], i[:, 2]
        i1 = np.minimum(i0 + 1, nx - 1)
        j1 = np.minimum(j0 + 1, ny - 1)
        k1 = np.minimum(k0 + 1, nz - 1)

        D = self.data
        c000 = D[i0, j0, k0]
        c100 = D[i1, j0, k0]
        c010 = D[i0, j1, k0]
        c110 = D[i1, j1, k0]
        c001 = D[i0, j0, k1]
        c101 = D[i1, j0, k1]
        c011 = D[i0, j1, k1]
        c111 = D[i1, j1, k1]

        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        w000 = (1 - fx) * (1 - fy) * (1 - fz)
        w100 = fx * (1 - fy) * (1 - fz)
        w010 = (1 - fx) * fy * (1 - fz)
        w110 = fx * fy * (1 - fz)
        w001 = (1 - fx) * (1 - fy) * fz
        w101 = fx * (1 - fy) * fz
        w011 = (1 - fx) * fy * fz
        w111 = fx * fy * fz

        d = (c000 * w000 + c100 * w100 + c010 * w010 + c110 * w110
             + c001 * w001 + c101 * w101 + c011 * w011 + c111 * w111)

        # 三线性插值的解析梯度（局部网格坐标），除以 cell 转物理坐标
        gx = ((c100 - c000) * (1 - fy) * (1 - fz) + (c110 - c010) * fy * (1 - fz)
              + (c101 - c001) * (1 - fy) * fz + (c111 - c011) * fy * fz) / self.cell
        gy = ((c010 - c000) * (1 - fx) * (1 - fz) + (c110 - c100) * fx * (1 - fz)
              + (c011 - c001) * (1 - fx) * fz + (c111 - c101) * fx * fz) / self.cell
        gz = ((c001 - c000) * (1 - fx) * (1 - fy) + (c101 - c100) * fx * (1 - fy)
              + (c011 - c010) * (1 - fx) * fy + (c111 - c110) * fx * fy) / self.cell
        grad = np.stack([gx, gy, gz], axis=1)

        if single:
            return d[0], grad[0]
        return d, grad

    def query_sdf_normal(self, x):
        """返回单位外法线（梯度归一化）。"""
        d, g = self.query_sdf(x)
        g = np.atleast_2d(g)
        n = np.linalg.norm(g, axis=1, keepdims=True)
        g = g / np.where(n < 1e-12, 1.0, n)
        if np.asarray(x).ndim == 1:
            return g[0]
        return g

    def to_npz(self, path: str):
        np.savez_compressed(path, origin=self.origin, cell=np.array(self.cell), data=self.data)

    @staticmethod
    def from_npz(path: str) -> "SDF":
        z = np.load(path)
        return SDF(z["origin"], float(z["cell"]), z["data"])


# --------------------------------------------------------------------------- #
# SDF 构建
# --------------------------------------------------------------------------- #
def build_sdf(vertices, faces, resolution: int = 64, padding: float = 0.15,
              sign_method: str = "nearest_normal") -> SDF:
    """把闭合表面网格体素化为 SDF。

    参数
    ----
    resolution : 体素分辨率（最长轴方向）
    padding    : 包围盒外扩比例
    sign_method: "nearest_normal"（快，默认，靠最近面元法线定符号）
                 "raycast"        （更鲁棒，Möller–Trumbore 射线求交，慢）

    说明：nearest_normal 对光滑闭合曲面（如茶壶主体）符号准确、速度最快，
    高模网格下精度足够；raycast 用于薄壁/凹腔等更严苛的拓扑判定。
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[1] != 3 or F.shape[1] != 3:
        raise ValueError("vertices 须为 (N,3)，faces 须为 (M,3)")

    lo = V.min(axis=0)
    hi = V.max(axis=0)
    extent = (hi - lo).max()
    pad = padding * extent
    lo -= pad
    hi += pad

    cell = (hi - lo).max() / resolution
    nx = int(np.ceil((hi[0] - lo[0]) / cell)) + 1
    ny = int(np.ceil((hi[1] - lo[1]) / cell)) + 1
    nz = int(np.ceil((hi[2] - lo[2]) / cell)) + 1

    gx = lo[0] + np.arange(nx) * cell
    gy = lo[1] + np.arange(ny) * cell
    gz = lo[2] + np.arange(nz) * cell
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)  # (nx*ny*nz, 3)

    # 无符号距离 + 最近面元法线
    samples, normals = _surface_samples(V, F)
    tree, dist, nearest = _nearest(samples, grid)

    if sign_method == "nearest_normal":
        n = normals[nearest]                      # 最近采样点的法线
        sign = np.where(np.einsum("ij,ij->i", grid - samples[nearest], n) >= 0.0, 1.0, -1.0)
    elif sign_method == "raycast":
        sign = _raycast_sign(V, F, grid)
    else:
        raise ValueError(f"未知 sign_method：{sign_method}")

    d = (dist * sign).reshape(nx, ny, nz)
    return SDF(lo, cell, d)


def _surface_samples(V: np.ndarray, F: np.ndarray):
    """返回表面采样点与对应法线：顶点（顶点法线）+ 面心（面法线）。"""
    # 面法线（未归一化，长度 = 2*面积）
    a = V[F[:, 0]]
    b = V[F[:, 1]]
    c = V[F[:, 2]]
    face_n = np.cross(b - a, c - a)              # (M, 3)
    face_c = (a + b + c) / 3.0

    # 顶点法线：相邻面法线的面积加权平均
    vn = np.zeros_like(V)
    np.add.at(vn, F[:, 0], face_n)
    np.add.at(vn, F[:, 1], face_n)
    np.add.at(vn, F[:, 2], face_n)
    nv = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.where(nv < 1e-14, 1.0, nv)

    nf = np.linalg.norm(face_n, axis=1, keepdims=True)
    face_n = face_n / np.where(nf < 1e-14, 1.0, nf)

    samples = np.concatenate([V, face_c], axis=0)
    normals = np.concatenate([vn, face_n], axis=0)
    return samples, normals


def _nearest(samples: np.ndarray, query: np.ndarray):
    """最近点查询，返回 (tree, dist, nearest_idx)。优先 cKDTree，回退暴力。"""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        tree = None
        # 分块暴力最近点（仅小规模可用）
        n = query.shape[0]
        CH = 4096
        dist = np.empty(n)
        idx = np.empty(n, dtype=np.int64)
        for s in range(0, n, CH):
            e = min(s + CH, n)
            d2 = ((query[s:e, None, :] - samples[None, :, :]) ** 2).sum(axis=2)
            idx[s:e] = d2.argmin(axis=1)
            dist[s:e] = np.sqrt(d2.min(axis=1))
        return tree, dist, idx
    tree = cKDTree(samples)
    dist, idx = tree.query(query, k=1)
    return tree, dist, idx


def _raycast_sign(V: np.ndarray, F: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Möller–Trumbore 射线求交判断内外：沿 +x 发射射线，奇数交点为内部(-1)。

    分块向量化（对 query 分块，对全部三角形广播）。小网格可用，大网格慢。
    """
    a = V[F[:, 0]]
    b = V[F[:, 1]]
    c = V[F[:, 2]]
    e1 = b - a
    e2 = c - a
    sign = np.empty(query.shape[0])
    CH = 256
    eps = 1e-12
    for s in range(0, query.shape[0], CH):
        o = query[s : s + CH]
        hit = np.zeros(o.shape[0], dtype=np.int64)
        for fa, fe1, fe2 in zip(a, e1, e2):
            p = np.cross(np.ones_like(o) * np.array([1.0, 0.0, 0.0]), fe2)
            det = np.einsum("ij,j->i", p, fe1)
            good = np.abs(det) > eps
            if not good.any():
                continue
            inv_det = 1.0 / det[good]
            tvec = o[good] - fa
            u = np.einsum("ij,j->i", tvec, p) * inv_det
            q = np.cross(tvec, fe1)
            v = np.einsum("ij,j->i", np.ones_like(o[good]) * np.array([1.0, 0.0, 0.0]), q) * inv_det
            t = np.einsum("ij,j->i", q, fe2) * inv_det
            hit[good] += (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        sign[s : s + CH] = np.where(hit % 2 == 1, -1.0, 1.0)
    return sign
