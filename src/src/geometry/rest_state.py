"""预计算四面体的静息形状矩阵逆 D_m^{-1} 与静息体积 W。

约定（对齐 VBD / Chen et al. 2024，见 README 参考文献 1）：

    D_m = [ x1 - x0 | x2 - x0 | x3 - x0 ]   (3x3，列向量为三条共点边)
    W   = det(D_m) / 6                       (四面体有向体积 / 6)

返回值：
- Dm_inv: (M, 3, 3) float64 每个四面体静息形状矩阵的逆
- W:      (M,)     float64 每个四面体静息体积（恒正）
- tets:   (M, 4)   int64   已定向修正的四面体（保证 det(D_m) > 0）
"""

from __future__ import annotations

import numpy as np


def compute_rest_state(vertices, tets):
    """计算静息状态量。

    参数
    ----
    vertices : (N, 3) 网格顶点（静息位置）
    tets     : (M, 4) 四面体顶点索引

    返回
    ----
    Dm_inv, W, tets_orient
    """
    V = np.asarray(vertices, dtype=np.float64)
    T = np.asarray(tets, dtype=np.int64).copy()

    Dm, det = _rest_shape(V, T)

    # 定向修正：若 det < 0，交换后两个顶点使其为正（保证体积恒正、矩阵可逆方向一致）
    neg = det < 0.0
    if neg.any():
        T[neg, 2], T[neg, 3] = T[neg, 3].copy(), T[neg, 2].copy()
        Dm, det = _rest_shape(V, T)

    # 数值保护：退化四面体（det≈0）会导致求逆发散，替换为极小值；
    # Dm_inv 用伴随矩阵 / det_safe 显式求逆，避免对奇异矩阵 np.linalg.inv 崩溃
    det_safe = np.where(np.abs(det) < 1e-14, 1e-14 * np.sign(det + 1e-30), det)

    W = det_safe / 6.0
    Dm_inv = _adjugate(Dm) / det_safe[:, None, None]
    return Dm_inv, W, T


def _adjugate(Dm: np.ndarray):
    """3x3 矩阵的伴随矩阵 adj(Dm)，满足 Dm^{-1} = adj(Dm)/det(Dm)。

    Dm 的列为 a, b, c；adj(Dm) 的行为 b×c、c×a、a×b（对奇异矩阵同样有限）。
    """
    a = Dm[:, :, 0]
    b = Dm[:, :, 1]
    c = Dm[:, :, 2]
    return np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], axis=1)


def _rest_shape(V: np.ndarray, T: np.ndarray):
    X = V[T]                              # (M, 4, 3)
    e = X[:, 1:4, :] - X[:, 0:1, :]       # (M, 3, 3) 三条边
    Dm = np.transpose(e, (0, 2, 1))       # (M, 3, 3) 列 = 边
    det = np.linalg.det(Dm)
    return Dm, det
