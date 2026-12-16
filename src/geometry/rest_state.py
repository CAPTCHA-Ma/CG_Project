"""预计算四面体的静息形状矩阵逆 D_m^{-1} 与静息体积 W。

约定（对齐 VBD / Chen et al. 2024，见 README 参考文献 1）：

    D_m = [ x1 - x0 | x2 - x0 | x3 - x0 ]   (3x3，列向量为三条共点边)
    W   = det(D_m) / 6                       (四面体有向体积 / 6)

返回值：
- Dm_inv: (M, 3, 3) float64 每个四面体静息形状矩阵的逆
- W:      (M,)     float64 每个四面体静息体积（恒正）
- tets:   (M, 4)   int64   已定向修正的四面体（保证 det(D_m) > 0）

退化检测：
- 以被四面体引用顶点的包围盒对角线长度 ``scale`` 作为网格尺度；
  若 ``|det(D_m)| <= 1e-12 * scale^3`` 则视为退化（与模型整体缩放无关）。
- 发现退化单元时抛出 :class:`DegenerateTetrahedraError`（``ValueError`` 子类），
  异常信息与 ``.indices`` 属性给出单元索引，绝不将退化单元写入导出数据。
- 对有效单元验证 ``D_m @ D_m^{-1} ≈ I``，不满足时同样报错并给出单元索引。
"""

from __future__ import annotations

import numpy as np

# 相对网格尺度的退化判定阈值：|det(Dm)| <= _REL_DET_TOL * scale^3
_REL_DET_TOL = 1e-12
# Dm @ Dm_inv 与单位阵的最大逐元素误差容限
_INV_IDENTITY_TOL = 1e-6


class DegenerateTetrahedraError(ValueError):
    """检测到退化（体积相对网格尺度可忽略/不可逆）的四面体单元。"""

    def __init__(self, indices, reason: str = "退化四面体"):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.reason = reason
        idx = self.indices.tolist()
        super().__init__(
            f"{reason}：检测到 {self.indices.size} 个，单元索引: {idx}"
        )


def _scale_and_degenerate_mask(V, T, det, rel_tol=_REL_DET_TOL):
    """按被引用顶点包围盒对角线尺度判定退化单元，返回 (mask, scale)。"""
    used = np.unique(T)
    V_used = V[used]
    extent = V_used.max(axis=0) - V_used.min(axis=0)
    scale = float(np.linalg.norm(extent))
    if scale <= 0.0:
        return np.ones(T.shape[0], dtype=bool), scale
    return np.abs(det) <= rel_tol * scale ** 3, scale


def degenerate_tet_indices(vertices, tets, rel_tol: float = _REL_DET_TOL):
    """返回按网格尺度判定的退化四面体索引（0 基，未做定向修改）。"""
    V = np.asarray(vertices, dtype=np.float64)
    T = np.asarray(tets, dtype=np.int64)
    if T.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    _, det = _rest_shape(V, T)
    mask, _ = _scale_and_degenerate_mask(V, T, det, rel_tol=rel_tol)
    return np.flatnonzero(mask)


def compute_rest_state(vertices, tets):
    """计算静息状态量，并拒绝退化四面体。

    参数
    ----
    vertices : (N, 3) 网格顶点（静息位置）
    tets     : (M, 4) 四面体顶点索引

    返回
    ----
    Dm_inv, W, tets_orient

    异常
    ----
    DegenerateTetrahedraError
        当存在 ``|det(Dm)| <= 1e-12 * scale^3`` 的退化单元，或有效单元的
        ``Dm @ Dm_inv`` 未通过单位阵校验时抛出，``.indices`` 为出错单元索引。
    """
    V = np.asarray(vertices, dtype=np.float64)
    T = np.asarray(tets, dtype=np.int64).copy()
    M = T.shape[0]
    if M == 0:
        return np.zeros((0, 3, 3), dtype=np.float64), np.zeros(0, dtype=np.float64), T

    Dm, det = _rest_shape(V, T)

    # 定向修正：若 det < 0，交换后两个顶点使其为正（保证体积恒正、矩阵可逆方向一致）
    neg = det < 0.0
    if neg.any():
        T[neg, 2], T[neg, 3] = T[neg, 3].copy(), T[neg, 2].copy()
        Dm, det = _rest_shape(V, T)

    # 按网格尺度判退化：使用被四面体引用顶点的包围盒对角线
    degenerate, scale = _scale_and_degenerate_mask(V, T, det)
    if degenerate.any():
        raise DegenerateTetrahedraError(
            np.flatnonzero(degenerate),
            reason=f"退化四面体（|det(Dm)| <= {_REL_DET_TOL:g} * scale^3，scale={scale:.6g}）",
        )

    W = det / 6.0
    Dm_inv = _adjugate(Dm) / det[:, None, None]

    # 验证有效单元的逆矩阵：Dm @ Dm_inv ≈ I
    prod = np.matmul(Dm, Dm_inv)
    residual = np.max(np.abs(prod - np.eye(3)[None, :, :]), axis=(1, 2))
    bad_inv = residual > _INV_IDENTITY_TOL
    if bad_inv.any():
        raise DegenerateTetrahedraError(
            np.flatnonzero(bad_inv),
            reason=(f"逆矩阵校验失败（max|Dm @ Dm_inv - I| > {_INV_IDENTITY_TOL:g}，"
                    f"最大残差 {float(residual[bad_inv].max()):.3g}）"),
        )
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
