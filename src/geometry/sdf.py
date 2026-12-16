"""3D 有符号距离场（SDF）体素化与 O(1) 三线性插值查询。

将复杂静态障碍物网格（如茶壶）离线体素化为 3D SDF 网格，
提供常数时间复杂度的三线性插值查询接口 ``query_sdf(x)``。

约定：
- 距离 ``d`` 在固体内部为负、外部（空气/空腔）为正。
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

        网格外查询规则
        --------------
        数据定义域为闭盒 ``[origin, origin + (shape - 1) * cell]``。
        域外查询按**坐标夹紧到定义域边界**处理：距离取边界上的三线性插值值
        （即沿越界坐标轴做常数延拓），梯度是这一夹紧延拓场的解析梯度——
        沿任一被夹紧的坐标轴分量恒为 0，其余轴仍取边界处的插值导数。
        这与对 ``query_sdf`` 做有限差分的结果一致；若三个分量均为 0，
        ``query_sdf_normal`` 返回零向量。
        """
        x = np.asarray(x, dtype=np.float64)
        single = x.ndim == 1
        x = np.atleast_2d(x)

        nx, ny, nz = self.shape
        hi = np.array([nx - 1.0, ny - 1.0, nz - 1.0], dtype=np.float64)
        g_raw = (x - self.origin) / self.cell        # 未夹紧的网格局部坐标
        clamped = (g_raw < 0.0) | (g_raw > hi)       # 严格位于定义域外的轴
        g = np.clip(g_raw, 0.0, hi)

        # 单元起点；G == hi 时退回到最后一个单元并令 f=1（保持上边界的内侧导数）
        max_start = np.maximum(self.shape[0] - 2, 0), np.maximum(self.shape[1] - 2, 0), np.maximum(self.shape[2] - 2, 0)
        i = np.minimum(np.floor(g).astype(np.int64),
                       np.array(max_start, dtype=np.int64)[None, :])
        f = g - i                                    # 小数部分 ∈ [0, 1]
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
        # 被夹紧的坐标轴上距离为常数延拓，因此对应梯度分量必须为 0
        gx = np.where(clamped[:, 0], 0.0, gx)
        gy = np.where(clamped[:, 1], 0.0, gy)
        gz = np.where(clamped[:, 2], 0.0, gz)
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
        """从 npz 恢复 SDF。

        兼容两种字段命名：
        - 独立 SDF 文件：``origin`` / ``cell`` / ``data``（``SDF.to_npz`` 输出）
        - mesh_data.npz：  ``sdf_origin`` / ``sdf_cell`` / ``sdf_data``（``pipeline.preprocess`` 输出）
        """
        with np.load(path) as z:
            keys = set(z.files)
            if {"origin", "cell", "data"} <= keys:
                origin, cell, data = z["origin"], float(z["cell"]), z["data"]
            elif {"sdf_origin", "sdf_cell", "sdf_data"} <= keys:
                origin, cell, data = z["sdf_origin"], float(z["sdf_cell"]), z["sdf_data"]
            else:
                raise KeyError(
                    "npz 中未找到 SDF 字段：需要 origin/cell/data 或 sdf_origin/sdf_cell/sdf_data"
                )
            # 复制为独立数组，随 with 块关闭文件句柄（避免 Windows 文件锁）
            return SDF(np.array(origin), cell, np.array(data))


# --------------------------------------------------------------------------- #
# SDF 构建
# --------------------------------------------------------------------------- #
def build_sdf(vertices, faces, resolution: int = 64, padding: float = 0.15,
              sign_method: str = "nearest_normal") -> SDF:
    """把表面网格体素化为 SDF。

    参数
    ----
    resolution : 体素分辨率（最长轴方向）
    padding    : 包围盒外扩比例
    sign_method: "nearest_normal"（默认）——按最近点所在面、棱或顶点的外法线定符号
                 "raycast"        ——真实距离 + 多方向射线求交（奇偶）定符号，鲁棒、慢

    说明：距离统一使用点到三角形的**真实最近距离**（而非顶点/面心采样近似），
    ``nearest_normal`` 要求闭合网格共享顶点索引、面朝外且定向一致；
    闭合网格面朝向不一致时可选 ``raycast``。
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3:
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

    # 真实点到三角形最近距离 + 最近三角形索引 + 最近点
    dist, closest, nearest_tri = _point_triangle_distance(V, F, grid)

    if sign_method == "nearest_normal":
        n = _pseudonormals(V, F, closest, nearest_tri)
        sign = np.where(np.einsum("ij,ij->i", grid - closest, n) >= 0.0, 1.0, -1.0)
    elif sign_method == "raycast":
        sign = _raycast_sign(V, F, grid)
    else:
        raise ValueError(f"未知 sign_method：{sign_method}")

    d = (dist * sign).reshape(nx, ny, nz)
    return SDF(lo, cell, d)


def _face_normals(V: np.ndarray, F: np.ndarray):
    """每个三角形的外法线（归一化；退化三角形给零向量）。"""
    a = V[F[:, 0]]
    b = V[F[:, 1]]
    c = V[F[:, 2]]
    n = np.cross(b - a, c - a)
    nl = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(nl == 0, 1.0, nl)


def _pseudonormals(V, F, closest, nearest_tri):
    """面内用单位法线，棱上合计相邻面法线，顶点处按各面内角加权。

    只取点积符号，无需再归一化。共享特征的法线不依赖于最近距离并列时选中的面。
    """
    fn = _face_normals(V, F)
    # 每个面的第 i 条边连接局部顶点 i 和 (i+1)%3，按无向边聚合。
    edges = np.stack((F, np.roll(F, -1, axis=1)), axis=-1)
    unique, ids = np.unique(np.sort(edges.reshape(-1, 2), axis=1),
                            axis=0, return_inverse=True)
    ids = ids.reshape(F.shape)
    edge_n = np.zeros((len(unique), 3))
    vertex_n = np.zeros_like(V)
    for i in range(3):
        np.add.at(edge_n, ids[:, i], fn)
        a = V[F[:, i]]
        u = V[F[:, (i + 1) % 3]] - a
        v = V[F[:, i - 1]] - a
        angle = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(axis=1))
        np.add.at(vertex_n, F[:, i], angle[:, None] * fn)

    # 最近点已在三角形内；到两条边的距离同时为零时取公共顶点。
    tol = 64 * np.finfo(float).eps * np.max(np.abs(V))
    tri = F[nearest_tri]
    normals = fn[nearest_tri]
    on_edge = np.empty(tri.shape, dtype=bool)
    for i in range(3):
        a = V[tri[:, i]]
        edge = V[tri[:, (i + 1) % 3]] - a
        area = np.linalg.norm(np.cross(closest - a, edge), axis=1)
        mask = area <= tol * np.linalg.norm(edge, axis=1)
        on_edge[:, i] = mask
        normals[mask] = edge_n[ids[nearest_tri[mask], i]]
    for i in range(3):
        mask = on_edge[:, i - 1] & on_edge[:, i]
        normals[mask] = vertex_n[tri[mask, i]]
    return normals


# --------------------------------------------------------------------------- #
# 点到三角形真实最近距离
# --------------------------------------------------------------------------- #
def _closest_on_triangles(P, Ai, Bi, Ci):
    """点到三角形的最近点与距离平方（Ericson, Real-Time Collision Detection）。

    参数
    ----
    P : (Q, 3)
    Ai, Bi, Ci : (Q, K, 3)  第 j 列为第 j 个候选三角形的三个顶点

    返回
    ----
    closest : (Q, K, 3)
    dist2   : (Q, K)
    """
    ap = P[:, None, :] - Ai
    bp = P[:, None, :] - Bi
    cp = P[:, None, :] - Ci
    ab = Bi - Ai
    ac = Ci - Ai

    d1 = (ap * ab).sum(-1)
    d2 = (ap * ac).sum(-1)
    d3 = (bp * ab).sum(-1)
    d4 = (bp * ac).sum(-1)
    d5 = (cp * ab).sum(-1)
    d6 = (cp * ac).sum(-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    p_ab = Ai + (d1 / (d1 - d3 + 1e-30))[..., None] * ab
    p_ac = Ai + (d2 / (d2 - d6 + 1e-30))[..., None] * ac
    p_bc = Bi + ((d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-30))[..., None] * (Ci - Bi)
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) < 1e-30, 1.0, denom)
    v = vb / safe_denom
    w = vc / safe_denom
    p_face = Ai + v[..., None] * ab + w[..., None] * ac

    rA = (d1 <= 0.0) & (d2 <= 0.0)
    rB = (d3 >= 0.0) & (d4 <= d3)
    rAB = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    rC = (d6 >= 0.0) & (d5 <= d6)
    rAC = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    rBC = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)

    closest = np.where(rA[..., None], Ai,
              np.where(rB[..., None], Bi,
              np.where(rAB[..., None], p_ab,
              np.where(rC[..., None], Ci,
              np.where(rAC[..., None], p_ac,
              np.where(rBC[..., None], p_bc, p_face))))))

    dist2 = ((P[:, None, :] - closest) ** 2).sum(-1)
    return closest, dist2


def _point_triangle_distance(V, F, query, k=64, q_chunk=2048, leaf_size=8):
    """点到网格的**真实**最近距离（保证找到最近三角形，非启发式截断）。

    返回 (dist, closest, nearest_tri)：
    - dist        : (Q,)        最近距离（非负）
    - closest     : (Q, 3)      表面上的最近点
    - nearest_tri : (Q,)        最近三角形索引

    实现：
    - 小网格（``M <= 256``）直接对全部三角形精确暴力。
    - 大网格用三角形 AABB 层次包围盒（BVH）做**分支定界**：节点保存其子树
      所有三角形的轴对齐包围盒；查询时按点到 AABB 的最近距离下界剪枝，
      优先搜索较近子节点，并以当前已发现的最小距离作为上界淘汰不可能更近的
      子树。只有下界不超过当前最优的三角形才会被精算，结果与全量暴力一致，
      与三角形尺寸分布无关（不会因大三角形质心远而漏掉）。

    ``k`` 仅为兼容旧调用而保留，不再使用。
    """
    Q = query.shape[0]
    M = F.shape[0]
    if M == 0:
        raise ValueError("faces 不能为空")
    A = V[F[:, 0]]
    B = V[F[:, 1]]
    C = V[F[:, 2]]

    if M <= 256:
        # 小网格：直接对全部三角形精确计算
        chunk = max(1, min(q_chunk, 500_000 // M))
        dist = np.empty(Q)
        closest = np.zeros((Q, 3))
        nearest = np.zeros(Q, dtype=np.int64)
        for s in range(0, Q, chunk):
            e = min(s + chunk, Q)
            n = e - s
            Ai = np.broadcast_to(A[None, :, :], (n, M, 3))
            Bi = np.broadcast_to(B[None, :, :], (n, M, 3))
            Ci = np.broadcast_to(C[None, :, :], (n, M, 3))
            cl, d2 = _closest_on_triangles(query[s:e], Ai, Bi, Ci)
            j = d2.argmin(axis=1)
            ii = np.arange(n)
            closest[s:e] = cl[ii, j]
            nearest[s:e] = j
            dist[s:e] = d2[ii, j]
        return np.sqrt(dist), closest, nearest

    nodes, root = _build_triangle_bvh(A, B, C, leaf_size=leaf_size)
    best_d2 = np.full(Q, np.inf)
    best_closest = np.zeros((Q, 3))
    best_nearest = np.zeros(Q, dtype=np.int64)

    def visit(node_id, ids):
        bmin, bmax, tris, left, right = nodes[node_id]
        lb = _aabb_dist2(query[ids], bmin, bmax)
        active = lb <= best_d2[ids] + 1e-15        # inf 时全部通过
        ids = ids[active]
        if ids.size == 0:
            return
        if tris is not None:
            cl, d2 = _closest_on_triangles(query[ids], A[tris], B[tris], C[tris])
            j = d2.argmin(axis=1)
            ii = np.arange(ids.size)
            dmin = d2[ii, j]
            upd = dmin < best_d2[ids]
            if upd.any():
                uids = ids[upd]
                best_d2[uids] = dmin[upd]
                best_closest[uids] = cl[ii[upd], j[upd]]
                best_nearest[uids] = tris[j[upd]]
            return

        # 优先访问离点更近的子盒；较远子盒在更新上界后再按需访问
        lb_l = _aabb_dist2(query[ids], nodes[left][0], nodes[left][1])
        lb_r = _aabb_dist2(query[ids], nodes[right][0], nodes[right][1])
        near_left = lb_l <= lb_r
        if near_left.any():
            ids_l = ids[near_left]
            visit(left, ids_l)
            visit(right, ids_l)
        if (~near_left).any():
            ids_r = ids[~near_left]
            visit(right, ids_r)
            visit(left, ids_r)

    visit(root, np.arange(Q))
    return np.sqrt(best_d2), best_closest, best_nearest


def _aabb_dist2(P, bmin, bmax):
    """点 P (n,3) 到轴对齐盒 [bmin, bmax] 的最近距离平方（点在盒内为 0）。"""
    d = np.maximum(np.maximum(bmin - P, P - bmax), 0.0)
    return (d * d).sum(axis=1)


def _build_triangle_bvh(A, B, C, leaf_size=8):
    """构建三角形 AABB 层次包围盒（按质心中位数递归二分）。返回 (nodes, root)。

    每个节点为 ``(bmin, bmax, tris, left, right)``；叶节点 ``tris`` 为三角形索引，
    内部节点 ``tris=None``。
    """
    tri_min = np.minimum(np.minimum(A, B), C)
    tri_max = np.maximum(np.maximum(A, B), C)
    centroids = (A + B + C) / 3.0
    nodes = []

    def build(idxs):
        bmin = tri_min[idxs].min(axis=0)
        bmax = tri_max[idxs].max(axis=0)
        if idxs.size <= leaf_size:
            node_id = len(nodes)
            nodes.append((bmin, bmax, idxs, None, None))
            return node_id
        ext = centroids[idxs].max(axis=0) - centroids[idxs].min(axis=0)
        axis = int(np.argmax(ext))
        order = idxs[np.argsort(centroids[idxs, axis], kind="stable")]
        mid = order.size // 2
        node_id = len(nodes)
        nodes.append(None)
        left = build(order[:mid])
        right = build(order[mid:])
        nodes[node_id] = (bmin, bmax, None, left, right)
        return node_id

    root = build(np.arange(A.shape[0]))
    return nodes, root


# --------------------------------------------------------------------------- #
# 射线求交符号（奇偶法）
# --------------------------------------------------------------------------- #
def _raycast_sign(V, F, query, directions=None, eps=1e-10, q_chunk=256):
    """奇偶射线求交判断内外：返回 -1（内部）/ +1（外部）。

    默认沿三条“非轴向”固定方向各射一条射线，按多数票决定符号。刻意避开
    坐标轴方向，防止与轴对齐网格（如立方体）的面/棱/对角相切导致的重复计数。
    仅对闭合（或近似闭合）表面网格可靠。
    """
    if directions is None:
        directions = np.array([
            [1.0, 0.4, 0.7],
            [-0.5, 1.0, 0.3],
            [0.2, -0.6, 1.0],
        ], dtype=np.float64)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    else:
        directions = np.asarray(directions, dtype=np.float64)
        if directions.ndim == 1:
            directions = directions[None, :]

    a = V[F[:, 0]]
    b = V[F[:, 1]]
    c = V[F[:, 2]]
    e1 = b - a
    e2 = c - a

    Q = query.shape[0]
    n_inside = np.zeros(Q, dtype=np.int64)

    for d in directions:
        pvec = np.cross(d, e2)                       # (M, 3)
        det = np.einsum("ij,ij->i", pvec, e1)        # (M,)
        safe = np.abs(det) > eps
        pvec_s = pvec[safe]
        det_s = det[safe]
        a_s = a[safe]
        e1_s = e1[safe]
        e2_s = e2[safe]
        inv = 1.0 / det_s

        odd = np.zeros(Q, dtype=np.int64)
        for s in range(0, Q, q_chunk):
            o = query[s:s + q_chunk, None, :]        # (k, 1, 3)
            tvec = o - a_s[None, :, :]               # (k, M', 3)
            u = np.einsum("kmi,mi->km", tvec, pvec_s) * inv[None, :]
            qv = np.cross(tvec, e1_s[None, :, :])    # (k, M', 3)
            v = np.einsum("kmi,i->km", qv, d) * inv[None, :]
            t = np.einsum("kmi,mi->km", qv, e2_s) * inv[None, :]
            hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 0.0)
            odd[s:s + q_chunk] = hit.sum(axis=1)
        n_inside += (odd % 2 == 1).astype(np.int64)

    return np.where(n_inside > len(directions) // 2, -1.0, 1.0)
