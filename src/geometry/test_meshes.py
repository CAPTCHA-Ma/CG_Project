"""程序化生成测试网格（无外部模型时的占位物）。

提供闭合表面网格：球、立方体、海胆（带刺球）。
所有生成器返回 (vertices, faces)。
"""

from __future__ import annotations

import numpy as np


def make_sphere(radius: float = 1.0, n_lat: int = 24, n_lon: int = 48):
    """经纬球（三角化），顶点 (n_lat+1)*(n_lon+1)。"""
    theta = np.linspace(0, np.pi, n_lat + 1)      # 极角
    phi = np.linspace(0, 2 * np.pi, n_lon + 1)    # 方位角
    V = []
    for t in theta:
        for p in phi:
            V.append([
                radius * np.sin(t) * np.cos(p),
                radius * np.sin(t) * np.sin(p),
                radius * np.cos(t),
            ])
    V = np.array(V, dtype=np.float32)

    F = []
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * (n_lon + 1) + j
            b = a + 1
            c = a + (n_lon + 1)
            d = c + 1
            if i > 0:  # 跳过北极退化三角形
                F.append([a, c, b])
            if i < n_lat - 1:  # 跳过南极退化三角形
                F.append([b, c, d])
    F = np.array(F, dtype=np.int64)
    return V, F


def make_icosphere(radius: float = 1.0, subdivisions: int = 3):
    """正二十面体细分球（geodesic sphere）。严格闭合流形，无退化/重复顶点，
    可直接送入 tetgen / fTetWild 做四面体化。"""
    t = (1.0 + np.sqrt(5.0)) / 2.0
    V = np.array([
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ], dtype=np.float64)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    F = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int64)

    for _ in range(subdivisions):
        cache: dict = {}
        new_verts = V.tolist()

        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                m = (V[i] + V[j]) / 2.0
                m /= np.linalg.norm(m)
                cache[k] = len(new_verts)
                new_verts.append(m.tolist())
            return cache[k]

        newF = []
        for tri in F:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            newF += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        V = np.array(new_verts, dtype=np.float64)
        F = np.array(newF, dtype=np.int64)

    V = V * radius
    return V.astype(np.float32), F


def make_box(size: float = 1.0):
    """单位立方体（12 三角形，闭合流形）。"""
    s = size / 2.0
    V = np.array([
        [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
        [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s],
    ], dtype=np.float32)
    F = np.array([
        [0, 2, 1], [0, 3, 2],   # 前/后
        [4, 5, 6], [4, 6, 7],   # 后
        [0, 1, 5], [0, 5, 4],   # 底
        [2, 3, 7], [2, 7, 6],   # 顶
        [1, 2, 6], [1, 6, 5],   # 右
        [3, 0, 4], [3, 4, 7],   # 左
    ], dtype=np.int64)
    return V, F


def make_urchin(radius: float = 1.0, n_spikes: int = 60, spike_len: float = 0.4,
                n_lat: int = 16, n_lon: int = 32):
    """海胆球：球体 + 随机方向的锥形刺。仅作可视化/碰撞占位，非严格水密。"""
    V, F = make_sphere(radius, n_lat, n_lon)
    V = list(V)
    F = list(F)
    rng = np.random.default_rng(7)
    for _ in range(n_spikes):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        tip = d * (radius + spike_len)
        # 在球面上选一个基环中心（刺的底心，落在球面上）
        base = d * radius
        # 用三角锥把刺接到球面：基环取 6 个点，底心为 base
        e1 = _perp(d)
        e2 = np.cross(d, e1)
        r = 0.08 * radius
        ring = [base + r * (np.cos(a) * e1 + np.sin(a) * e2) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
        start = len(V)
        V.append(tip)
        for p in ring:
            V.append(p)
        center = len(V)
        V.append(base)
        # 锥面 + 底面
        m = len(ring)
        for k in range(m):
            F.append([start, start + 1 + k, start + 1 + (k + 1) % m])
            F.append([start + 1 + k, start + 1 + (k + 1) % m, center])
    return np.array(V, dtype=np.float32), np.array(F, dtype=np.int64)


def _perp(v):
    a = np.array([1.0, 0.0, 0.0])
    if abs(v @ a) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    e = np.cross(v, a)
    return e / np.linalg.norm(e)


# --------------------------------------------------------------------------- #
# 茶壶（碰撞模型）
# --------------------------------------------------------------------------- #
def _orient_outward(V, F):
    """按有符号体积把闭合网格调整为外法线朝向。"""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    vol = (V[F[:, 0]] * np.cross(V[F[:, 1]], V[F[:, 2]])).sum(1).sum() / 6.0
    if vol < 0.0:
        F = F[:, [0, 2, 1]]
    return V, F


def _revolve(profile, n_theta, closed=True):
    """绕 z 轴旋转 2D 剖面 ``profile``（(P,2) 的 (r,z) 点列，r>=0）成表面网格。

    剖面按逆时针（实体在左侧）给出时，旋转出的三角面法线朝外。返回 (V, F)。
    ``closed=False`` 时仅连接相邻点（开放折线），不闭合首尾。
    """
    profile = np.asarray(profile, dtype=np.float64)
    r = profile[:, 0]
    z = profile[:, 1]
    P = len(r)
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    n = len(theta)

    V = np.zeros((P * n, 3))
    for j in range(n):
        ct, st = np.cos(theta[j]), np.sin(theta[j])
        V[j::n, 0] = r * ct
        V[j::n, 1] = r * st
        V[j::n, 2] = z

    segs = list(range(P - 1))
    if closed:
        segs.append(P - 1)
    F = []
    for i in segs:
        i1 = (i + 1) % P
        for j in range(n):
            j1 = (j + 1) % n
            v00 = i * n + j
            v10 = i1 * n + j
            v11 = i1 * n + j1
            v01 = i * n + j1
            F.append([v00, v11, v10])
            F.append([v00, v01, v11])
    return V, np.asarray(F, dtype=np.int64)


def _disk_fan(radius, z, n_theta, outward=-1.0):
    """生成中心在 (0,0,z)、半径 ``radius`` 的圆盘（三角扇）。outward=+1 法线 +z，-1 法线 -z。"""
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    center = np.array([[0.0, 0.0, z]])
    ring = np.stack([radius * np.cos(theta), radius * np.sin(theta), np.full(n_theta, z)], axis=1)
    V = np.concatenate([center, ring], axis=0)
    F = []
    for j in range(n_theta):
        j1 = (j + 1) % n_theta
        a = 1 + j
        b = 1 + j1
        if outward >= 0.0:
            F.append([0, a, b])
        else:
            F.append([0, b, a])
    return V, np.asarray(F, dtype=np.int64)


def _disk_fan_from_ring(center, ring, outward=-1.0):
    """用**已有**环顶点 ``ring``（索引数组）构造三角扇，避免重复顶点导致的开裂。

    ``ring`` 须按逆时针顺序（俯视 +z）。``outward=+1`` 法线 +z，``-1`` 法线 -z。
    """
    ring = np.asarray(ring, dtype=np.int64)
    n = ring.shape[0]
    F = []
    for j in range(n):
        j1 = (j + 1) % n
        if outward >= 0.0:
            F.append([center, ring[j], ring[j1]])
        else:
            F.append([center, ring[j1], ring[j]])
    return np.asarray(F, dtype=np.int64)


def _make_tube(p0, p1, r0, r1, n_theta=24):
    """实心截锥管（两端封口）。p0→p1 为轴，r0→r1 为两端半径。返回 (V, F)（法线朝外）。"""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    z = p1 - p0
    L = np.linalg.norm(z)
    z = z / L
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(z, ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    x = np.cross(z, ref)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)

    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    ring0 = np.array([p0 + r0 * (np.cos(t) * x + np.sin(t) * y) for t in theta])
    ring1 = np.array([p1 + r1 * (np.cos(t) * x + np.sin(t) * y) for t in theta])
    V = np.concatenate([[p0], [p1], ring0, ring1], axis=0)  # 0=p0, 1=p1, 2..=ring0, then ring1
    F = []
    for j in range(n_theta):
        j1 = (j + 1) % n_theta
        a0, b0 = 2 + j, 2 + j1              # ring0
        a1, b1 = 2 + n_theta + j, 2 + n_theta + j1  # ring1
        # 侧面
        F.append([a0, b0, b1])
        F.append([a0, b1, a1])
        # 两端封口
        F.append([0, b0, a0])              # p0 端
        F.append([1, a1, b1])              # p1 端
    return _orient_outward(V, np.asarray(F, dtype=np.int64))


def _make_torus(center, normal, R, r, n_theta=32, n_phi=12):
    """实心圆环（甜甜圈）。center 为中心，normal 为环面法线，R 环半径，r 管半径。"""
    center = np.asarray(center, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(normal, ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    x = np.cross(normal, ref)
    x /= np.linalg.norm(x)
    y = np.cross(normal, x)

    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    V = []
    for t in theta:
        cc = center + R * (np.cos(t) * x + np.sin(t) * y)
        for p in phi:
            V.append(cc + r * (np.cos(p) * (np.cos(t) * x + np.sin(t) * y) + np.sin(p) * normal))
    V = np.asarray(V, dtype=np.float64)
    F = []
    for i in range(n_theta):
        i1 = (i + 1) % n_theta
        for j in range(n_phi):
            j1 = (j + 1) % n_phi
            v00 = i * n_phi + j
            v10 = i1 * n_phi + j
            v11 = i1 * n_phi + j1
            v01 = i * n_phi + j1
            F.append([v00, v10, v11])
            F.append([v00, v11, v01])
    return _orient_outward(V, np.asarray(F, dtype=np.int64))


def make_teapot(R=1.0, wall=0.22, height=1.15, n_theta=64):
    """程序化生成茶壶碰撞模型（静态障碍物，供 SDF 碰撞使用）。

    结构（每部分均为水密闭合/带单一开口曲面，且**互不相交**，法线朝外）：
    - 壶身：绕 z 轴旋转体，含**外壁、内壁、有厚度的实体底部**，顶部**开口**（半径 r_in）。
      底部为实心底盘（厚度 = wall），因此从下方/内腔射线求交符号正确。
    - 壶嘴：实心截锥管，从上侧伸出（实心、封口，底端置于外壁之外，不与壶身自相交）。
    - 壶把：实心圆环，从对侧伸出（环面整体置于外壁之外，不与壶身自相交）。

    返回 (vertices, faces)，faces 为 int64。壶身内腔经顶部开口与外部连通，
    因此 SDF 符号满足：外部空气 d>0、内腔 d>0、实体壁 d<0、表面 d≈0。

    注意：本模型为「壶身 + 壶嘴 + 壶把」三个水密部分的并集（面向 SDF 碰撞），
    **不是**单一流形，不能直接送入 tetgen/fTetWild 做单个体积的四面体化。
    茶壶在演示中是静态碰撞体，只需 SDF（见 scripts/build_sdf.py），无需四面体化。
    """
    r_in = max(R - wall, 0.05)
    H = height
    t = wall                      # 底部厚度

    # 壶身侧壁：开放折线（逆时针，实体在左）旋转 → 外壁 + 壶口缘 + 内壁
    profile = [
        (R, 0.0),      # 外壁底
        (R, H),        # 外壁顶
        (r_in, H),     # 壶口内缘
        (r_in, t),     # 内壁底
    ]
    V_body, F_body = _revolve(profile, n_theta, closed=False)

    # 底盘 / 内底：复用旋转出的环顶点（焊接），保证壶身水密（无重复顶点开裂）。
    # _revolve 顶点排布为 profile_i * n_theta + angle_j。
    ring_outer_bottom = np.arange(n_theta)                      # profile 0：外壁底环
    ring_inner_bottom = 3 * n_theta + np.arange(n_theta)        # profile 3：内壁底环
    center_outer = V_body.shape[0]
    center_inner = V_body.shape[0] + 1
    V_body = np.concatenate([V_body, [[0.0, 0.0, 0.0], [0.0, 0.0, t]]], axis=0)
    F_ob = _disk_fan_from_ring(center_outer, ring_outer_bottom, outward=-1.0)  # 外底面（法线 -z）
    F_ib = _disk_fan_from_ring(center_inner, ring_inner_bottom, outward=+1.0)  # 内底面（法线 +z）
    F_body = np.concatenate([F_body, F_ob, F_ib], axis=0)

    parts_v = [V_body]
    parts_f = [F_body]

    def _attach(Vp, Fp):
        off = sum(v.shape[0] for v in parts_v)
        parts_v.append(np.asarray(Vp, dtype=np.float64))
        parts_f.append(np.asarray(Fp, dtype=np.int64) + off)

    # 壶嘴：从壶身外壁 (x>0) 斜向外下方伸出。底端完全置于外壁（r=R）**之外**，
    # 避免与壶身壁自相交（TetGen 0.8.4 会因 facet 自相交失败）。
    spout_in = np.array([R * 1.16, 0.0, H * 0.8])
    spout_out = np.array([R * 1.8, R * 0.5, H * 0.5])
    Vs, Fs = _make_tube(spout_in, spout_out, R * 0.14, R * 0.08, n_theta=24)
    _attach(Vs, Fs)

    # 壶把：圆环，从壶身对侧 (x<0) 伸出，环面整体置于外壁（r=R）**之外**。
    handle_R = R * 0.5
    handle_center = np.array([-R * 1.6, 0.0, H * 0.55])
    Vh, Fh = _make_torus(handle_center, np.array([0.0, 1.0, 0.0]),
                         handle_R, R * 0.07, n_theta=32, n_phi=12)
    _attach(Vh, Fh)

    V = np.concatenate(parts_v, axis=0).astype(np.float32)
    F = np.concatenate(parts_f, axis=0).astype(np.int64)
    return V, F
