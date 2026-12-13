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
