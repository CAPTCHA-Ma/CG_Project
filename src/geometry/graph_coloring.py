"""贪心顶点图着色：生成 VBD GPU 并行所需的颜色批次。

规则：同一四面体内的任意两个顶点视为相邻（即共用一条四面体边）。
着色目标：同一颜色组内的顶点两两互不共四面体，因此可在 GPU 上
按颜色批次并行更新而互不冲突（无并发写冲突）——这是 VBD 的核心前提。

输出：
- colors:  (N,)  int32  每个顶点的颜色组编号
- batches: list[np.ndarray]  第 c 个元素为颜色组 c 的顶点索引数组
"""

from __future__ import annotations

import numpy as np

# 四面体 (i0,i1,i2,i3) 的 6 条无向边
_TET_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=np.int64)


def greedy_coloring(tets, num_vertices=None, order: str = "degree_desc"):
    """贪心顶点着色（Welsh–Powell 变体：按度降序着色，颜色数接近最优）。

    参数
    ----
    tets         : (M, 4) 四面体索引
    num_vertices : 顶点总数；默认取 tets 最大索引 + 1
    order        : "degree_desc" | "natural" | "random"
    """
    T = np.asarray(tets, dtype=np.int64)
    n = int(num_vertices) if num_vertices is not None else int(T.max()) + 1

    # 提取全部 6 条边并去重
    E = T[:, _TET_EDGES].reshape(-1, 2)
    E = np.sort(E, axis=1)
    E = np.unique(E, axis=0)

    # 邻接表
    adj: dict[int, set[int]] = {v: set() for v in range(n)}
    for a, b in E:
        adj[a].add(b)
        adj[b].add(a)

    if order == "degree_desc":
        seq = sorted(range(n), key=lambda v: len(adj[v]), reverse=True)
    elif order == "natural":
        seq = list(range(n))
    elif order == "random":
        seq = np.random.default_rng(0).permutation(n).tolist()
    else:
        raise ValueError(f"未知着色顺序：{order}")

    color = np.full(n, -1, dtype=np.int32)
    for v in seq:
        used: set[int] = set()
        for u in adj[v]:
            c = color[u]
            if c >= 0:
                used.add(c)
        c = 0
        while c in used:
            c += 1
        color[v] = c

    num_colors = int(color.max()) + 1
    batches = [np.nonzero(color == c)[0] for c in range(num_colors)]
    return color, batches


def verify_coloring(tets, colors):
    """校验着色正确性：同一四面体内不存在颜色相同的两个顶点。"""
    T = np.asarray(tets, dtype=np.int64)
    colors = np.asarray(colors, dtype=np.int64)
    per_tet = colors[T]                       # (M, 4)
    n_unique = (np.sort(per_tet, axis=1)[:, 1:] != np.sort(per_tet, axis=1)[:, :-1]).sum(axis=1) + 1
    ok = bool((n_unique == 4).all())
    return ok, int(colors.max()) + 1
