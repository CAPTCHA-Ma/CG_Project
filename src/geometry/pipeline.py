"""端到端预处理：表面网格 → mesh_data.npz（角色一的交付物）。

mesh_data.npz 字段：
- vertices    : (N, 3)  float64 四面体网格顶点
- tets        : (M, 4)  int64   四面体索引（已定向，det(D_m) > 0）
- Dm_inv      : (M,3,3) float64 静息形状矩阵逆
- W           : (M,)    float64 静息体积
- colors      : (N,)    int32   顶点颜色组编号
- batches     : object  list[np.ndarray]  每个颜色组的顶点索引（并行批次）
- num_colors  : int             颜色组数量
- surface_V   : (Ns,3) float64 四面体网格的实际边界表面顶点（= vertices[surface_indices]）
- surface_F   : (Ms,3) int64   边界三角面（**局部**表面索引，索引 surface_V）
- surface_indices : (Ns,) int64 表面顶点对应的物理（四面体网格）顶点编号
- surface_faces   : (Ms,3) int64 边界三角面（**全局**物理顶点索引，索引 vertices）
- boundary_mask   : (N,)  bool  表面顶点标记
- (可选) sdf_origin/sdf_cell/sdf_data : 障碍物 SDF 场

边界索引约定：``surface_faces = surface_indices[surface_F]``。
"""

from __future__ import annotations

import numpy as np

from .io_mesh import load_surface_mesh
from .rest_state import compute_rest_state
from .graph_coloring import greedy_coloring, verify_coloring
from .tetrahedralize import tetrahedralize, extract_boundary_surface
from .sdf import build_sdf


def preprocess(surface_path: str, out_npz: str, backend: str = "auto",
               sdf_resolution: int = 64, sdf_padding: float = 0.15, **kwargs) -> dict:
    """读取表面网格，完成四面体化 / 静息量 / 图着色 / 边界提取 / SDF，写出 mesh_data.npz。"""
    V, F = load_surface_mesh(surface_path)
    print(f"[preprocess] 表面网格：{V.shape[0]} 顶点, {F.shape[0]} 三角形")

    Vt, T = tetrahedralize(V, F, backend=backend, **kwargs)
    print(f"[preprocess] 四面体网格：{Vt.shape[0]} 顶点, {T.shape[0]} 四面体")

    Dm_inv, W, T = compute_rest_state(Vt, T)
    colors, batches = greedy_coloring(T, Vt.shape[0])
    ok, n_color = verify_coloring(T, colors)
    print(f"[preprocess] 图着色：{n_color} 个颜色批次，校验 {'通过' if ok else '失败'}")
    assert ok, "图着色校验失败！"

    boundary = extract_boundary_surface(Vt, T)
    print(f"[preprocess] 边界表面：{boundary['surface_V'].shape[0]} 顶点, "
          f"{boundary['surface_F'].shape[0]} 三角面")

    out = dict(
        vertices=Vt, tets=T, Dm_inv=Dm_inv, W=W,
        colors=colors, batches=np.empty(len(batches), dtype=object),
        num_colors=n_color,
        surface_V=boundary["surface_V"],
        surface_F=boundary["surface_F"],
        surface_indices=boundary["surface_indices"],
        surface_faces=boundary["surface_faces"],
        boundary_mask=boundary["boundary_mask"],
    )
    for i, b in enumerate(batches):
        out["batches"][i] = b

    # 可选：把表面网格也做成 SDF 场（用于碰撞/内外判定）
    if sdf_resolution and sdf_resolution > 0:
        sdf = build_sdf(V, F, resolution=sdf_resolution, padding=sdf_padding)
        out["sdf_origin"] = sdf.origin
        out["sdf_cell"] = np.array(sdf.cell)
        out["sdf_data"] = sdf.data
        print(f"[preprocess] SDF 场：分辨率 {sdf.shape}，cell={sdf.cell:.4g}")

    np.savez_compressed(out_npz, **out)
    print(f"[preprocess] 已写出 {out_npz}")
    return out


def load_mesh_data(npz_path: str) -> dict:
    z = np.load(npz_path, allow_pickle=True)
    data = {k: z[k] for k in z.files}
    data["batches"] = list(data["batches"]) if "batches" in data else None
    return data
