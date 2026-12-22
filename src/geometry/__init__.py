"""几何预处理与并行拓扑组（角色一）。

对外暴露的稳定接口：

- ``io_mesh``      : 极简 .obj / .ply / .off / .stl 读写
- ``rest_state``   : 四面体静息形状矩阵逆 D_m^{-1} 与静息体积 W
- ``graph_coloring``: 贪心顶点图着色，输出并行批次索引
- ``sdf``          : 3D SDF 体素化 + O(1) 三线性插值查询 query_sdf(x)
- ``tetrahedralize``: 四面体网格化（fTetWild / tetgen / pygalmesh / Delaunay 回退）
- ``pipeline``     : 端到端预处理，产出 mesh_data.npz
"""

from .io_mesh import load_surface_mesh, save_obj
from .rest_state import compute_rest_state, DegenerateTetrahedraError, degenerate_tet_indices
from .graph_coloring import greedy_coloring, verify_coloring
from .sdf import SDF, build_sdf
from .tetrahedralize import tetrahedralize, extract_boundary_surface
from .pipeline import preprocess

__all__ = [
    "load_surface_mesh",
    "save_obj",
    "compute_rest_state",
    "DegenerateTetrahedraError",
    "degenerate_tet_indices",
    "greedy_coloring",
    "verify_coloring",
    "SDF",
    "build_sdf",
    "tetrahedralize",
    "extract_boundary_surface",
    "preprocess",
]
