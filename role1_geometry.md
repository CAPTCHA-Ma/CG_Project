# 角色一：几何预处理与并行拓扑组

负责把静态美术模型转成物理引擎可计算的数据结构。产出两个交付接口：

1. **`mesh_data.npz`** —— 四面体网格 + 静息量 + 并行图着色批次
2. **`query_sdf(x)` 模块** —— 障碍物 3D SDF 的常数时间三线性插值查询

## 依赖与运行

```bash
pip install -r requirements.txt

# 预处理一个表面网格 → mesh_data.npz（后端 auto 自动探测 tetgen/fTetWild/pygalmesh/delaunay）
python scripts/preprocess.py --input assets/raw/teapot.obj \
    --output assets/processed/teapot_mesh_data.npz --backend auto --sdf-resolution 64
```

## 交付接口 1：mesh_data.npz

| 字段 | 形状 | 含义 |
|---|---|---|
| `vertices` | (N, 3) float64 | 四面体网格顶点 |
| `tets` | (M, 4) int64 | 四面体索引（已定向，`det(D_m) > 0`） |
| `Dm_inv` | (M, 3, 3) float64 | 静息形状矩阵逆 `D_m^{-1}` |
| `W` | (M,) float64 | 静息体积 |
| `colors` | (N,) int32 | 顶点颜色组编号 |
| `batches` | list[array] | 每个颜色组的顶点索引（GPU 并行批次） |
| `num_colors` | int | 颜色组数量 |
| `surface_V` / `surface_F` | — | 原始表面网格（导出参考） |
| `sdf_origin` / `sdf_cell` / `sdf_data` | — | 障碍物 SDF 体素场 |

约定：`D_m = [x1-x0 | x2-x0 | x3-x0]`（列向量为三条共点边），`W = det(D_m)/6`。

## 交付接口 2：query_sdf(x)

```python
from src.geometry.sdf import SDF

sdf = SDF.from_npz("assets/processed/teapot_sdf.npz")
d, grad = sdf.query_sdf(x)     # x: (3,) 或 (N,3) → d 有符号距离（内负外正），grad 梯度(≈外法线)
n = sdf.query_sdf_normal(x)    # 单位外法线
```

`query_sdf(x)` 为 O(1) 三线性插值，梯度为解析梯度，已用有限差分单测校验。

## 模块结构

| 文件 | 职责 |
|---|---|
| `src/geometry/io_mesh.py` | .obj / .ply / .off / .stl 读写（纯 numpy） |
| `src/geometry/tetrahedralize.py` | 四面体化：tetgen（默认，Windows wheel）/ fTetWild / pygalmesh / Delaunay 回退 |
| `src/geometry/rest_state.py` | `D_m^{-1}` 与 `W`，含负定向翻转与退化保护 |
| `src/geometry/graph_coloring.py` | 贪心顶点图着色（Welsh–Powell）+ 校验 |
| `src/geometry/sdf.py` | SDF 体素化 + `query_sdf` |
| `src/geometry/pipeline.py` | 端到端 `preprocess()` → mesh_data.npz |
| `src/geometry/test_meshes.py` | 程序生成 icosphere / box / urchin |
| `tests/test_geometry.py` | 8 个单测（有限差分梯度/Hessian、着色、SDF） |

## 单元测试

```bash
python -m pytest tests/test_geometry.py -v
```

## 说明

- 四面体化主后端为 **tetgen**（`pip install tetgen`，Windows 预编译 wheel，无需 C++ 编译器）；
  若需更高质量/复刻论文，可另装 fTetWild 或 pygalmesh，`--backend auto` 会自动探测。
- 大文件产物（`assets/processed/*.npz`、`outputs/*`）默认被 `.gitignore` 忽略，
  提交代码即可，`mesh_data.npz` 由 `preprocess.py` 按模型生成。
