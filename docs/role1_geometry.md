# 几何预处理与并行拓扑

负责把静态美术模型转成物理引擎可计算的数据结构。产出两个交付接口：

1. **`mesh_data.npz`** —— 四面体网格 + 静息量 + 并行图着色批次
2. **`query_sdf(x)` 模块** —— 障碍物 3D SDF 的常数时间三线性插值查询

## 依赖与运行

```bash
pip install -r requirements.txt

# 软体（球等）：四面体化 + 静息量 + 图着色 + 边界 + SDF → mesh_data.npz
# （后端 auto 自动探测 tetgen/fTetWild/pygalmesh/delaunay）
python scripts/preprocess.py --input assets/raw/_demo_icosphere.obj \
    --output assets/processed/icosphere_mesh_data.npz --backend auto --sdf-resolution 64

# 静态碰撞体（茶壶等）：只生成 3D SDF 碰撞场 → teapot_sdf.npz（无需四面体化）
# 使用仓库内的正式茶壶模型
python scripts/build_sdf.py --input assets/raw/teapot.obj \
    --output assets/processed/teapot_sdf.npz --resolution 64
```

## 交付接口 1：mesh_data.npz

| 字段 | 形状 / 类型 | 含义 |
|---|---|---|
| `vertices` | (N, 3) float64 | 四面体网格顶点（物理顶点，全局索引 `0..N-1`） |
| `tets` | (M, 4) int64 | 四面体索引（已定向，`det(D_m) > 0`） |
| `Dm_inv` | (M, 3, 3) float64 | 静息形状矩阵逆 `D_m^{-1}` |
| `W` | (M,) float64 | 静息体积 |
| `colors` | (N,) int32 | 顶点颜色组编号 |
| `batches` | list[array] | 每个颜色组的顶点索引（GPU 并行批次） |
| `num_colors` | int | 颜色组数量 |
| `surface_V` | (Ns, 3) float64 | 四面体网格实际边界表面的顶点坐标，`= vertices[surface_indices]` |
| `surface_F` | (Ms, 3) int64 | 边界三角面，**局部表面索引**（`0..Ns-1`，索引 `surface_V`） |
| `surface_indices` | (Ns,) int64 | 表面顶点对应的物理（四面体网格）顶点编号（升序，索引 `vertices`） |
| `surface_faces` | (Ms, 3) int64 | 边界三角面，**全局物理顶点索引**（`0..N-1`，直接索引 `vertices`） |
| `boundary_mask` | (N,) bool | 表面顶点标记（`True` 表示该物理顶点在边界上，共 `Ns` 个） |
| `sdf_origin` / `sdf_cell` / `sdf_data` | (3,) / 标量 / (nx,ny,nz) float64 | 障碍物 SDF 体素场（可选） |

**边界索引映射（碰撞组 / 渲染组接入约定）**：

```
surface_V     = vertices[surface_indices]          # 局部表面顶点坐标
surface_faces = surface_indices[surface_F]         # 局部面索引 → 物理顶点索引
boundary_mask[surface_indices] = True
```

- `surface_F` 与 `surface_V` 配合使用：三角形顶点为 `surface_V[surface_F]`，
  适合渲染组直接上传局部表面网格。
- `surface_faces` 与 `vertices` 配合使用：三角形顶点为 `vertices[surface_faces]`
  （等价于 `surface_V[surface_F]`），适合碰撞组/物理求解器按全局物理顶点索引访问。
- 边界面法线朝外（相对四面体实体），可用于碰撞/渲染朝向判断。

约定：`D_m = [x1-x0 | x2-x0 | x3-x0]`（列向量为三条共点边），`W = det(D_m)/6`。

退化保护：`compute_rest_state` 在导出前按网格尺度检测退化四面体
（`|det(D_m)| <= 1e-12 * scale^3`，`scale` 为被引用顶点的包围盒对角线），
发现时抛出 `DegenerateTetrahedraError`（`ValueError` 子类，`.indices` 为单元索引），
不会写出含退化单元的 `mesh_data.npz`；有效单元会校验 `D_m @ D_m^{-1} ≈ I`。

## 交付接口 2：query_sdf(x)

```python
from src.geometry.sdf import SDF

sdf = SDF.from_npz("assets/processed/teapot_sdf.npz")
d, grad = sdf.query_sdf(x)     # x: (3,) 或 (N,3) → d 有符号距离（内负外正），grad 梯度(≈外法线)
n = sdf.query_sdf_normal(x)    # 单位外法线
```

`query_sdf(x)` 为 O(1) 三线性插值，梯度为解析梯度，已用有限差分单测校验。

- **符号判定**：默认的 `nearest_normal` 适用于相邻面共享顶点索引、法线一致朝外的闭合网格。
  最近点在面内时使用面法线，在棱上时合计相邻面的单位法线，在顶点处按相邻面的内角加权。
  对面朝向不一致的闭合网格，可在 `scripts/build_sdf.py` 中指定 `--sign-method raycast`。
- **最近三角形搜索**：体素化时点到表面的距离为真实最近距离。大网格用三角形 AABB
  层次包围盒（BVH）分支定界：按点到 AABB 的距离下界剪枝、优先搜索较近子节点，只对
  可能成为最近者的三角形精确计算，保证全局最近（与三角形大小是否均匀无关）；
  小网格直接全量计算。
- **网格外查询规则**：数据定义域为 `[sdf_origin, sdf_origin + (shape-1)*sdf_cell]`。
  域外坐标夹紧到边界：距离取边界插值（沿越界轴常数延拓），梯度为夹紧延拓场的解析
  梯度（被夹紧轴分量为 0，其余轴为边界插值导数），与有限差分一致；
  `query_sdf_normal` 在零梯度处返回零向量。
- **单测**：`tests/test_geometry.py` 含三角形尺寸不均的最近距离回归测试，以及网格外
  查询距离/梯度一致性回归测试。

## 模块结构

| 文件 | 职责 |
|---|---|
| `src/geometry/io_mesh.py` | .obj / .ply / .off / .stl 读写（纯 numpy） |
| `src/geometry/tetrahedralize.py` | 四面体化：tetgen（默认，Windows wheel）/ fTetWild / pygalmesh / Delaunay 回退 |
| `src/geometry/rest_state.py` | `D_m^{-1}` 与 `W`，含负定向翻转与退化保护 |
| `src/geometry/graph_coloring.py` | 贪心顶点图着色（Welsh–Powell）+ 校验 |
| `src/geometry/sdf.py` | SDF 体素化 + `query_sdf` |
| `src/geometry/pipeline.py` | 端到端 `preprocess()` → mesh_data.npz（软体用） |
| `src/geometry/test_meshes.py` | 程序生成 icosphere / box / sphere / urchin / teapot |
| `scripts/preprocess.py` | 软体预处理命令行入口（四面体化 → mesh_data.npz） |
| `scripts/build_sdf.py` | 静态碰撞体 SDF 命令行入口（体素化 → *_sdf.npz，无需四面体化） |
| `tests/test_geometry.py` | 单元测试（静息量 / 退化检测 / 着色 / SDF / 边界 / 茶壶碰撞 / 后端检测 / 编码回归） |

## 单元测试

```bash
python -m pytest tests/test_geometry.py -v
```

## 说明

- 四面体化主后端为 **tetgen**（`pip install tetgen`，Windows 预编译 wheel，无需 C++ 编译器）；
  若需更高质量/复刻论文，可另装 fTetWild 或 pygalmesh，`--backend auto` 会自动探测。
- **茶壶是静态碰撞体**（透明玻璃材质），只需 SDF 碰撞场，**不需要四面体化**：
  用 `scripts/build_sdf.py --input assets/raw/teapot.obj` 生成距离场，再用 `SDF.from_npz` 读取。
  独立演示可运行 `python scripts/build_sdf.py --demo teapot --output assets/processed/demo_sdf.npz`。简化茶壶仅在内存中生成，不写入 OBJ。
  [主镜头](role4_integrated.md)使用 `scripts.prepare_teapot` 同步转换模型坐标和尺度，生成包含渲染表面与 SDF 的专用文件。
- 大文件产物（`assets/processed/*.npz`、`outputs/*`）默认被 `.gitignore` 忽略，
  提交代码即可，`mesh_data.npz` 由 `preprocess.py` 按模型生成。
