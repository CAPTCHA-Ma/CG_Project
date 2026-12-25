# VBD 四面体弹性求解器

`VBD_Solver` 支持 NVIDIA CUDA 和 NumPy 两种后端。每次调用 `step()` 推进一个时间步，返回新位置和速度。两个后端都支持四面体软体、重力、逐顶点外力、固定点、Rayleigh 阻尼、局部矩阵正定修正及四面体翻转保护。

## 在实时 Demo 中启用 CUDA

在已安装 NVIDIA 驱动的机器上，用 Python 3.10 或更新版本执行：

```powershell
python -m pip install -r requirements-cuda.txt
python -B -m unittest discover -s tests -p "test_vbd*.py" -v
python -B -m scripts.benchmark_vbd
```

依赖文件包含 CUDA 12.9 运行库和 NVRTC。首次创建求解器时会现场编译 `src/solver/vbd_kernels.cu`，后续启动可使用 CuPy 缓存。安装方式参见 [CuPy 文档](https://docs.cupy.dev/en/stable/install.html)。

Windows 上请将 CUDA 的 Python 虚拟环境放在纯英文路径下。仓库可继续放在中文目录。如果虚拟环境本身位于中文目录，NVRTC 可能无法读取 CuPy 的头文件。仓库根目录下可直接使用以下命令：

```powershell
$vbdEnv = Join-Path $env:LOCALAPPDATA 'CGProject-VBD-CUDA'
python -m venv $vbdEnv
$vbdPython = Join-Path $vbdEnv 'Scripts\python.exe'
& $vbdPython -m pip install -r requirements-cuda.txt
& $vbdPython -B -m unittest discover -s tests -p "test_vbd*.py" -v
```

## 从角色 1 的预处理结果启动

在包含几何模块和求解器的工作目录里，使用同一个 Python 环境安装依赖并生成示例球。此处只需要软球的四面体网格，可关闭球体自身的 SDF 生成。

```powershell
python -m pip install -r requirements.txt -r requirements-cuda.txt
python scripts/preprocess.py --input assets/raw/_demo_icosphere.obj --output assets/processed/icosphere_mesh_data.npz --backend tetgen --sdf-resolution 0
```

`VBD_Solver.from_mesh_data` 接受打开的 NPZ 文件或 `preprocess()` 返回的字典。它读取物理顶点 `vertices`、定向后的 `tets`、静息逆矩阵 `Dm_inv`、体积 `W` 和逐顶点颜色 `colors`。按编号递增重建颜色批次，与几何模块导出的 `batches` 顺序一致，读取时可保持 `allow_pickle=False`。

创建求解器时加 `backend="cuda"`。CUDA 默认用 `float32`，也可设 `cuda_dtype="float64"` 做数值核对。不传后端时仍使用 NumPy。显式请求 CUDA 时初始化失败会报告错误。

```python
import cupy as cp
import numpy as np
from src.solver import VBD_Solver

with np.load("assets/processed/icosphere_mesh_data.npz", allow_pickle=False) as mesh:
    solver = VBD_Solver.from_mesh_data(mesh, mu=1e4, lambda_=5e4, density=1000,
                                       damping=0.005, backend="cuda")
    x = cp.asarray(mesh["vertices"], dtype=cp.float32)
    surface_indices = cp.asarray(mesh["surface_indices"])
    faces = mesh["surface_F"]
v = cp.zeros_like(x)
x, v = solver.step(x, v, 1 / 120, iterations=8)
# 将 display_positions 和 faces 配对交给预览器。
display_positions = cp.asnumpy(x[surface_indices])
```

求解和外力都使用全局物理顶点编号。表面局部编号 `i` 对应的物理顶点为 `surface_indices[i]`。渲染时选用 `x[surface_indices]` 搭配 `surface_F`，或完整的 `x` 搭配 `surface_faces`。数据读入时保留原始比例和坐标轴，示例按米、千克、秒和 Y 轴向上配置。

CUDA 的每个颜色批次只启动一个局部求解内核。每个线程累加自己的相邻四面体，求解局部 `3×3` 方程并更新该顶点，下一颜色读取更新结果。

`elastic_energy(x)` 是诊断接口，传入 GPU 数组时会将位置读回 CPU，因此建议在调试或离线记录时调用。

CPU 测试只依赖 NumPy。CUDA 测试会实际运行两种精度，对照 CPU 结果，也覆盖翻转保护、现有碰撞接口、设备端批量碰撞和非正定接触矩阵。无可用 CUDA 设备时，GPU 测试会标记跳过。性能脚本比较预热后的求解步耗时，可单独查看位置回传开销。

## 网格和状态接口

| 参数 | 约定 |
| --- | --- |
| `rest_positions` | `(N, 3)` 静息顶点坐标。当前 `positions`、`velocities` 和 `external_forces` 均使用相同顶点顺序。 |
| `tets` | `(M, 4)` 的零基整数顶点索引。同一个四面体的局部点序在各份数据中必须一致。 |
| `dm_inv` | 可选 `(M, 3, 3)`。`Dm` 的三列依次是 `x1-x0`、`x2-x0`、`x3-x0`。 |
| `volumes` | 可选 `(M,)`，静息体积为 `abs(det(Dm)) / 6`。 |
| `color_groups` | 可选列表，每项是一组零基顶点索引，所有顶点恰好出现一次，同一四面体的四个顶点分属不同组。 |
| `masses` | 可选 `(N,)` 的正质量数组。省略时按 `density × volume / 4` 将每个四面体的质量均分到其顶点。 |
| `fixed_vertices` | 可选固定点索引序列。每步保留这些点的传入位置，并令其输出速度为零。 |

手动创建网格时可直接调用构造函数。省略的 `dm_inv`、`volumes` 和 `color_groups` 由求解器计算。

```python
import numpy as np
from src.solver import VBD_Solver

rest = np.vstack((np.zeros(3), np.eye(3)))
tets = np.array([[0, 1, 2, 3]])
solver = VBD_Solver(rest, tets, mu=1000, lambda_=5000, density=1000, damping=0.01)
x, v = rest.copy(), np.zeros_like(rest)
x, v = solver.step(x, v, 1 / 120, iterations=10)
```

`dt` 以秒为单位。默认重力为 `(0, -9.81, 0)`，可通过 `gravity` 配合场景坐标轴调整。`external_forces` 传力，求解器按质量换算为加速度。每次调用之后，将返回的 `x` 交给预览器或表面网格导出器。

## 碰撞回调接口

角色 3 的 `make_device_contact` 返回 GPU 批量回调，通过 `device_contact` 传给求解器。以下示例需要工作目录中包含对应的碰撞模块，并沿用“从角色 1 的预处理结果启动”中的 CUDA 求解器、位置和速度。

```python
from src.collision.collision import make_device_contact

contact = make_device_contact(
    plane_y=0.0, k_plane=1800.0, plane_friction_mu=0.32, plane_eps_u=0.15,
)
x, v = solver.step(x, v, 1 / 120, device_contact=contact)
```

示例使用预览器地面刚度和摩擦参数。纯地面回调直接在 GPU 上计算力与 Hessian。地面摩擦默认关闭，使用独立的 `plane_friction_mu` 与 `plane_eps_u` 参数。

每轮迭代按颜色批次调用 `device_contact(x, vertices, x_previous, dt)`。它返回 `(B, 3)` **广义力**和 `(B, 3, 3)` 能量 Hessian，二者都是 CuPy 数组，行序与 `vertices` 一致。请只读传入的坐标和索引。下面是可独立使用的 GPU 平面碰撞示例。

```python
def cuda_plane(x, vertices, x_previous, dt):
    y = x[vertices, 1]
    force = cp.zeros((len(vertices), 3), dtype=x.dtype)
    hessian = cp.zeros((len(vertices), 3, 3), dtype=x.dtype)
    force[:, 1] = cp.maximum(-100_000.0 * y, 0.0)
    hessian[:, 1, 1] = 100_000.0 * (y < 0)
    return force, hessian

x, v = solver.step(x, v, 1 / 120, device_contact=cuda_plane)
```

CPU 碰撞模块有两种接入方式。CUDA 求解器也能使用这两种回调，每个颜色批次会读回坐标，再上传碰撞量。同一个接触只需提交一次，各接口的贡献会叠加。

- `contact_batch(x, vertices, accumulator, x_previous, dt)` 通过 `accumulator.add_force_hessian(i, force, hessian)` 累加当前批次内顶点的广义力 `force = -∂E/∂x` 和能量 Hessian。
- `collision(i, x, x_previous, dt)` 返回单个顶点的**能量梯度** `g_c` 和 Hessian，尺寸为 `(3,)` 和 `(3, 3)`。无接触时返回零。下面是法线指向正 Y 的平面示例。

```python
def plane_contact(i, positions, previous_positions, dt):
    y = positions[i, 1]
    g, H = np.zeros(3), np.zeros((3, 3))
    if y < 0:
        k = 100_000.0
        g[1] = k * y
        H[1, 1] = k
    return g, H
```

## 数值实现

材料采用 VBD 论文体积物体所用的无对数项 Stable Neo-Hookean。设 `J = det(F)`，能量密度写作 `mu / 2 * (||F||² - 3) - mu * (J - 1) + lambda_ / 2 * (J - 1)²`，其中 `lambda_` 是该表达式的体积项系数。单独移动一个顶点时，`F` 发生秩一变化，因此 `J` 对该顶点是仿射函数。求解器只构造每个顶点的精确 `3×3` Hessian 块。

每步使用惯性预测作为目标能量项，也优先以预测位置作为迭代初值。若预测位置触发翻转保护，迭代从步首位置开始。Rayleigh 刚度比例阻尼采用步首单元刚度的半正定近似，通过 `F - F_start` 计算变形增量，使整体平移不受阻尼影响。局部方程在求解前对称化并抬高过小的特征值。翻转保护另外限制位移，使初始高于 `min_j` 的四面体在更新中保持 `J ≥ min_j`，其余四面体的 `J` 不会因受保护的更新而下降。`min_j=None` 可关闭该保护，用于试验原论文的极端初始化场景。

## 多软体 CUDA 求解

从 `src.solver` 导入 `BatchedCudaSolver`，传入同一设备、相同精度的 CUDA 求解器列表。按同一顺序拼接位置、速度和可选外力。对物体 i，`starts[i]:starts[i+1]` 是它在全局状态中的顶点区间，四面体区间由 `tet_starts` 给出。求解时使用各自的材质与固定点，碰撞回调接收全局编号。各物体须共享阻尼、翻转阈值与正定修正阈值。

窗口选项、数值容限、GPU 场景耗时和显存实测见 [多软体求解与碰撞优化](role2_batch.md)。整步计时不含 Polyscope 绘制。

- [Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/vbd/vbd-siggraph2024.pdf)
- [Stable Neo-Hookean Flesh Simulation](https://www.tkim.graphics/NEO/StableNeoHookean2018.pdf)
