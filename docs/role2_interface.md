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

创建求解器时加 `backend="cuda"`。CUDA 默认用 `float32`，也可设 `cuda_dtype="float64"` 做数值核对。不传后端时仍使用 NumPy。显式请求 CUDA 时初始化失败会报告错误。

```python
import cupy as cp
from src.solver import VBD_Solver

# rest_positions 和 tets 来自几何预处理。
solver = VBD_Solver(rest_positions, tets, mu=1e4, lambda_=5e4,
                    density=1000, damping=0.005, backend="cuda")
x = cp.asarray(rest_positions, dtype=cp.float32)
v = cp.zeros_like(x)
x, v = solver.step(x, v, 1 / 120, iterations=8)
# 持续用 x、v 推进物理。每次需要更新 Polyscope 时再取回显示数据。
display_positions = cp.asnumpy(x)
```

如果能提供表面顶点到求解器顶点的映射，可在 GPU 上取 `x[surface_indices_gpu]`，只回传表面坐标。CUDA 的每个颜色批次只启动一个局部求解内核。每个线程累加自己的相邻四面体，求解局部 `3×3` 方程并更新该顶点，下一颜色读取更新结果。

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

`dm_inv`、`volumes` 和 `color_groups` 省略时由求解器计算，方便独立测试。队友的 `.npz` 就绪后，在读取时将键名映射到上述参数。若数据里的 `colors` 是 `(N,)` 的逐顶点颜色编号，可用 `[np.flatnonzero(colors == c) for c in np.unique(colors)]` 转为颜色组。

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

角色 3 的碰撞模块通过 `contact_batch` 接入。每轮迭代的每个颜色批次调用一次，回调收到当前坐标、批次中的自由顶点索引、批次累加器、步首坐标和时间步长。把累加器作为角色 3 API 的 `solver` 参数，它提供 `add_force_hessian(i, force, hessian)`。这里传入的是**广义力** `force = -∂E/∂x`，求解器负责转换符号。一次回调可以叠加多个接触贡献，顶点编号必须属于当前批次。

当角色 3 的模块也在工作树内时，可以这样接入他们的平面碰撞：

```python
from src.collision.collision import add_plane_collision

def apply_contacts(x, vertices, accumulator, x_previous, dt):
    add_plane_collision(x, vertices, accumulator, plane_y=0.0, k=100_000.0)

x, v = solver.step(x, v, 1 / 120, contact_batch=apply_contacts)
```

求解器也保留逐顶点的 `collision(i, x, x_previous, dt)` 回调，它返回 `(g_c, H_c)`，尺寸为 `(3,)` 和 `(3, 3)`。这个接口采用**能量梯度** `g_c` 的符号，无接触时返回零。两种接口的贡献会叠加，每个接触通过一种接口提交即可。同色批次的所有调用读取同一个位置视图。位置视图和累加器只在当前回调期间使用。

CUDA 后端可继续调用这两个 CPU 回调，便于先联调现有的角色 3 代码。每个颜色批次会为 CPU 回调读回坐标、再上传碰撞量，场景变大后应使用 `device_contact(x, vertices, x_previous, dt)`。它在 GPU 上按批次返回 `(B, 3)` **广义力**和 `(B, 3, 3)` Hessian，二者都是 CuPy 数组，行序与 `vertices` 一致。对传入的坐标和索引只读。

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

独立测试时也可为法线指向正 Y 的平面提供逐顶点回调。穿透时的惩罚能量为 `k * y**2 / 2`。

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

当前 CUDA 计时范围是角色 2 求解器。角色 3 的茶壶 SDF 和多体碰撞，以及角色 4 的 Polyscope 绘制，需要接入最终场景后一起测量帧率。

- [Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/vbd/vbd-siggraph2024.pdf)
- [Stable Neo-Hookean Flesh Simulation](https://www.tkim.graphics/NEO/StableNeoHookean2018.pdf)
