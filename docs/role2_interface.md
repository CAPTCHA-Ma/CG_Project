# VBD 四面体弹性求解器

这是角色 2 交付的 Python / NumPy CPU 实现。`VBD_Solver.step()` 接收一个时间步开始时的位置和速度，执行若干轮顶点块下降，返回新的位置和速度数组。支持四面体软体、重力、逐顶点外力、固定点、Rayleigh 阻尼、局部矩阵正定修正及四面体翻转保护。

## 运行测试

使用 Python 3.9 或更新版本，并安装 NumPy。进入本目录后运行：

```powershell
python -B -m unittest discover -s tests -p test_vbd_solver.py -v
```

测试涵盖五种变形状态下每个四面体顶点的梯度和 Hessian 块、刚性变换、自由落体、带固定点和阻尼的回弹、翻转保护，以及同色批次的碰撞回调和矩阵正定修正。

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

实现按颜色在 CPU 上批量计算。茶壶 SDF、软体之间的接触、GPU 移植和实时帧率需要在小组项目中联调验证。

- [Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/vbd/vbd-siggraph2024.pdf)
- [Stable Neo-Hookean Flesh Simulation](https://www.tkim.graphics/NEO/StableNeoHookean2018.pdf)
