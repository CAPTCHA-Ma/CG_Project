# VBD 对比实验与性能评测

本文档记录围绕 Vertex Block Descent (VBD) 方法开展的七组对比实验与评测结果，涵盖求解器稳定性对比、极端初态几何恢复、变分能量下降与迭代收敛性、图着色并行度统计、CPU/CUDA 计算性能基准以及 216 颗触须球长序列仿真监测。

## 复现方法

**直接重绘 8 张图。** 在仓库根目录运行以下命令，只需 Python 标准库。绘图脚本读取 [report_data](report_data/) 和[多软体合批实测记录](role2_batch_results.csv)。可在本地浏览器打开 [charts_preview.html](report_data/charts_preview.html) 查看仓库中随附的原图。

```powershell
.\.venv\Scripts\python.exe -m scripts.plot_presentation_charts --out-dir outputs/charts
```

**重新运行实验 1–5。** 先按 [README](../README.md) 配置基础和 CUDA 环境。以下命令将新数据写入 `outputs/experiments`。图 6 右侧仍使用归档的 RTX 4060 Laptop 合批数据，复测方法见[多软体基准](role2_batch.md)。最后一条命令用于可选的同屏对比渲染，请将 Blender 路径替换为实际安装位置。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.exp_solver_comparison --out-dir outputs/experiments
& $py -m scripts.exp_scrambled_recovery --out-dir outputs/experiments
& $py -m scripts.exp_energy_and_coloring --out-dir outputs/experiments
& $py -m scripts.exp_cpu_vs_gpu --out-dir outputs/experiments
& $py -m scripts.plot_presentation_charts --data-dir outputs/experiments --quality-csv docs/report_data/quality.csv --comp900-csv docs/report_data/comparison_900.csv --out-dir outputs/experiments/charts
.\build\blender-4.5.9-windows-x64\blender.exe -b --factory-startup --python-exit-code 1 -P render\blender\render_vbd_comparisons.py -- build\report_renders --samples 16
```

**重新运行实验 6–7。** 按[触须球基线](role4_integrated.md)与[分区刚度实验](role4_stiffness.md#复测)生成三组缓存和第 900 帧的汇总表。将上方绘图命令的 `--quality-csv` 和 `--comp900-csv` 分别指向 `outputs/stiffness/full_flex/quality.csv` 和 `outputs/stiffness/comparison_900.csv`，即可使用新数据绘制图 7、8。

---

## 实验 1：求解器对比（VBD、Explicit Euler、XPBD）

* **脚本与数据**：`scripts/exp_solver_comparison.py`，输出 [exp1_stability_grid.csv](report_data/exp1_stability_grid.csv)、[exp1_solver_comparison.json](report_data/exp1_solver_comparison.json)
* **图表**：[fig1_stability_heatmap.svg](report_data/charts/fig1_stability_heatmap.svg)、[fig2_drop_comparison.svg](report_data/charts/fig2_drop_comparison.svg)
* **渲染对照**：`build/report_renders/solver_comparison/solver_comparison.mp4` 及关键帧 `still_0001.png`–`still_0090.png`

### 1.1 时间步长与刚度稳定性边界

测试网格为 80 四面体软球（半径 0.88 m，初始高度 2.0 m，地面刚度 $k=1800$，阻尼 $0.005$），仿真时长 0.65 s。扫描时间步长 $\Delta t \in \{1/20, 1/30, 1/60, 1/120, 1/240, 1/480\}\text{ s}$ 与五组 Stable Neo-Hookean 参数 $(\mu, \lambda) \in \{(35,140), (120,480), (480,1920), (2000,8000), (10000,40000)\}$，共 30 组工况。定义稳定为全程有限、无单元翻转（$\min J > 0$）且最小体积比 $V/V_0 \ge 0.65$；出现 $\min J \le 0$ 或 $V/V_0 < 0.65$ 记为退化；非有限值或 $|x| > 50$ 记为发散。

| 求解器 | 稳定工况数 | 发散工况数 | 退化工况数 | 边界表现 |
| --- | ---: | ---: | ---: | --- |
| Explicit Euler | 8 / 30 | 19 / 30 | 3 / 30 | $(\mu,\lambda)=(10000,40000)$ 时在 $\Delta t=1/480\text{ s}$ 仍发散 |
| XPBD ($c=0$, 5 iters) | 25 / 30 | 0 / 30 | 5 / 30 | $\Delta t=1/20\text{ s}$ 下最小体积比降至 $0.613$，$\min J=0.095$ |
| VBD (5 iters) | 30 / 30 | 0 / 30 | 0 / 30 | $\Delta t=1/20\text{ s}$、$(10000,40000)$ 下 $V/V_0=0.975$，$\min J=0.916$ |

### 1.2 大时间步长自由落体定量对比

测试网格为 320 四面体软球（163 顶点，半径 0.88 m，初始质心高度 2.6 m，$\mu=480, \lambda=1920$，地面刚度 $k=1800$），在 $\Delta t = 1/30\text{ s}$ 下运行 90 帧（3.0 s）。

| 求解器 | 是否发散 | 最小体积比 $V/V_0$ | 最小雅可比 $\min J$ | 最大翻转单元占比 | 首次回弹质心高度 | CPU 单步均值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Explicit Euler | 是（第 8 帧，0.27 s） | -2.0849 | -129.35 | 55.00% | — | 0.89 ms |
| XPBD ($c=10^{-3}$, 5 iters) | 否 | 0.6934 | -1.1085 | 11.25% | 0.847 m | 16.66 ms |
| XPBD ($c=0$, 5 iters) | 否 | 0.7007 | -1.1801 | 11.88% | 0.847 m | 16.56 ms |
| VBD (2 iters) | 否 | 0.6123 | 0.1018 | 0.00% | 0.963 m | 5.00 ms |
| VBD (5 iters) | 否 | 0.8860 | 0.5501 | 0.00% | 1.010 m | 10.44 ms |

在 $\Delta t = 1/30\text{ s}$ 与同等 5 轮迭代条件下，显式欧拉在触地前即发生数值发散；XPBD 即使将柔度设为 0，触地压缩阶段仍有 11.88% 的四面体发生翻转且体积损失约 30%；VBD 在 2 轮与 5 轮迭代下均保持零翻转，5 轮迭代时最小体积比为 0.886，回弹高度为 1.010 m，且 CPU 单步耗时低于 XPBD。

---

## 实验 2：极端初态几何恢复对比

* **脚本与数据**：`scripts/exp_scrambled_recovery.py`，输出 [exp2_scrambled_recovery.json](report_data/exp2_scrambled_recovery.json)
* **图表**：[fig3_scrambled_recovery.svg](report_data/charts/fig3_scrambled_recovery.svg)
* **渲染对照**：`build/report_renders/scrambled_recovery/sphere_noise/sphere_noise_recovery.mp4`、`tentacle_noise/tentacle_noise_recovery.mp4`

设置零重力、$\Delta t = 1/60\text{ s}$、$\mu = 480, \lambda = 1920$、每步 12 轮迭代、步间速度衰减系数 0.92，VBD 关闭翻转保护（`min_j=None`）以验证其在初始存在大量翻转单元时的恢复行为。设置三组初态：（1）320 四面体球所有顶点在 $[-R, R]^3$ 内均匀随机初始化；（2）320 四面体球所有顶点压扁至 $y=1.5 \pm 10^{-4}$ 平面；（3）80 基面一体触须球（1,045 顶点、1,280 四面体）所有顶点在 $[-R, R]^3$ 内随机初始化。形状误差采用 $SO(3)$ 刚体对齐（要求 $\det R = +1$，排除镜像翻转）后的均方根误差相对球半径的百分比（RMSE / $R$）。

| 初态与网格 | 求解器 | 初始翻转占比 | 初始 RMSE/$R$ | 终态翻转占比 | 终态体积比 $V/V_0$ | 终态 RMSE/$R$ | 翻转归零帧 / 误差 < 5% 帧 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 随机噪点球 (163V, 320T) | Explicit | 50.3% | 135.42% | 100.0%（发散） | — | — | 未恢复 |
| 随机噪点球 (163V, 320T) | XPBD ($c=0$) | 50.3% | 135.42% | 50.0% | 0.0009 | 93.42% | 未恢复 |
| 随机噪点球 (163V, 320T) | VBD (`min_j=None`) | 50.3% | 135.42% | 0.0% | 1.0000 | 0.000% | 第 3 帧 / 第 40 帧 |
| 二维压扁球 (163V, 320T) | Explicit | 49.1% | 57.56% | 100.0%（发散） | — | — | 未恢复 |
| 二维压扁球 (163V, 320T) | XPBD ($c=0$) | 49.1% | 57.56% | 50.3% | -0.0010 | 62.50% | 未恢复 |
| 二维压扁球 (163V, 320T) | VBD (`min_j=None`) | 49.1% | 57.56% | 0.0% | 1.0000 | 0.000% | 第 1 帧 / 第 5 帧 |
| 随机噪点触须球 (1045V, 1280T) | VBD (`min_j=None`) | 50.7% | 131.30% | 0.0% | 1.0000 | 0.000% | 第 12 帧 / 第 12 帧 |

仅依赖边长距离约束的 XPBD 无法区分四面体正负定向，在随机初态与平面初态下均收敛至褶皱局部极小，终态体积接近于 0；VBD 结合无对数项 Stable Neo-Hookean 本构模型与局部 SPD Hessian 修正，在三组极端初态下均恢复至静息几何（$V/V_0 = 1.0000$，RMSE = 0.000%）。

---

## 实验 3：增量势能单调下降与迭代次数收敛分析

* **脚本与数据**：`scripts/exp_energy_and_coloring.py`，输出 [exp3_energy_convergence.json](report_data/exp3_energy_convergence.json)
* **图表**：[fig4_energy_descent.svg](report_data/charts/fig4_energy_descent.svg)

### 3.1 单步增量势能下降

在 320 四面体软球高速触地帧（初速度 $v_y = -6.0\text{ m/s}$，无阻尼，$\mu=480, \lambda=1920$，$k_{\text{plane}}=1800$）记录单步内每次颜色扫描后的增量势能 $E_{\text{IP}}(x)$ 与全局梯度范数 $\|g(x)\|_2$，并以 200 轮迭代结果作为参考极小值 $E^*$。

* 在 $\Delta t = 1/30\text{ s}$ 与 $\Delta t = 1/60\text{ s}$ 下，前 30 轮迭代均满足严格单调下降（`strictly_monotonic = True`）。
* 在 $\Delta t = 1/30\text{ s}$ 下，$E_{\text{IP}}$ 在第 1 轮迭代由 `1.6043` 降至 `0.3462`，相对能量差 $(E - E^*)/(E_0 - E^*)$ 降至 `5.40%`，$\|g\|_2$ 由 `76.00` 降至 `9.07`；第 5 轮相对能量差降至 `2.19%`（$\|g\|_2 = 1.82$），第 30 轮降至 `0.50%`（$\|g\|_2 = 0.66$）。

### 3.2 迭代次数对宏观落地过程的影响

在 $\Delta t = 1/60\text{ s}$、120 帧自由落体场景中比较 $k \in \{1, 2, 5, 10, 20\}$ 的保形指标与 CPU 耗时：

| 迭代次数 $k$ | 最小体积比 $V/V_0$ | 最小雅可比 $\min J$ | 首次回弹比例 | CPU 单步均值 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.7666 | 0.3140 | 49.43% | 3.21 ms |
| 2 | 0.8954 | 0.5788 | 49.36% | 6.35 ms |
| 5 | 0.9540 | 0.7408 | 46.93% | 14.94 ms |
| 10 | 0.9702 | 0.8094 | 44.47% | 31.18 ms |
| 20 | 0.9781 | 0.8435 | 43.35% | 54.73 ms |

$k=1$ 时仿真仍保持稳定且无翻转；$k=5$ 相比 $k=20$ 在最小体积比上相差约 2.4%，计算耗时降低约 72.7%。

---

## 实验 4：图着色并行度统计

* **脚本与数据**：`scripts/exp_energy_and_coloring.py`，输出 [exp4_graph_coloring.csv](report_data/exp4_graph_coloring.csv)、[exp4_graph_coloring.json](report_data/exp4_graph_coloring.json)
* **图表与渲染图**：[fig5_graph_coloring.svg](report_data/charts/fig5_graph_coloring.svg)、`build/report_renders/graph_coloring/graph_coloring.png`

统计项目中五种代表性四面体网格经 Welsh-Powell 贪心顶点着色后的颜色数与批次规模：

| 网格 | 物理顶点数 $V$ | 四面体数 $T$ | 颜色数 $K$ | 单球批规模（最小–最大 / 均值） | 冲突单元数 | 216 球合批均值并发顶点数 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| 光滑球 (80 面) | 43 | 80 | 6 | 1–11 / 7.2 | 0 | 1,548 |
| 光滑球 (320 面) | 163 | 320 | 6 | 1–42 / 27.2 | 0 | 5,868 |
| 光滑球 (1280 面) | 643 | 1,280 | 7 | 1–162 / 91.9 | 0 | 19,841 |
| 触须球 (80 基面) | 1,045 | 1,280 | 9 | 1–223 / 116.1 | 0 | 25,080 |
| 触须球 (320 基面) | 4,165 | 5,120 | 9 | 1–884 / 462.8 | 0 | 99,960 |

320 基面触须球单球 9 个颜色组顶点数分别为 `[683, 715, 884, 880, 559, 393, 25, 25, 1]`，216 球合批后最大颜色组（C2）单次内核启动可并行更新 190,944 个顶点，所有四面体均无同色顶点冲突。

---

## 实验 5：CPU 与 CUDA 性能基准及多体合批扩展性

* **脚本与数据**：`scripts/exp_cpu_vs_gpu.py`，输出 [exp5_single_mesh.csv](report_data/exp5_single_mesh.csv)、[exp5_hero_batched.csv](report_data/exp5_hero_batched.csv)；多球碰撞合批数据见 [role2_batch_results.csv](role2_batch_results.csv)
* **图表**：[fig6_gpu_scaling.svg](report_data/charts/fig6_gpu_scaling.svg)

### 5.1 单网格 CPU (float64) 与 CUDA (float32) 耗时对比

测试平台：NVIDIA GeForce RTX 4070 SUPER，每步 5 轮 VBD 迭代，无碰撞与渲染回传。

| 网格 | 顶点数 $V$ | 四面体数 $T$ | 颜色数 $K$ | CPU 中位数 (ms) | CUDA 中位数 (ms) | 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 光滑球 80 面 | 43 | 80 | 6 | 5.705 | 0.864 | 6.6× |
| 光滑球 320 面 | 163 | 320 | 6 | 8.989 | 1.925 | 4.7× |
| 光滑球 1280 面 | 643 | 1,280 | 7 | 26.411 | 6.511 | 4.1× |
| 触须球 80 基面 | 1,045 | 1,280 | 9 | 34.144 | 2.169 | 15.7× |
| 触须球 320 基面 | 4,165 | 5,120 | 9 | 101.689 | 7.893 | 12.9× |
| 四面体网格 $10^3$ | 1,000 | 4,374 | 8 | 62.572 | 8.187 | 7.6× |
| 四面体网格 $15^3$ | 3,375 | 16,464 | 8 | 241.491 | 2.897 | 83.4× |
| 四面体网格 $20^3$ | 8,000 | 41,154 | 8 | 694.408 | 2.999 | 231.5× |
| 四面体网格 $25^3$ | 15,625 | 82,944 | 8 | 1,555.660 | 3.165 | 491.6× |

球类网格因球心顶点度较高（320 基面触须球球心连接 320 个四面体），单线程串行累加导致单球 GPU 耗时高于同规模规则网格；而在顶点度均匀的规则四面体网格上，随着规模增大至 82,944 四面体，CUDA 加速比达到 491.6×。

### 5.2 多软体 `BatchedCudaSolver` 扩展性（320 基面触须球，纯弹性 5 轮迭代）

| 球数 | 物理顶点数 $V$ | 四面体数 $T$ | 触须数 | CUDA 合批中位数 (ms/步) | 吞吐量 (M tets/s) | CuPy 显存池 (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,165 | 5,120 | 320 | 3.423 | 1.50 | 11.9 |
| 9 | 37,485 | 46,080 | 2,880 | 3.574 | 12.89 | 27.4 |
| 36 | 149,940 | 184,320 | 11,520 | 5.093 | 36.19 | 79.9 |
| 72 | 299,880 | 368,640 | 23,040 | 9.019 | 40.87 | 149.9 |
| 144 | 599,760 | 737,280 | 46,080 | 17.236 | 42.78 | 289.8 |
| 216 | 899,640 | 1,105,920 | 69,120 | 25.829 | 42.82 | 429.8 |

在 72 球至 216 球区间，求解吞吐量稳定在 40.9–42.8 M tets/s，耗时随单元规模近似线性增长。结合 [role2_batch.md](role2_batch.md) 中含碰撞与球间摩擦的多球实测数据（RTX 4060 Laptop，80 面/球），合批并融合接触内核后，3 / 10 / 20 / 50 球整步均值耗时分别由 45.51 / 179.96 / 404.38 / 1,217.56 ms 降至 3.51 / 7.43 / 14.65 / 41.33 ms（加速比 13.0×–29.5×），50 球每步驱动内核启动次数由 62,076 次降至 1,667 次，流同步由 51.5 次降至 2 次。

---

## 实验 6 与实验 7：216 球长序列监测与分区刚度消融可视化

* **图表**：[fig7_hero_quality.svg](report_data/charts/fig7_hero_quality.svg)、[fig8_regional_stiffness.svg](report_data/charts/fig8_regional_stiffness.svg)
* **归档数据**：[quality.csv](report_data/quality.csv)、[comparison_900.csv](report_data/comparison_900.csv)（实验设置详见 [role4_integrated.md](role4_integrated.md) 与 [role4_stiffness.md](role4_stiffness.md)）

1. **长序列稳定性与显存监测**：C 组 216 颗触须球（899,640 顶点、1,105,920 四面体）在 1,260 帧碰撞堆积过程中，全局最小雅可比始终不低于 `0.09993`（未出现四面体翻转），末帧总体积比为 `0.9717`，CuPy 显存池峰值为 `1,837.1 MiB`，全序列烘焙耗时 `1,778.6 s`（均值 1.41 s/帧）。
2. **分区刚度消融（第 900 帧）**：相比均匀材料 A 组（120/480，最高球心 14.49 m，触须弯曲角 P95 29.7°）与均匀软化 B 组（40/600，触须弯曲角 P95 47.2°，壶壁最大负距离嵌入 14.9 cm），分区刚度 C 组（球芯 40/600，触须 12/180）在保持接近触须弯曲度（46.9°）的同时，将壶壁最大负距离嵌入降至 9.6 cm（降低 35.5%），最近邻球心间距中位数由 1.179 m 降至 1.032 m。
