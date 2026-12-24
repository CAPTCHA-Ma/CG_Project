# Issue #8 · CUDA 多软体求解与碰撞优化

在 RTX 4060 Laptop GPU 上，默认三球布局、每球 80 面、球间摩擦系数 0.3 时，完整物理步均值由 45.51 ms 降至 3.51 ms。两轮独立重置后的均值分别为 45.26 → 3.57 ms、45.76 → 3.44 ms。时间不含窗口绘制及显示回传。逐轮数据见 [CSV](role2_batch_results.csv)。

## 使用方式

在仓库根目录，使用已安装 `requirements.txt`、`requirements-cuda.txt` 的 Python。打开窗口另需 `requirements-viewer.txt`。

```powershell
python -m src.viewer --backend cuda
python -m src.viewer --backend cuda --batch-mode reference
python -m src.viewer --backend cuda --batch-mode batch
```

| 模式 | 软体求解 | 地面和球间碰撞 |
|---|---|---|
| `reference` | 每球独立运行 | 原 CuPy 回调 |
| `batch` | 合并同色顶点 | 原 CuPy 回调 |
| `fused` | 合并同色顶点 | 复用输出缓冲区的 CUDA 内核 |

CUDA 多球窗口默认使用 `fused`。单球沿用独立求解，CPU 与显式主机碰撞模式保留原路径。直接构造 `VBDSimulation` 时，默认保留 `reference`，使既有基准仍可比较。脚本可用 `VBDSimulation(backend="cuda", batch_mode="fused", sync_display=False)` 开启无窗口批处理。

## 设计与选择依据

- 三球逐球模式即使没有球间接触，每步仍要多次启动地面摩擦计算。10 球密集场景下，原路径每步约有 12,435 次 CUDA 驱动内核启动、11,682 次 CuPy 内存池申请。仅合批将两项降到 1,552 和 1,384，但 CuPy 为每个批次按最大邻居数展开的数组把峰值推至 1,426 KiB。
- `BatchedCudaSolver` 以物体顺序生成顶点和四面体的前缀偏移。保留原始颜色编号，跳过固定点，合并时重映射关联单元和批内行号。每个线程根据顶点所属物体读取材料参数。材质变化时更新参数表，每个物体有独立翻转回退标记，避免一个球使全部物体回退。
- 碰撞沿用角色 3 和角色 4 的空间哈希与双向邻接。每步先生成预测快照，固定点保留原位，每轮颜色只更新自身。对侧位置始终来自同一份冻结快照。每个线程遍历一个顶点的 CSR 邻接行，计算地面、球间法向力、摩擦和 Hessian。省去读取最大行长的同步，复用形变矩阵、偏移、预测位置、力和 Hessian 缓冲区。静态 SDF 仍由已有 GPU 回调叠加。
- 求解器支持同一 CUDA 设备上的同精度网格，各物体须使用相同的阻尼、翻转阈值和正定修正阈值。拓扑与固定点在构造时确定。窗口融合内核按当前接口使用 float32 物理状态、float64 代理快照。通用批处理求解器另支持 float64。手动传入的碰撞回调使用全局顶点编号。
- 批处理后，50 球的主要耗时转到逐球代理更新和候选搜索。保留逐球路径也意味着仍持有每球的设备网格。显存紧张时可以选择 `reference`。

## 整步耗时

在 Windows、NVIDIA GeForce RTX 4060 Laptop GPU、CuPy 14.2.0、CUDA Runtime 12.9 上测试。基于 `54a2bec`。每步 1/60 秒、两轮 VBD、球间摩擦系数 0.3、自适应代理。三球沿用默认布局、默认三种材质。密集组按 1.85 间距排列单位球。各模式重置两次，按所有样本计算均值和 P95。单位为毫秒。

| 场景 | 逐球均值 | 仅合批均值 | 合批并融合均值 | 逐球 P95 | 合批并融合 P95 |
|---|---:|---:|---:|---:|---:|
| 三球，每球 80 面 | 45.51 | 17.77 | 3.51 | 87.79 | 4.59 |
| 三球，每球 320 面 | 71.79 | — | 5.00 | 156.77 | 8.17 |
| 三球，每球 1280 面 | 107.69 | — | 8.48 | 202.25 | 11.02 |
| 三球，80 面，加入合成球形 SDF | 146.72 | — | 44.71 | 166.49 | 59.32 |
| 10 球，每球 80 面 | 179.96 | 26.20 | 7.43 | 296.81 | 8.79 |
| 20 球，每球 80 面 | 404.38 | 40.82 | 14.65 | 638.09 | 17.92 |
| 50 球，每球 80 面 | 1217.56 | 91.67 | 41.33 | 2054.31 | 57.93 |

单球无可合并批次，两个选项都执行原路径，均值 9.18 和 9.51 ms，启动次数和峰值相同。密集组每轮只取起始 12 步，重点覆盖初始堆叠，P95 对后台负载敏感。早期试跑出现秒级长尾，表中采用统一测试脚本重新测得的两轮完整数据，未裁掉单步样本。50 球优化后均值仍超过 16.67 ms，无法据此宣称达到实时 60 FPS。SDF 测试使用合成资产，未验证茶壶内壁。

## 启动、同步和显存

下表每格按逐球 → 合批并融合列出。VBD 启动只计初始化和逐色松弛，驱动启动还包含碰撞、搜索、数组操作等。单独回放相同步骤，用 CUPTI 记录 `cuLaunchKernel` 和 `cuStreamSynchronize`，不含计时器的额外同步。CuPy MemoryHook 统计内存池申请次数和在用字节峰值，含复用请求，峰值范围限于测试池。分项计时、计数和整步测量分别运行。融合后的 `contact_ns` 包含地面项，原路径将地面计入求解，不能直接用两者相除表示接触加速比。

| 80 面场景 | VBD 启动/步 | 驱动启动/步 | 流同步/步 | 池申请/步 | 峰值 KiB |
|---|---:|---:|---:|---:|---:|
| 三球 | 39 → 13 | 3220 → 180.4 | 4.34 → 2 | 2982.7 → 125.0 | 189.5 → 201 |
| 10 球 | 130 → 13 | 12435 → 399 | 11.5 → 2 | 11681.5 → 278 | 479 → 623.5 |
| 20 球 | 260 → 13 | 24845 → 715.7 | 21.5 → 2 | 23331.5 → 494.7 | 859.5 → 1231.5 |
| 50 球 | 650 → 13 | 62075.8 → 1666.5 | 51.5 → 2 | 58281.5 → 1144.7 | 2180.5 → 3054 |

50 球在用峰值比逐球高约 40%，比仅合批的 6985 KiB 低约 56%。高分辨率三球的峰值反而下降，1280 面时从 3537.5 KiB 降到 2278 KiB。融合路径仍有候选数量和有限值检查两次标量回读，候选缓冲区扩容时可能增加。各模式相同场景的平均有效接触计数一致，计数含双向和重复迭代。

## 复现和验收

```powershell
python -m pytest tests -q -rs
python scripts/ci_smoke.py
python -m scripts.benchmark_batch --balls 3 --warmup 35 --steps 90 --output outputs/r2_three.json
python -m scripts.benchmark_batch --balls 10 20 50 --warmup 3 --steps 12 --profile-steps 6 --output outputs/r2_dense.json
python -m scripts.benchmark_batch --balls 1 --modes reference fused --warmup 6 --steps 30 --output outputs/r2_single.json
python -m scripts.benchmark_batch --balls 3 --modes reference fused --subdivisions 2 --warmup 35 --steps 90 --output outputs/r2_320.json
python -m scripts.benchmark_batch --balls 3 --modes reference fused --subdivisions 3 --warmup 35 --steps 90 --output outputs/r2_1280.json
```

需要驱动级统计时，在命令末尾加 `--cupti <CUPTI动态库完整路径>`。本次使用 NVIDIA CUPTI 12.9.79。未提供该参数仍可记录 VBD 启动、内存池、接触和计时。采样前先预热并重置，计时包括步尾流同步。密集组统计回放取前 6 步，三球取完整 90 步。

合成障碍物的分辨率为 33³，半径为 1，网格间距为 0.25。

```powershell
python -c "import numpy as np; from src.viewer.physics import sphere_mesh; g=np.linspace(-4.,4.,33); xyz=np.stack(np.meshgrid(g,g,g,indexing='ij'),axis=-1); np.savez('outputs/r2_sphere.npz', **sphere_mesh((0,0,0),1), sdf_origin=np.full(3,-4.),sdf_cell=.25,sdf_data=np.linalg.norm(xyz,axis=-1)-1)"
python -m scripts.benchmark_batch --balls 3 --modes reference fused --obstacle outputs/r2_sphere.npz --warmup 5 --steps 15 --profile-steps 6 --output outputs/r2_sdf.json
```

[回归测试](../tests/test_vbd_batch.py) 在无接触时按 float32 / float64 对比独立求解与合批结果，绝对和相对容限分别采用 2e-6 / 1e-12。接触力及 Hessian 对照原 CuPy 实现，绝对和相对容限均为 2e-5。交换顺序、单独切换材质、拖拽、固定点、混合网格、静态障碍物、重置及 10 球堆叠测试覆盖索引与状态回写。三球落地分别使用零摩擦和 0.3 球间摩擦运行 90 步，末步位置、速度绝对容限为 1e-3、1e-2。

本机全套测试在 CUDA 可用时 142 项通过、4 项跳过，关闭 GPU 可见性后 105 项通过、41 项跳过。两次均有一条 CuPy 路径探测警告。CUDA 环境跳过两个无设备分支和两个原生窗口测试。TetGen Python 后端冒烟测试通过，未找到独立 TetGen 可执行文件。角色 3 的 `python -m scripts.role3_gpu_sdf_spheres_benchmark` 另测 64³ 距离场，迭代期间 CPU 距离查询为 0，状态有限。
