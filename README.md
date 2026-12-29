# Vertex Block Descent · 弹性体仿真与渲染

本项目复现 SIGGRAPH 2024 论文 [Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/vbd/vbd-siggraph2024.pdf) 的核心求解方法，用 CPU 和 CUDA 模拟软体形变、碰撞与摩擦，并通过 Polyscope 实时交互、Blender 离线渲染展示结果。

[快速开始](#快速开始) · [实验与复现](#实验与复现) · [技术文档](#技术文档) · [成员分工](#成员分工)

![第 900 帧，粉色触须球在玻璃茶壶内挤压堆叠](docs/images/teapot_frame_0900.png)

*分区刚度实验 C 组，第 900 帧。216 颗软球分 24 批落入玻璃茶壶。每颗球的 320 根触须与球芯共享四面体网格，触须随接触弯曲。*

## 快速开始

推荐 Python 3.11 或 3.12。在仓库根目录运行以下命令。交互窗口需要支持 OpenGL 3.3 的桌面环境，默认三球场景可直接在 CPU 上运行。

### Windows · PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-viewer.txt
.\.venv\Scripts\python.exe -m src.viewer
```

### Linux · Bash

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-viewer.txt
python -m src.viewer
```

窗口打开时仿真暂停。按 **Space** 开始或暂停，按 **→** 单步推进，按 **M** 后用鼠标左键拖动软球，按 **W** 查看线框，按 **R** 重置。更多操作见[预览器指南](docs/role4_viewer.md)。

### CUDA 加速（可选）

使用支持 CUDA 12 的 NVIDIA 驱动和显卡。在上述环境中安装 [CUDA 依赖](requirements-cuda.txt)。以下示例使用 PowerShell，Linux 激活虚拟环境后将 `.\.venv\Scripts\python.exe` 换为 `python`。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt
.\.venv\Scripts\python.exe -m src.viewer --backend cuda --sphere-faces 320
```

### 自动化测试

仅运行基础测试时安装 `requirements.txt` 即可。测试涵盖网格预处理、能量导数、接触与摩擦、求解器和缓存导出。缺少 CUDA 或桌面环境时，相关测试会按条件跳过，`-rs` 会列出原因。

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q -rs
.\.venv\Scripts\python.exe scripts/ci_smoke.py
```

## 实验与复现

[七组实验报告](docs/presentation_experiments.md)比较 VBD、显式欧拉和 XPBD 的稳定性与极端初态恢复，分析能量收敛、图着色、GPU 性能，以及触须球的长序列稳定性和分区刚度。

**重绘全部 8 张图**只需要仓库中的归档数据和 Python 标准库。下列命令将 SVG 写入独立目录，保留原图。也可直接浏览[已生成的图表](docs/report_data/charts/)。

```powershell
.\.venv\Scripts\python.exe -m scripts.plot_presentation_charts --out-dir outputs/charts
```

**复现玻璃茶壶主镜头**需要 CUDA 环境和 Blender 4.5，项目使用 4.5.9。先按[触须球基线](docs/role4_integrated.md)准备茶壶距离场和 A 组，再按[分区刚度实验](docs/role4_stiffness.md)生成 C 组缓存并渲染。每颗球导出一份固定拓扑的 OBJ 和一份逐帧记录表面位置的 MDD。请为缓存、渲染帧和成片预留磁盘空间，生成物默认写入 `outputs/`，不随仓库分发。

| C 组主镜头 | 实测结果 |
| --- | --- |
| 完整场景 | 899,640 个顶点，1,105,920 个四面体，69,120 根触须 |
| 仿真长度 | 1,260 帧，按 30 fps 播放为 42 秒 |
| 形变监测 | 输出帧最小形变梯度行列式约 0.09993，末帧体积比 0.9717 |
| 显存 | CuPy 显存池峰值 1,837.1 MiB |

**结果解读**　监测帧中没有检测到四面体翻转，接触区域仍有局部穿插。球间接触采用表面代理球，壶壁接触采用有符号距离场（SDF）和惩罚势能。第 900 帧，分区刚度使壶壁最大嵌入深度从均匀软化组的 14.9 cm 降到 9.6 cm。该指标取自表面顶点的负距离，不能衡量所有三角面相交。

## 技术文档

| 环节 | 实现与文档 |
| --- | --- |
| 几何预处理 | [四面体化、静息量、图着色与静态 SDF](docs/role1_geometry.md) · [源码](src/geometry/) |
| 弹性求解 | [VBD 求解器接口](docs/role2_interface.md) · [多软体 CUDA 合批与性能](docs/role2_batch.md) |
| 接触与对照 | [空间哈希、代理球与摩擦](src/collision/) · [显式积分与 XPBD](src/baselines/) |
| 实时交互 | [预览器操作](docs/role4_viewer.md) · [性能基准](docs/benchmark_viewer.md) |
| 离线渲染 | [光滑球与 Blender 制片](docs/role4_render.md) · [触须球](docs/role4_integrated.md) · [分区刚度](docs/role4_stiffness.md) |

VBD 在每个时间步先预测惯性与外力作用下的位置，再按颜色分批更新顶点。同一批中的顶点不共享四面体，可以并行求解。每个顶点累加相邻单元的 Stable Neo-Hookean 弹性能、阻尼与接触项，求解局部 `3 × 3` 线性系统。多软体场景将不同物体的同色顶点合并，减少 GPU 内核启动次数。

## 成员分工

| 成员（Git 署名） | 方向 | 主要贡献 |
| --- | --- | --- |
| POII09 | 交互预览与场景渲染 | Polyscope 预览器、GPU 碰撞优化、触须球仿真与分区刚度、Blender 渲染及实验评测、项目实验设计 |
| zzzzh | 几何预处理与并行拓扑 | 四面体网格生成、静息量计算、图着色、SDF 构建与查询 |
| Rejoice-11 | VBD 弹性求解器 | 本构模型与导数校验、CPU/CUDA 求解、阻尼与数值稳定性、多软体合批优化 |
| 2454301 | 多体碰撞与对照算法 | 代理球接触、空间哈希、摩擦与静态 SDF 回调、显式积分与 XPBD 对照 |

## 参考文献

1. Anka He Chen, Ziheng Liu, Yin Yang, and Cem Yuksel. [**Vertex Block Descent**](https://graphics.cs.utah.edu/research/projects/vbd/vbd-siggraph2024.pdf). *ACM Transactions on Graphics (SIGGRAPH)*, 2024.
2. Breannan Smith, Fernando de Goes, and Theodore Kim. **Stable Neo-Hookean Flesh Simulation**. *ACM Transactions on Graphics*, 2018.
