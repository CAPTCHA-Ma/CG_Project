# 实时交互预览器

预览器使用 Polyscope 原生 OpenGL 窗口和内置 Dear ImGui 控件。程序在本地运行，无需浏览器或网络服务。启动时暂停，默认选择第一个球，开启重力，关闭参考网格和线框。

## 运行

在仓库根目录使用 PowerShell。以下命令以 Python 3.12 为例，代码使用 Python 3.10 及以上版本的类型语法。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-viewer.txt
.\.venv\Scripts\python.exe -m src.viewer
```

已有虚拟环境并装好依赖时，只需要执行最后一行。运行环境需有支持 OpenGL 3.3 的桌面。界面优先使用系统中文字体，Windows 上默认使用微软雅黑。如果没有可用字体，启动前用环境变量 `VIEWER_FONT` 指定支持中文的 .ttf 或 .ttc 文件路径。

默认运行 CPU 版 VBD。场景有三个软球，每个球用 43 个物理顶点和 80 个四面体求解，窗口只绘制 42 个表面顶点和 80 个三角形。按 Space 后，橙球会落在蓝球侧面并把它推开。右下角显示求解后端、已完成的物理步数和窗口刷新率。

CUDA 窗口默认每球 320 面。左侧「每球面数」可选择 80、320 或 1280 面，也可以用 `python -m src.viewer --backend cuda --sphere-faces 1280` 指定初始面数。按 W 查看线框。提高面数会增加物理四面体和碰撞代理的数量，重建和求解通常更慢。

切换面数会暂停并将所有内置球恢复到第 0 步，保留硬度、表面材质、显隐、相机和静态障碍物。按 Space 继续。导入网格和 Demo 不提供此选项。直接构造 `VBDSimulation` 时仍默认每球 80 面，便于复用原有基准。

### 运行选项

以下命令分别用于提高迭代次数、运行 CUDA 版和启动旧的形状匹配示例。

```powershell
.\.venv\Scripts\python.exe -m src.viewer --iterations 5
.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt
.\.venv\Scripts\python.exe -m src.viewer --backend cuda
.\.venv\Scripts\python.exe -m src.viewer --demo
```

### 物理子步与 VBD 迭代次数

「物理子步」默认自动选择 1、2 或 4 步。每帧仍推进 1/60 秒仿真时间，单步键同样推进一个完整物理帧。每个子步重新计算拖拽力、预测位置和碰撞候选，CUDA 常驻模式只在最后一个子步回传可见物体的显示数据。

多球场景用所有顶点速度的分量范围估计相对运动，拖拽时再预留加速距离。目标是将每个子步的相对位移控制在最小球平均代理直径的 40% 以内。最多 4 个子步，极端高速和严重变形仍可能穿透。可在侧栏手动固定，或用 `--substeps 2` 启动。

「VBD 迭代」默认按面数显示基础轮数，自动模式下根据子步数分配。下表为每个子步实际求解的轮数。

| 每球面数 | 80 | 320 | 1280 |
|---|---:|---:|---:|
| 1 个子步 | 2 | 5 | 12 |
| 2 个子步 | 2 | 3 | 6 |
| 4 个子步 | 2 | 2 | 3 |

拖动左侧「VBD 迭代」滑块可固定每个子步为 1～64 轮，下一步生效，无需重置。也可用 `--iterations 8` 以手动模式启动。切换面数或重置场景会保留手动值，重新勾选「自动」即可恢复当前面数的推荐值。导入网格默认 2 轮，可手动调整。

建议用 320 面交互，用 1280 面检查形变。为保持原有基准可比，脚本直接构造 `VBDSimulation` 时仍默认 1 个子步、2 轮迭代。传入 `substeps=None, iterations=None` 可启用窗口的自动策略。

CUDA 首次启动需要编译内核。CUDA 模式下，地面、球间及静态 SDF 接触均通过设备回调计算。CUDA 在显存中保留完整状态、质量、静息位置及索引。每步在 GPU 上预测代理位置、构建空间哈希和双向邻接表。可见物体一次回传表面位置、表面速度及质量加权的质心与速度。隐藏物体继续参与求解，重新显示时刷新。无窗口运行可设置 `VBDSimulation(backend="cuda", sync_display=False)`，此时主机显示缓存保持上次同步的值，需要时可调用 `solid.sync()`。窗口每次刷新最多推进一个 VBD 步，计算跟不上时播放速度会降低。

CUDA 多球窗口默认合并同色批次并融合地面与球间碰撞。加 `--batch-mode reference` 可逐球求解，`--batch-mode batch` 只合并批次。单球沿用原路径。无窗口脚本可用 `VBDSimulation(backend="cuda", batch_mode="fused", sync_display=False)`。详见[模式说明与实测结果](role2_batch.md)。

### 从角色 1 的网格启动

在项目根目录生成示例网格并作为单个动态软体载入。若模型最低点低于地面，载入时会整体上移，底部留出模型高度的 10%。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/preprocess.py --input assets/raw/_demo_icosphere.obj --output assets/processed/ball.npz --backend tetgen --sdf-resolution 0
.\.venv\Scripts\python.exe -m src.viewer --mesh assets/processed/ball.npz
```

可用 `--obstacle assets/processed/teapot.npz` 加载固定障碍物，也可与 `--mesh` 同时使用。需要先准备带表面网格和 `sdf_origin`、`sdf_cell`、`sdf_data` 的预处理文件。障碍物使用原始世界坐标，需事先对齐比例和位置。仓库未附茶壶数据。若要让球落入开口茶壶，距离场需正确区分壶壁实体和内部空腔。

## 操作

| 操作 | 效果 |
| --- | --- |
| 点击左上角侧栏图标 | 收起或展开物体列表。鼠标在列表内时，滚轮只滚动列表 |
| 点击物体或列表项 | 选中物体，在质心绘制沿世界坐标方向的 XYZ 轴。点击视口空白处取消 |
| 点击眼睛 | 切换可见性，隐藏的物体仍参与计算 |
| 双击物体或列表项、按 F | 聚焦物体。无选中项时按 F 查看所有可见物体 |
| 左键拖动、右键拖动、滚轮 | 旋转视角、平移、缩放 |
| Space | 切换播放和暂停 |
| → | 暂停时推进一步，VBD 为 1/60 秒，旧示例为 1/120 秒 |
| R | 重置位置、速度和步数，暂停并重新取景，保留材质、可见性与显示开关 |
| M | 切换施力模式。左键按住软球拖动，松开释放。暂停时可保持拖拽并按 → 检查受力 |
| 材质按钮 | 分别选择所选物体的弹性硬度和表面外观 |
| G | 开关重力，关闭时保留物体已有速度 |
| W | 切换表面三角形线框 |
| H | 开关蓝色参考网格和带刻度的世界坐标轴。右键点击网格按钮可选 XZ、XY、YZ 平面 |

场景使用 Y 轴向上，默认 XZ 为地面，主网格间距 0.5 米，每格 5 个刻度。右下角的帧数是已完成的仿真步数，FPS 是窗口刷新率。两者独立计时。

## 与其他模块对接

`src/viewer/physics.py` 中的 `VBDSimulation` 使用角色 1 的静息矩阵、体积、图着色和表面索引，通过 `VBD_Solver.from_mesh_data` 为各软体建立独立求解器。仅 `--demo` 使用旧的形状匹配算法。

`src/viewer/core.py` 定义了两个独立协议。实现新的 `Simulation` 可以替换演示物理，实现新的 `Backend` 可以替换窗口和渲染。核心层只依赖 NumPy 和标准库。

```python
from src.viewer.core import Controller
from src.viewer.physics import VBDSimulation
from src.viewer.polyscope_backend import PolyscopeBackend

controller = Controller(VBDSimulation())
PolyscopeBackend().run(controller)
```

### 物理与显示

- `Solid.x` 和 `Solid.v` 保存完整物理状态。质心和速度使用所有顶点的集总质量加权。显示时用 `surface_indices` 提取表面，并配对局部索引 `surface_F`。
- 鼠标拖拽保留抓取时表面顶点与质心的相对偏移。整体平移弹簧按顶点质量分配力，权重为 80%。局部弹簧按静息距离和质量向抓点附近施力，权重为 20%。两个弹簧的目标速度上限为 7 m/s，加速度上限为 65 m/s²。限速只作用于鼠标指令，松开后重力、碰撞和惯性运动不受限。
- 柔软、标准、坚硬对应 Stable Neo-Hookean 的 `(μ, λ)` 分别为 `(35, 140)`、`(120, 480)`、`(480, 1920)` Pa。默认密度为 1 kg/m³。这些值用于演示。外观开关只影响绘制。
- 每步用同一组预测位置构造内缩的表面代理球，交给角色 3 的空间哈希筛选异物体接触对。每个求解器迭代时固定其他球的预测位置。地面和静态 SDF 使用惩罚力及正则化库仑摩擦。球间默认只施加法向排斥。可通过下方参数开启摩擦。快速运动或大形变时仍可能穿透。

### 替换渲染框架

实现 `run(controller)`，从控制器读取物体和显示状态，向控制器提交选择、抓取、播放及单步操作。每个显示帧调用一次 `controller.advance(耗时秒数)`。相机投影和参考网格生成分别在 `camera.py`、`grid.py`，均不依赖 Polyscope。

仅 `polyscope_backend.py`、`panel.py`、`icons.py` 使用 Polyscope 或其 ImGui 绑定。更换窗口系统时需重写相应的控件与绘制代码。启动入口位于 `__main__.py`。

## 验证

普通测试不创建窗口。设置环境变量后还会短暂打开原生窗口，验证面数和迭代切换、长列表滚动、快捷键、屏幕拾取和拖拽。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_viewer*.py" -v
$env:VIEWER_TEST_WINDOW = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_viewer*.py" -v
Remove-Item Env:VIEWER_TEST_WINDOW
```

## 球间摩擦与静态障碍物

```powershell
.\.venv\Scripts\python.exe -m src.viewer --backend cuda --sphere-friction 0.3 --sphere-eps 0.15
```

`--sphere-friction` 为非负的球间库仑摩擦系数，默认 0。`--sphere-eps` 为正的正则化速度，默认 0.15。两个参数均支持 CPU 与 CUDA，不影响地面或障碍物摩擦。可追加 `--obstacle` 和带有 `sdf_origin`、`sdf_cell`、`sdf_data` 的网格归档路径。CUDA 模式在加载时上传一次距离场。

各球使用独立求解器。物理步开始时，所有球共用预测位置和速度，预测包含重力与拖拽。代理中心沿预测表面法线内缩，计算相对速度时对前后位置使用相同内缩偏移。颜色批次只更新本侧位置，对侧保持预测值。球间接触刚度为 650，默认自适应代理使用两端权重的几何平均。使用 `--proxy-model legacy` 可切回固定比例代理。
