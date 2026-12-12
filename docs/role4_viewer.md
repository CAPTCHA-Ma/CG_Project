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

## 操作

| 操作 | 效果 |
| --- | --- |
| 点击左上角侧栏图标 | 收起或展开物体列表。鼠标在列表内时，滚轮只滚动列表 |
| 点击物体或列表项 | 选中物体，在质心绘制沿世界坐标方向的 XYZ 轴。点击视口空白处取消 |
| 点击眼睛 | 切换可见性，隐藏的物体仍参与计算 |
| 双击物体或列表项、按 F | 聚焦物体。无选中项时按 F 查看所有可见物体 |
| 左键拖动、右键拖动、滚轮 | 旋转视角、平移、缩放 |
| Space | 切换播放和暂停 |
| → | 暂停时推进一个固定时间步，演示场景为 1/120 秒 |
| R | 重置位置、速度和步数，暂停并重新取景，保留材质、可见性与显示开关 |
| M | 切换施力模式。左键按住软球拖动，松开释放。暂停时可保持拖拽并按 → 检查受力 |
| 材质按钮 | 分别选择所选物体的弹性硬度和表面外观 |
| G | 开关重力，关闭时保留物体已有速度 |
| W | 切换表面三角形线框 |
| H | 开关蓝色参考网格和带刻度的世界坐标轴。右键点击网格按钮可选 XZ、XY、YZ 平面 |

场景使用 Y 轴向上，默认 XZ 为地面，主网格间距 0.5 米，每格 5 个刻度。右下角的帧数是已完成的仿真步数，FPS 是窗口刷新率。两者独立计时。

## 与其他模块对接

默认启动的 `Demo` 使用三个程序生成的球、表面粒子形状匹配、简化球间接触和地面约束，用于检查界面及交互。它不依赖其他分支，没有加载茶壶 SDF，也没有调用 VBD，不能据此评价真实求解器的物理精度或性能。

`src/viewer/core.py` 定义了两个独立协议。实现新的 `Simulation` 可以替换演示物理，实现新的 `Backend` 可以替换窗口和渲染。核心层只依赖 NumPy 和标准库。

```python
from src.viewer.core import Controller
from src.viewer.demo import Demo
from src.viewer.polyscope_backend import PolyscopeBackend

controller = Controller(Demo())
PolyscopeBackend().run(controller)
```

### 接入求解器

1. 在独立适配器中提供 `bodies`、固定步长 `dt`、`step(gravity, grab)` 和 `reset()`。控制器负责时间累加和单步，适配器每次调用只求解一步。
2. 每个 `Body` 提供世界坐标下的 `positions`、`velocities`，形状均为 (N, 3)，以及零基表面三角形索引 `faces`，形状为 (F, 3)。质量以 kg 为单位。可提供 `vertex_masses` 用于质量加权质心和速度，省略时各顶点等权。可用 `tet_count` 显示四面体数量。静态物体设置 `dynamic=False`。
3. 固定拓扑场景中保持物体身份、列表顺序、顶点编号和面索引不变。求解结束后更新对应物体的位置和速度，重置时恢复状态。若压缩表面顶点索引，适配器应保存表面到求解器顶点的映射。
4. `Grab` 给出物体、最近表面顶点编号和世界空间目标位置。适配器将位移及速度换算为弹簧阻尼力，按映射写入角色 2 的 `external_forces`，将 `gravity` 传入求解器。松开后 `grab` 为 `None`，每步都应清除旧的鼠标外力。
5. `stiffness` 的 soft、standard、firm 由适配器映射到该物体的物理参数。若同一求解器共享一组本构参数，需在适配器内区分不同物体。视觉参数 `finish` 仅由渲染后端处理。

### 替换渲染框架

实现 `run(controller)`，从控制器读取物体和显示状态，向控制器提交选择、抓取、播放及单步操作。每个显示帧调用一次 `controller.advance(耗时秒数)`。相机投影和参考网格生成分别在 `camera.py`、`grid.py`，均不依赖 Polyscope。

仅 `polyscope_backend.py`、`panel.py`、`icons.py` 使用 Polyscope 或其 ImGui 绑定。更换窗口系统时需重写相应的控件与绘制代码。启动入口位于 `__main__.py`。

## 验证

普通测试不创建窗口。设置环境变量后还会短暂打开两个原生窗口，验证长列表滚动、快捷键、屏幕拾取和拖拽。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_viewer*.py" -v
$env:VIEWER_TEST_WINDOW = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_viewer*.py" -v
Remove-Item Env:VIEWER_TEST_WINDOW
```
