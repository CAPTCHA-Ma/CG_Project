# VBD 到 Blender · 固定网格与 MDD

## 大壶主镜头 · 216 球

参考 [VBD 论文图 11](https://graphics.cs.utah.edu/research/projects/vbd/vbd-siggraph2024.pdf#page=9) 与 [Gaia 场景脚本](https://github.com/AnkaChan/Gaia/blob/main/Simulator/VBDDynamics/ParameterGen/S05_SquishyBalls_Many_DropToTeapot_sequential.py) 的投放数量和排列。项目使用光滑果冻球，未模拟论文中的触须。[大壶配置](../configs/teapot_large.json) 保持球半径 0.82，将茶壶比例由 3 增至 7，内腔体积约为原来的 12.7 倍。按壶腹内径估算，横向可排约 7.6 个球径。原 18 球工程可独立使用。

从仓库根目录执行。首次烘焙前生成一次大壶碰撞资产。若已合入模型，省略第一条命令的 `--ref origin/dev-role1-preprocess`。重新烘焙时复用 NPZ，并指定新的输出目录。

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_teapot --ref origin/dev-role1-preprocess --scale 7 --resolution 128 --output assets/processed/teapot_large.npz
$shot = 'outputs/teapot_large02'
.\.venv\Scripts\python.exe -m scripts.simulate_scene --config configs/teapot_large.json --output $shot
$blender = '.\build\blender-4.5.9-windows-x64\blender.exe'
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/build_scene.py -- "$shot/scene.json" --still 900
```

`pour` 与手写的 `spheres` 二选一。每层 3×3，间距 1.91，相邻层绕竖轴转 60°，从高度 12.4 以 2 m/s 的初速向下投放。每 34 帧一层，最后一层在第 783 帧出现。修改层数或间隔后应给末批留足下落时间。超过六批时使用连续机位，最后一批出场后推近。灯光尺寸、功率和背景随壶体比例调整。

每颗球使用 80 面、42 个表面顶点，Blender 在 Mesh Cache 后细分。接触惩罚允许轻微嵌入，玻璃折射会放大接触斑点。因此大壶配置用 `render_inset` 将细分后的球面沿法线内收 0.045 m。此项仅影响渲染，设为 0 可关闭，不改变 OBJ 或 MDD。900 帧的 216 个 MDD 合计约 94 MiB。查看 `scene.json` 中展开的 `config.spheres` 可逐球调整起始位置和材质。若需完整视频，按下文分阶段渲染命令打开该工程。

### 挤压、回弹和触须试验

独立动力学引导、触须碰撞和插值渲染的测试结果与复测命令见[方案二性能报告](role4_guides.md)。下方的 add_tentacles 仅用于法线跟随对照。

三版共用大壶 NPZ、球半径、投放节奏和求解步长。原版 `teapot_large.json` 使用 firm（μ=480，λ=1920）。`teapot_soft.json` 使用 soft（35，140），用于观察过度压缩。`teapot_gel.json` 使用 gel（25，1100），降低剪切刚度并保留较大的体积惩罚。soft 和 gel 关闭了额外的渲染内收。横向对比直接使用原始 MDD。

```powershell
$gel = 'outputs/teapot_gel02'
.\.venv\Scripts\python.exe -m scripts.simulate_scene --config configs/teapot_gel.json --output $gel
.\.venv\Scripts\python.exe -m scripts.measure_pour $gel
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/compare_pours.py -- $shot $gel
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/build_scene.py -- "$gel/scene.json" --still 900
& $blender -b "$gel/scene.blend" --python-exit-code 1 -P render/blender/add_tentacles.py -- --still 900 --samples 32
```

- `$shot` 指向已烘焙的 firm 大壶目录。对比片 `$gel/compare.mp4` 使用正投影、壶身截面轮廓和未细分网格。蓝色表示高度未减，橙色表示竖直跨度相对初始减少至少 35%。旋转也会改变跨度，颜色不代表应力或接触力。加 `--still 121` 可单独检查碰撞帧。
- `deformation.csv` 逐帧统计已出场且表面顶点平均 Z 小于 2 m 的球。可用 `--cutoff` 改阈值。高度和横向跨度按初始值归一化，体积取闭合表面有向体积与初始值之比的中位数。底层成员随运动变化，不是固定的一组球。
- gel 的 `glass_clearance` 使用 Blender Shrinkwrap 在玻璃接触处留出 0.075 m 间隙，减少折射斑点。此项仅影响渲染，不参与仿真或对比视频。
- `tentacles.blend` 为独立工程，沿细分顶点法线放置共享的弯曲锥形触须，核心表面向内偏移 0.155 m，为触须留出空间。针对 0.82 m 球、80 面网格、渲染细分 2 级设计。触须跟随 MDD 的位置与法线变化，不单独求解弯曲和接触，近景可能穿插。保留同级 cache 文件夹。出片命令与 scene.blend 相同。

## 玻璃茶壶 · 18 球对照镜头

从仓库根目录运行，使用项目虚拟环境和 Blender 4.5。先生成静态碰撞资产，再烘焙动态表面，最后用 Blender 验证缓存、布光与建场。只改摄影机或材质时从第三步开始。

### 1. 准备茶壶

模型合并前使用已获取的分支一引用。脚本只读取指定版本的 OBJ，不切换分支，也不向 assets/raw 写入文件。

```powershell
git fetch origin dev-role1-preprocess
.\.venv\Scripts\python.exe -m scripts.prepare_teapot --ref origin/dev-role1-preprocess
```

合并后，在已包含正式模型的工作树直接运行 `python -m scripts.prepare_teapot`，默认读取 `assets/raw/teapot.obj`。两种方式任选其一。已验证版本为 `5feede3`。脚本假设壶口朝 +Z、中心轴经过 XY 原点，默认放大 3 倍、壶底贴地，按 (x, z, -y) 转到仿真空间。96 格最长轴的 SDF 与渲染表面来自同一份变换后的顶点。静态物体无需四面体化。

默认产物 `assets/processed/teapot_render.npz` 可重复用于不同镜头。它同时保存表面、SDF、原始文件 SHA-256 与比例，不能用只含距离场的 build_sdf 产物替代。更换模型时用 `--output assets/processed/teapot_v2.npz`，同步修改配置中的 `teapot`，重新烘焙。脚本拒绝覆盖已有资产。

### 2. 烘焙 30 秒镜头

```powershell
$shot = 'outputs/teapot_take02'
.\.venv\Scripts\python.exe -m scripts.simulate_scene --config configs/teapot.json --output $shot
```

[默认配置](../configs/teapot.json) 每隔 150 帧投放三颗球，共六批。900 帧以 30 FPS 播放，相邻帧推进 1/60 秒，呈现半速运动。每球 320 个表面三角形、162 个顶点。球间摩擦系数为 0.18，壶壁使用预览器的 0.32。调整 `start_frame` 可改变批次，帧号从 1 开始。缩短镜头时须同时移除超出末帧的批次。

每颗球只写一次初始 OBJ。MDD 从第 1 帧起写满整个时间轴，出场前重复初始姿态，球不参与求解且在 Blender 中隐藏。出场帧显示初始位置，下一帧开始运动。茶壶只写一次静态 OBJ。清单 `scene.json` 的 `static` 记录壶体和源文件摘要，`objects` 记录球、缓存路径和出场帧。建场无需访问原始模型或 NPZ。

### 3. 建场、审片与出片

```powershell
$blender = '.\build\blender-4.5.9-windows-x64\blender.exe'
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/build_scene.py -- "$shot/scene.json" --still 880
```

默认生成 `scene.blend`，上面的命令同时输出第 880 帧 PNG。附加 `--preview` 可渲染完整 540p 预览。每批出场时通过时间轴标记切换机位，随后向壶口推进。玻璃保留原网格，使用 1.46 折射率和 12 次透射反弹。为照亮壶内软球，关闭壶体的阴影射线可见性。重点检查第 1、75、150、151、451、751、880 帧的入画、碰撞、切镜和堆叠。调整比例或落球高度后需复查灯光与构图。

如需直接从配置开始仿真并生成预览和 1080p 视频，在准备好 NPZ 后运行 `python -m scripts.render_drop --config configs/teapot.json --hd`。复用已有工程出片和打包的方法见下文。

## 三球落地镜头

三颗半径 0.88 m 的球从同一高度自由下落。左侧蓝球柔软，中间橙球为标准硬度，右侧绿球较硬。用首次接触地面的压缩和后续回弹比较弹性。镜头不需要茶壶模型或预览窗口。

## 一条命令生成工程和视频

从仓库根目录运行。使用现有项目虚拟环境，CUDA 仿真需要 `requirements-cuda.txt` 中的依赖。Blender 脚本在 Blender 内部运行，已用 Windows 版 Blender 4.5.9 LTS 验证，无需在项目虚拟环境安装 bpy。

```powershell
.\.venv\Scripts\python.exe -m scripts.render_drop --hd
```

默认依次查找 PATH 中的 Blender 和本地 `build/blender-4.5.9-windows-x64/blender.exe`。其他安装位置可用 `--blender "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"` 指定。便携版、输出缓存和视频不随 Git 分发。无 CUDA 时可加 `--backend cpu`，建议先在配置副本中改用 80 面。Cycles 独立选择可用的 GPU，找不到时使用 CPU。

每次运行生成新的 `outputs/drop_日期_时间/`，也可用 `--output` 指定新目录。默认生成 960×540 的 `preview.mp4`，加 `--hd` 会重新打开保存的工程，额外生成 1920×1080 的 `scene.mp4`。不覆盖已有的非空仿真输出目录。

## 修改镜头

复制 [material_drop.json](../configs/material_drop.json)，用 `--config configs/my_drop.json` 指定副本。修改位置、初速度、硬度或时间步，需要重新仿真。只调整材质、灯光或相机时直接编辑已有工程。

| 字段 | 含义 |
|---|---|
| `spheres` | 每颗球有唯一英文 ID、世界位置、半径、硬度和 sRGB 色值。可加 `"velocity": [0, 0, 0]`，单位 m/s |
| `stiffness` | `soft`、`standard` 或 `firm`，决定仿真，不改变 Blender 着色 |
| `sphere_faces` | 80、320 或 1280。一次仿真全程使用同一拓扑 |
| `iterations`、`substeps` | 每个子步的迭代轮数和每个 1/60 秒物理步的子步数。默认 8 轮、2 个子步 |
| `frames`、`fps` | 输出帧数和帧率。150 帧以 30 FPS 播放，时长 5 秒 |
| `steps_per_frame` | 相邻缓存帧之间的完整物理步数。30 FPS 下填 1 为半速，填 2 为原速 |

第 1 帧是初始姿态，第 n 帧对应仿真时刻 `(n - 1) * steps_per_frame / 60` 秒。仿真采用 Y 轴向上、地面 y=0，导出时统一转为 Blender 坐标 `(x, -z, y)`。摄影棚按居中、沿 X 排列的三球构图，修改下落高度或布局后应重新检查取景。

## 分阶段运行

以下命令使用同一个新目录。把 `$blender` 换成本机可执行文件路径即可。

```powershell
$blender = '.\build\blender-4.5.9-windows-x64\blender.exe'
$shot = 'outputs/take02'
.\.venv\Scripts\python.exe -m scripts.simulate_scene --config configs/material_drop.json --output $shot
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/build_scene.py -- "$shot/scene.json" --still 47 --preview
& $blender -b --factory-startup "$shot/scene.blend" --python-exit-code 1 -P render/blender/render_video.py -- --samples 32
```

1. 仿真程序写出 `scene.json`、每颗球一个 `meshes/*.obj` 和一个 `cache/*.mdd`。OBJ 保存初始表面，MDD 按相同顶点顺序记录每帧坐标。MDD 使用大端 int32 帧数和顶点数，随后为 float32 时间表及逐帧 XYZ。无需导出内部四面体。
2. 建场脚本按 OBJ 点序建立网格，挂载 Mesh Cache，逐帧比对 Blender 求值与缓存，误差超过 0.00002 m 时停止。随后添加平滑细分、软胶材质、弧形背景、区域灯和跟随下落的摄影机。省略 `--still 47 --preview` 可仅生成工程。已有工程默认受保护，`--replace` 会从缓存重新建场并覆盖工程，不保留手工编辑。
3. 重新渲染修改后的工程时只运行最后一条命令。若 `scene.mp4` 已存在，在 `--samples 32` 后追加 `--output "$shot/revision.mp4"`。渲染脚本不会保存对工程设置的临时更改。

## 交付与检查

- 分享工程时至少复制 `scene.blend` 及其同级 `cache/` 目录。缓存用相对路径引用，单独复制 blend 文件会丢失动画。推荐同时保留 meshes、scene.json 以便重新建场。
- 时间轴拖到 1、47、80 帧检查初始位置、压缩和回弹。Mesh Cache 必须在 Subdivision Surface 之前，不要合并或重排基础网格的顶点。顶点使用世界坐标，无需再叠加质心平移或物理模拟。
- 工程保存为 1080p、96 采样的 PNG 序列设置。需要分帧交付时从 Blender 执行渲染动画，或运行 `& $blender -b "$shot/scene.blend" -a`，输出在镜头的 `frames/` 下。直接 MP4 路径默认使用 32 采样。
- 运行 `python -m pytest tests/test_render_drop.py -q` 检查导出器。Blender 侧的逐帧验证在每次建场时执行。
