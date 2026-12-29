# 玻璃茶壶中的四面体触须球

保持触须几何不变，单独调节球芯与触须材料的结果见[分区刚度对照试验](role4_stiffness.md)。以下为原始材料基线。

## 如何复现

先按 [README](../README.md) 安装基础依赖和 CUDA 依赖。从仓库根目录执行以下 PowerShell 命令，将 `$blender` 设为 Blender 4.5 可执行文件的实际路径。正式模型 `assets/raw/teapot.obj` 已随仓库提供。下例生成 A 组基线，最终主镜头采用[分区刚度实验中的 C 组](role4_stiffness.md)。

```powershell
$python = '.\.venv\Scripts\python.exe'
$blender = '.\build\blender-4.5.9-windows-x64\blender.exe'
$shot = 'outputs/vbd_spread'
if (!(Test-Path assets/processed/teapot_large.npz)) {
    & $python -m scripts.prepare_teapot --scale 7 --resolution 128 --output assets/processed/teapot_large.npz
}
& $python -m scripts.simulate_scene --config configs/teapot_spread.json --output $shot
& $python -m scripts.measure_tentacles $shot
& $python -m scripts.measure_tentacles "$shot/cache/jelly_005.mdd"
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/build_scene.py -- "$shot/scene.json" --still 900
```

烘焙需空目录。每颗球生成一份固定 OBJ 和一个大端 MDD。只输出表面点，不输出四面体内部节点。216 个 MDD 共约 9.34 GB。整个目录一起移动，保留 `scene.blend` 旁的 `cache`。建场先将 Blender 逐帧求值与 MDD 对比，逐坐标容差为 0.00002 m，再加入细分和材质。重打光、改相机、重新渲染无需再次仿真。

## 几何与接触

- `sphere_faces=320` 指球芯基面数。内核、外壳与每根触须共享节点。每个基面沿径向挤出四层逐渐收窄的三棱柱，每层分成三个四面体。每球共 4,165 个物理顶点和 5,120 个四面体。封闭表面含 4,002 点和 8,000 个三角形。另支持 80 个基面的低分辨率测试。
- 标准材料使用稳定 Neo-Hookean 弹性模型，μ=120、λ=480。沿用项目的图着色 VBD 求解器、CUDA 融合批处理和局部反转保护。每 1/60 秒分 4 子步，每子步 5 轮迭代。30 fps 下以半速回放，900 帧长 30 秒。
- 跨球接触使用项目的表面代理球。触须的各层表面点也参与接触。茶壶使用静态 SDF。为避免细小单元在壶壁滑动时产生尖峰，触须场景使用 `min_j=0.10`、壶壁惩罚刚度 350、滑动正则速度 0.15 m/s，并在局部 Hessian 中冻结摩擦分母。其他场景沿用原参数。此处属于复现实验的数值选择，不能据此认为精确复刻了论文碰撞算法。
- 每 34 帧一批 9 颗，按方阵、圆环、错开 20° 的圆环循环。球间摩擦系数 0.06。首批按配置的 `first_height` 出场，其余批次从 12.4 m 开始检查净空。若旧球仍占据投放位置，新球上移到距旧球最高点至少 0.05 m，位移记在 `scene.json` 对应的 `release_lift`。出场前球隐藏且不参与求解。
- `teapot_integrated.json` 用半径 0.84 m 的球做压力测试。前期发现中心列堆积过高。主镜头 `teapot_spread.json` 将半径调整为 0.74 m，给偏离中心的球增加向外的初速度，使其在自由落体 0.69 秒后接近距轴线 3.32 m 的壶口区域。后续轨迹仅由求解器决定。
- `quality.csv` 每帧对所有已出场球的全部四面体记录 J 的极值、总体积相对静止体积的比例、最大轴向跨度、耗时和 CuPy 内存池大小。J 为当前有向体积与静止体积之比。非有限值或 J ≤ 0 会停止导出。该检查针对输出帧，不能检测全部子步中的穿插。
- `jelly_005_bending.csv` 用四个截面中心构造首段与末段方向，记录夹角百分位、弯曲超过 30° 的触须数及球的竖直跨度。整体转动不会改变这个夹角。跨度包括触须，不能当作球芯应变或直接受力值。
- `stack.csv` 以球芯表面顶点的均值近似球心，按 8.68 m 的壶口高度统计球心数量。单独跟踪首批 9 颗球的球芯竖直跨度与触须弯曲。此处只按球心高度计数，无法证明整颗球都在壶内。
- 没有同一球上各触须间的自碰撞。离散代理和有限刚度允许局部穿插。玻璃的阴影光线使用带色透射近似，触须根部到末端的渐变绑定在网格顶点上。主场景仅在渲染时有限细分一级，关闭极限曲面计算以降低内存占用。

## 基线结果

RTX 4070 SUPER 12 GB、32 GB 内存、Blender 4.5.9。两次均烘焙 216 颗球、900 帧，逐帧通过 Blender 缓存校验。累计 899,640 个物理顶点、1,105,920 个四面体、69,120 根触须。下表取第 900 帧，最小 J 统计整个序列。

| 场景 | 壶口以下球心数 | 最高球心 | 首批球芯平均高度相对初始值 | 全程最小 J |
| --- | ---: | ---: | ---: | ---: |
| 压力测试 | 132 | 17.71 m | 88.4% | 0.09993 |
| 分散投放 | 167 | 14.49 m | 90.7% | 0.09994 |

分散投放烘焙约 700 秒。CuPy 内存池峰值 1,828 MiB，Python 进程工作集峰值约 2,173 MiB。两张 3840×2160 试片采用 OptiX、160 采样、二级有限细分、20 次最大反弹和 16 次透射反弹。试渲染阶段 Blender 工作集峰值约 12,495 MiB，每两秒采样的整卡显存最高约 6,165 MiB。并发程序会影响这些读数。保存的工程默认采用 1080p、96 采样和一级渲染细分。

分散投放第 5 号球含触须高度从 1.468 m 降至 1.069 m。末帧首批 2,880 根触须中有 136 根弯曲超过 30°。按原始表面点重新查询壶体 SDF，末帧约 0.96% 的点落在负距离区，最深约 0.075 m。仍有 49 颗球的中心高于壶口，堆积尚未完全沉降。

## 三球接触特写

用较密的方阵单独观察正面挤压。该对照取半径 0.91 m、球间摩擦系数 0.18，限制在前 189 帧。它与长镜头使用相同的网格与求解流程。只显示第 5、14、23 号球，隐藏其余球及壶体，用平面标示壶底，分色突出触须交错。保留实际缓存坐标。70 至 189 帧按 24 fps 播放，共 5 秒。

```powershell
$detail = 'outputs/contact_take02'
& $python -m scripts.simulate_scene --config configs/teapot_contact.json --output $detail
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/integrated_closeup.py -- $detail --samples 56 --video
& $python -m scripts.measure_tentacles "$detail/detail/cache/jelly_005.mdd"
```

输出为 `detail/contact.blend` 与 `detail/contact.mp4`。特写使用二级细分。第 85 帧第 5 号球的 320 根触须中有 24 根弯曲超过 30°，第 95 百分位约为 37.7°。
