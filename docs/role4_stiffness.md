# 触须球分区材料试验

沿用 [分散投放](role4_integrated.md) 的 0.74 m 外半径、0.79 倍球芯半径、320 根触须、4 层截面、密度、摩擦、壶壁接触参数、子步数和迭代轮数。只改弹性参数。C 组在第 900 帧后继续计算 360 帧，即 6 秒物理时间。比较材料时使用相同帧号。出场净空保护仍然生效，因此旧球堆得较高时，新球可能在更高的位置出场。

## 分区方式

`regional_material` 中 `core` 和 `tentacles` 分别给出 [μ, λ]。μ 控制剪切阻力，λ 影响体积变化的代价。前 1,280 个四面体构成内核和球壳，后 3,840 个来自触须挤出。每个单元存储相对 standard 的两个倍率。只修改弹性能、梯度、局部 Hessian 和与刚度相关的阻尼。质量由未缩放的静止体积计算。根部节点仍汇总两侧的贡献，沿用同一套 VBD 更新。省略分区配置时使用原有整球参数。

## 36 球试验

每组取前 4 批共 36 球，运行 200 帧。下表取第 200 帧。首批压缩率为前 9 颗球去除触须后的竖直跨度相对初始跨度的平均降幅，包含转动的影响。弯曲角取首批 2,880 根触须的第 95 百分位。间距为每颗球到最近邻球心的距离，汇总取中位数。它不等于表面缝隙宽度。

| 组 | 球芯 μ / λ | 触须 μ / λ | 首批压缩率 | 弯曲角 | 间距 | 最高球心 |
|---|---|---|---:|---:|---:|---:|
| A 原始 | 120 / 480 | 120 / 480 | 6.9% | 28.7° | 1.176 m | 3.32 m |
| B 统一调软 | 40 / 600 | 40 / 600 | 14.5% | 33.0° | 1.094 m | 2.32 m |
| C 分区 | 40 / 600 | 12 / 180 | 10.1% | 41.0° | 1.052 m | 2.64 m |
| D 更软 | 28 / 440 | 7 / 105 | 14.8% | 42.7° | 1.045 m | 2.68 m |

B 与 C 的球芯相同。单独软化触须后，触须弯曲增加，最近邻球心更近，但第 200 帧首批球芯压缩率减小。D 同时改变两处参数，仅用作小规模探索。对比短片将各组第 5 号球和第 32 号球平移到四列并重新着色，其余球和茶壶隐藏，轨迹来自完整的 36 球场景。174 至 200 帧按 12 fps 回放。

## 216 球整壶

| 组与帧 | 壶口下方球心数 | 最高球心 | 最近邻中位数 | 首批球芯压缩率 | 首批弯曲角 P95 | 壶壁负距离点占比 | 最深嵌入 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A 900 | 167 | 14.49 m | 1.179 m | 9.3% | 29.7° | 0.96% | 7.5 cm |
| B 900 | 216 | 4.20 m | 1.065 m | 16.1% | 47.2° | 2.83% | 14.9 cm |
| C 900 | 216 | 5.27 m | 1.032 m | 15.7% | 46.9° | 2.60% | 9.6 cm |
| C 1260 | 216 | 3.68 m | 1.045 m | 15.1% | 48.9° | 3.10% | 10.6 cm |

两组新材料在第 900 帧都消除了高出壶口的球柱。B 的堆积高度较低，C 在相同时间保留更多层次，最近邻间距更小，壶壁最大嵌入量也较小。C 组第 900 帧的平均竖直速度仍约为 −0.13 m/s，第 1260 帧约为 −0.013 m/s，按最后十个物理步的球心位移估算。不能将 C 组第 1260 帧的额外沉降全部归因于材料。

B、C 两组所有输出帧的最小 J 分别为 0.09995、0.09993。触须没有缩短，密度和近邻数上升也伴随局部穿插。表中的壶壁数据来自细分前的表面顶点，表示 SDF 的负距离，不能视作精确三角面穿透。另以 162 个根部点和原始 320 个球芯基面近似球芯边界，逐顶点检查是否落入相邻球芯。C 在第 900 帧检出 32 次，第 1260 帧检出 47 次。该抽查不涵盖触须之间、棱与棱之间的相交。尚未达到无穿插的精度。

Blender 已逐帧核对 B 组 216 × 900 帧、C 组 216 × 1,260 帧的 MDD。整壶对照使用相同机位和画幅。C 组 4K 图取第 900 帧，使用收尾机位、二级有限细分与 160 采样。未做额外表面内收，玻璃底部仍可看到局部红色接触斑点。

## 直接渲染 C 组现有缓存

本机工程在 `E:\CG_Project_Render\outputs\stiffness\full_flex`。已有后台任务时只需查看 `film/progress.txt`，无需打开 Blender。预览为 `film/C_preview.mp4`，正式版合成并校验后保存为 `film/C_4K.mp4`。二者均为 42 秒无声视频，使用工程中的动画相机。不要移动工作目录内的 `scene.blend`、`scene.json` 和 `cache`。

本机的 `film/Pause_4K.cmd` 会创建暂停标志，当前帧保存后生效。等进度显示已暂停后，再运行 `film/Resume_4K.cmd` 继续渲染。重启电脑或意外退出后也可使用续渲脚本。已完成的帧保留在 `film/4k`，未写完的帧以 `.part.png` 结尾。每 90 帧重新启动一次 Blender 释放内存，出错时分段最多尝试三次。输出盘余量不足时会暂停。调整灯光、镜头或渲染参数后请使用新的工程副本和空的输出目录，避免混用不同版本的帧。

下列命令可在项目根目录重新执行。同一工程同时只启动一份正式渲染任务。

```powershell
$blender = '.\build\blender-4.5.9-windows-x64\blender.exe'
$shot = 'E:/CG_Project_Render/outputs/stiffness/full_flex'
& $blender -b --factory-startup "$shot/scene.blend" --python-exit-code 1 -P render/blender/render_take.py -- "$shot/film/preview" --preview
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/encode_take.py -- "$shot/film/preview" "$shot/film/C_preview.mp4" --preview
.\.venv\Scripts\python.exe -m scripts.render_c_film "$shot/scene.blend" --blender $blender
```

预览以 960 × 540、12 采样、一级细分输出每第三帧，按 10 fps 编码。正式版逐帧以 3840 × 2160、160 采样和二级细分渲染，使用 20 次最大反弹和 16 次透射反弹。通过 Blender 视频序列编辑器按 30 fps 合成 H.264，读取成片检查分辨率、帧率和帧数。PNG 已经应用 AgX，合成阶段使用 Standard，避免重复色调映射。所有参数修改均在内存中进行。

## 复测

在项目根目录执行。选择 E 盘的新目录，已有的烘焙不会被覆盖。A 组也可以直接省略 `regional_material`，实际对照采用此方式。完整场景使用旧版的 `vbd_spread` 作为 A 组。

```powershell
$py = '.\.venv\Scripts\python.exe'
$blender = '.\build\blender-4.5.9-windows-x64\blender.exe'
$root = 'E:/CG_Project_Render/outputs/stiffness_take02'
& $py -m scripts.compare_stiffness $root --bake configs/teapot_spread.json
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/compare_stiffness.py -- $root --video
& $py -m scripts.simulate_scene --config configs/teapot_flex.json --output "$root/full_flex"
$uniform = Get-Content -Raw configs/teapot_flex.json | ConvertFrom-Json
$uniform.frames = 900
$uniform.regional_material.tentacles = $uniform.regional_material.core
$uniform | ConvertTo-Json -Depth 8 | Set-Content -Encoding ascii "$root/uniform.json"
& $py -m scripts.simulate_scene --config "$root/uniform.json" --output "$root/full_uniform"
foreach ($name in 'full_uniform','full_flex') {
    & $py -m scripts.measure_tentacles "$root/$name"
    & $blender -b --factory-startup --python-exit-code 1 -P render/blender/build_scene.py -- "$root/$name/scene.json" --still 900
}
$baseline = 'E:/CG_Project_Render/outputs/vbd_spread'
& $py -m scripts.compare_stiffness $root --shots $baseline "$root/full_uniform" "$root/full_flex" --frame 900 --count 216 --sdf assets/processed/teapot_large.npz
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/compare_stacks.py -- $root "$baseline/scene.blend"
```
