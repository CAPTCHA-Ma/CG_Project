# 方案二实测 · 216 球与动态触须

测试机为 RTX 4070 SUPER 12 GB、32 GB 内存，Blender 4.5.9 LTS、Cycles OptiX。数值为本机单轮结果，耗时不含开发和调试。

## 结果

主体使用大壶 gel 配置，320 面、每球 162 个表面顶点，24 批、216 球、900 帧，3 次迭代、2 子步、每帧模拟 1/60 秒。VBD 仿真及主体 OBJ/MDD 导出耗时 255.57 秒。额外以末帧各球中心重新放置零初速的未变形球做密堆压力测试。预热 3 帧后计时 15 帧，80、320、1280 面的单帧中位数分别为 341、343、380 ms。重新放置会有初始重叠，仅比较吞吐。只有 320 面执行了本次完整投放。

触须测试读取相同的 320 面主体缓存。每档独立进程，在第 841 帧预热 6 步后计时第 841–900 帧，含单帧上传和 CUDA 同步，不含载入和 MDD 写入。

| 每球引导数 × 节点 | 接触 | 中位 ms | P95 ms | CuPy 池 MiB | 末帧尖端偏离 P95 |
|---|---|---:|---:|---:|---:|
| 100 × 5 | 开 | 7.25 | 9.10 | 213 | 146.8 mm |
| 162 × 6 | 关 | 2.95 | 3.42 | 59 | 10.0 mm |
| 162 × 6 | 开 | 7.88 | 9.13 | 345 | 141.5 mm |
| 200 × 8 | 开 | 8.70 | 12.76 | 430 | 127.7 mm |

CuPy 池是进程分配器保留量，不是整卡峰值。计时窗口不含前段运动历史。各档节点半径相同，节点数增多也会改变采样密度。关闭接触仍有惯性与形状恢复。

推荐的 162 × 6 档对应每球一个顶点一根引导，共 34,992 根、209,952 节点。另从第 1 帧独立执行到第 900 帧，计算 21.20 秒，读回与 MDD 写入循环 2.17 秒，触须缓存 1,282,828,320 字节。分批加入时有首次内核编译、分配等开销，完整运行的池保留量约 1856 MiB。未计入初始化、预热、最后关闭文件和统计。

- 末帧尖端相对跟随法线的静息曲线偏离 P95 为 141.5 mm。固定底座并关闭接触再推进 30 步后，尖端残差 P95 为 0.78 mm。这里包含方向改变，不能解释为压缩量、接触力或弯曲角。平滑弯曲项也会略微拉直预弯的中间节点。
- 末帧段长相对误差最大约 0.00074%。174,960 个自由节点中 53 个落在负 SDF 区域。跨球节点间距小于 45.9 mm 的有 1,708 对，其中小于 23 mm 的有 2 对。接触直径 46 mm。未计算同球触须的自碰撞、连续线段碰撞或触须反推主体。
- 以边中点、面重心插值得到每球 962 根，共 207,792 根。1080p、32 采样第 900 帧曲线和主体准备约 2.20 秒，Cycles 渲染及 PNG 保存 4.68 秒。只对引导做碰撞，插值曲线可能穿插。当前渲染器用于逐帧基准，未做整片 Cycles 渲染。

## 方法与边界

球体先离线烘焙。每个缓存采样执行一次位置约束求解，根部钉在变形网格内侧。链带有阻尼、惯性、预弯恢复和段长约束。壶壁以静息尖端处的 SDF 局部切平面近似，邻球使用最近其他球心对应网格的最近顶点及其法线，跨球触须节点使用 GPU 空间哈希。末次段长修正可能重新引入少量重叠。此方案适合验证单向耦合成本，不能视作完整触须 FEM。320 面球在强撞击下有局部尖峰，密堆后高度也低于原来的 80 面版，正式制片前要复核主体质量。

每球一个触须 MDD，局部第 1 帧对应主体清单的 start_frame，点序为引导编号优先、根到尖次之。专用渲染脚本要求 162 根与 162 个主体顶点一一对应。其他数量通过斐波那契方向与初始三角面相交确定根部，仅用于计时。

## 复测

按 [制片指南](role4_render.md) 准备 teapot_large.npz。从仓库根目录执行，使用新的输出目录。建议预留 3 GB 空闲空间。

```powershell
$py = '.\.venv\Scripts\python.exe'
$blender = '.\build\blender-4.5.9-windows-x64\blender.exe'
$shot = 'outputs/guide320_repeat'
& $py -m scripts.simulate_scene --config configs/teapot_guide320.json --output $shot
foreach ($faces in 80,320,1280) {
    & $py -m scripts.benchmark_guides $shot --body-faces $faces --window 15
}
& $py -m scripts.benchmark_guides $shot --guides 100 --nodes 5
& $py -m scripts.benchmark_guides $shot --no-contact
& $py -m scripts.benchmark_guides $shot
& $py -m scripts.benchmark_guides $shot --guides 200 --nodes 8
& $py -m scripts.benchmark_guides $shot --export "$shot/strands"
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/benchmark_guides.py -- $shot --frame 900 --samples 32
& $blender -b --factory-startup --python-exit-code 1 -P render/blender/guide_closeup.py -- $shot
```

近景视频只显示第 5、14、23 号球，读取完整多球求解结果的第 70–189 帧，15 FPS 慢放。左侧跟随法线，右侧使用物理解算引导，橙色表示相对静息尖端偏离至少 0.12 m。白线标记内底高度。隐藏球仍参与仿真。
