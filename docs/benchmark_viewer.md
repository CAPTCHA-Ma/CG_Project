# VBD 场景性能基准

在仓库根目录运行。默认固定重力、初态和材质，每步 1/60 秒、两轮 VBD 迭代。三球场景沿用预览器默认布局，单球场景仅保留其中的第一个球。每种配置先预热再重置，首次编译和网格构建耗时不计入结果。

```powershell
# 两种场景、三个分辨率、每组 90 个物理步
.\.venv\Scripts\python.exe -m scripts.benchmark_viewer --backend both --scene both --output outputs/g01_headless.json

# 实际 Polyscope 窗口，每个后端记录 120 个帧间隔
.\.venv\Scripts\python.exe -m scripts.benchmark_viewer --window --backend both --faces 80 --frames 120 --output outputs/g01_window.json
```

`--faces` 可选择每球 80、320、1280 面中的任意组合。`--steps` 控制无窗口采样长度。`--frames` 控制窗口采样长度。CPU 无窗口模式无需安装 Polyscope 或 CuPy。请求 CUDA 而设备不可用时，JSON 的 `skipped` 会记录原因。

## 比较球间碰撞代理

默认使用自适应代理。每个代理的半径取静息表面平均邻边长的 0.65 倍，沿变形后的表面法线内缩 0.53 倍。两者差值提供约 0.12 倍局部边长的接触余量。顶点代表面积取相邻三角形面积的三分之一之和。面积相对 42 顶点球的平均面积归一化后取 0.75 次幂，两端权重的几何平均用于缩放接触刚度。该指数由双球试验选定，用于缓和高密度网格法向支撑力的下降。

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_viewer --proxy-model legacy --output outputs/g04_legacy.json
.\.venv\Scripts\python.exe -m scripts.benchmark_viewer --proxy-model adaptive --output outputs/g04_adaptive.json
.\.venv\Scripts\python.exe -m scripts.benchmark_proxies --output outputs/g04_curves.json
```

预览器也可用 `--proxy-model legacy` 切换。双球报告覆盖等半径与异半径，包含静态压缩的间隙和合力曲线，以及自由正碰与擦碰的逐步采样。表面沿两球中心连线投影所得的重叠量用作穿透指标。它是几何近似，力则是在每步结束的位置快照重新计算的法向合力。回归测试在 0.09 m 名义重叠时检查正向和斜向接触，在 0.20 m 名义间隙时检查分离。实际误差随网格、朝向、速度和变形而变化。

## 如何读结果

| 字段 | 测量范围 |
| --- | --- |
| `search_ms` | 预测代理位置、包围盒筛选、空间哈希与接触回调构造 |
| `contact_ms` | 每步所有颜色批次的接触回调耗时。CPU 后端包含地面接触。CUDA 通过事件统计球间及静态 SDF 回调，地面计算计入 `solver_ms` |
| `solver_ms` | 各软体的 VBD 调用总耗时，已包含 `contact_ms`。CUDA 路径还包含批次内已有的数据传输，并通过求解器返回前的有效性检查完成同步 |
| `readback_ms` | CUDA 求解完成后的整组物理位置与速度回读。当前预览器用完整状态计算交互及质心 |
| `surface_ms` | 在主机上从物理状态提取供预览使用的表面位置和速度 |
| `total_ms` | 完整物理步耗时，包含上述子项和其他调度成本 |
| `window.frame_ms` | 窗口回调之间的时间，包含绘制、等待和物理计算 |
| `window.viewer_sync_ms` | 预览器向 Polyscope 更新状态的耗时，已包含在对应的帧间隔内 |

时间分项给出样本数、平均值、P95 和最大值。回调计时及接触计数本身会增加少量开销，比较改动前后应使用相同采样配置。

- `candidate_pairs` 按有向邻接计数，一对跨物体代理通常贡献两个方向，每个物理步计一次。
- `active_pairs` 统计本步实际提交法向接触力的次数，包含两个方向及各轮迭代中的重复提交。它与候选对数的采样频率不同。
- `batch_position_readbacks` 统计 CUDA 颜色批次为 CPU 接触回调回读当前位置的次数。每个软体开始求解时的上一步位置回读与求解结束后的状态回读单独于该计数。为划分接触时段，基准在设备上统计地面接触顶点，各批次的计数汇总后每个软体回读一次标量。
- `free_fall` 没有地面接触、候选或球间响应。`interbody_contact` 至少有一次球间响应，允许同一步也有地面接触。`ground_only` 只有地面响应。`candidates_only` 有候选但未产生响应。这些分组彼此独立，空组的统计值为 `null`。
- 窗口模式按现有控制器实际推进，单独报告 `fps` 和 `physics_steps_per_second`。窗口帧开销不计入无窗口物理时间。

下面是 JSON 的字段示例，省略其他统计项。完整本机样本由上面的命令输出。

```json
{
  "backend": "cpu",
  "scene": "three",
  "faces_per_ball": 80,
  "dt_seconds": 0.016666666666666666,
  "iterations": 2,
  "physics_steps": 90,
  "physics": {
    "all": {
      "total_ms": {"samples": 90, "mean": 11.0, "p95": 16.0, "max": 18.0}
    }
  }
}
```

## G01 三球场景球间回调迁移对比（Issue #5）

```powershell
python scripts/role3_three_ball_gpu_benchmark.py --faces 80 320 1280 --warmup-steps 35 --steps 90 --output outputs/role3_viewer_g01.json
```

两组均使用 CUDA VBD、GPU 地面接触、预览器默认三球布局和材质、自适应代理及相同的 CPU 空间哈希。步长 1/60 秒，每步两轮。每组预热 35 步后重置，再记录 90 步。host 使用预览器原有的 CPU 球间回调，device 使用 CUDA 预览器当前默认的 GPU 球间回调。两组球间刚度均为 650，沿用预览器的几何平均权重和零球间摩擦。此对比不涉及 SDF、非零球间摩擦或窗口绘制。无 CUDA 时脚本在 JSON 中标注跳过原因。

实测环境为 Windows 11、i5-12600KF、RTX 4070 SUPER、驱动 621.47、Python 3.12.7、CuPy 14.3.0。下表时间单位为毫秒，除 P95 外均为每步均值。

| 每球面数 | 球间回调 | 搜索及准备 | 球间回调耗时 | 整步 | 整步 P95 | 自由落体整步 | 球间接触整步 | 批次位置回读次数 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | host | 1.110 | 0.153 | 26.079 | 33.722 | 23.37 | 30.73 | 6.93 |
| 80 | device | 1.250 | 7.502 | 33.896 | 57.343 | 23.72 | 54.25 | 0.00 |
| 320 | host | 3.109 | 0.339 | 33.119 | 42.028 | 27.64 | 38.33 | 10.00 |
| 320 | device | 3.342 | 10.249 | 40.267 | 61.439 | 26.71 | 57.25 | 0.00 |
| 1280 | host | 12.524 | 1.346 | 52.252 | 85.807 | 34.72 | 65.62 | 14.62 |
| 1280 | device | 13.153 | 14.391 | 61.349 | 101.981 | 32.56 | 85.08 | 0.00 |

三档每组均有 12 步自由落体，球间接触分别为 26、37、47 步。两条路径的每步平均有向候选数分别为 2.111、6.356、43.911，有效接触提交次数分别为 3.700、11.211、76.578，均含双向贡献，后者还包含重复迭代。完整 JSON 按阶段给出样本数、均值、P95、最大值和表面回传统计。

搜索及准备包含回调构建，device 还包含邻接上传和同步。host 用主机计时器统计球间回调，device 用 CUDA Event 统计球间计算及与地面贡献相加的时间。两者均嵌套在求解时间内。计数和计时有额外开销，端到端比较以整步时间为准。本次设备路径消除了颜色批次位置回读，整步均值仍分别增加 30.0%、21.6%、17.4%。步末状态回读仍保留。
