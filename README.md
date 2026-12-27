# VBD 弹性体仿真与渲染项目（CG_Project）

玻璃茶壶主镜头分 24 批投放 216 颗软球。每颗球的 320 根触须和球芯共享四面体网格，由 VBD 联合求解。见[触须球实验与复现命令](docs/role4_integrated.md)、[光滑球与 Blender 制片指南](docs/role4_render.md)及[VBD 对比实验与性能评测](docs/presentation_experiments.md)。

## 项目简介

本项目为计算机图形学课程项目，围绕 SIGGRAPH 2024 论文 **Vertex Block Descent (VBD)**（Chen et al., 2024）进行物理仿真管线复现与渲染演示制作。项目涵盖从几何四面体预处理、基于图着色的 GPU 并行弹性体求解、多体碰撞与摩擦处理、对比基准实验，到实时交互预览与 Blender 离线影视级渲染的完整工作流。

---

## 核心模块与技术内容

1. **几何预处理与并行拓扑**
   - **四面体网格化**：将高模静态表面网格（如犹他茶壶、软球等）转换为高质量四面体网格，预计算每个四面体的静息形状矩阵 $D_m^{-1}$ 与静息体积 $W$。
   - **图着色（Graph Coloring）**：基于顶点邻接关系进行贪心图着色，将互不共四面体的顶点划分至同一并行批次，避免并发写冲突。
   - **静态障碍物 SDF 碰撞场**：将复杂静态障碍物网格离线体素化为 3D 有符号距离场（SDF），提供 $O(1)$ 三线性插值查询接口 `query_sdf(x)`（返回距离 $d$ 与梯度法线 $\nabla d$）。

2. **VBD 核心弹性求解器**
   - **隐式欧拉变分求解**：在惯性/外力预测位置 $\tilde{x}$ 的基础上，按图着色批次并行更新顶点；针对每个顶点累加相邻四面体能量并求解 $3 \times 3$ 局部线性系统 $H_i \Delta x_i = -g_i$。
   - **本构模型与数值稳定性**：实现 **Stable Neo-Hookean** 弹性势能的一阶梯度 $g_i$ 与二阶 Hessian $H_i$、Rayleigh 阻尼项，以及四面体翻转保护与 Hessian 半正定/正定（SPD）修正。
   - **导数验证**：通过有限差分（Gradient / Hessian Check）单元测试验证弹性、碰撞与摩擦能量导数实现的正确性。

3. **多体碰撞、摩擦与对比基准**
   - **碰撞检测加速**：采用**空间哈希网格（Spatial Hash Grid）+ 表面代理球（Proxy Spheres）**实现高效的多球邻域碰撞检测。
   - **碰撞与库仑摩擦势能**：构造静态障碍物 SDF 碰撞惩罚势能、软球间排斥势能以及论文中的库仑摩擦近似势能，并统一提供梯度 $g_c$ 与 $3 \times 3$ Hessian $H_c$ 注入求解器。
   - **算法对比基准**：在同一测试场景与网格上实现简化版显式积分及 XPBD 对照求解器，对比大时间步长下的数值稳定性、收敛性与性能表现。

4. **实时交互预览与 Blender 离线渲染**
   - **实时交互预览器**：构建支持暂停、单步调试、网格线框显示、鼠标交互施力/拖拽以及软硬材质参数调节的实时可视化窗口。
   - **表面网格序列导出**：在仿真过程中剔除内部四面体，仅将物体表面三角形网格高效导出为带帧号序列的 `.obj` 文件。
   - **离线渲染制片**：将导出的网格序列导入 Blender，为静态茶壶配置透明玻璃材质、为弹性软球配置高饱和果冻/硅胶次表面散射材质，结合多机位运镜完成主片与对比视频合成。

---

## 预期演示内容

- **主演示场景**：多个彩色弹性软球成批落入透明玻璃犹他茶壶中，展现剧烈挤压、堆叠、回弹与摩擦滑动效果。
- **技术对比演示**：在相同大时间步长 $\Delta t$ 条件下，同屏对比传统显式积分 / 低迭代 XPBD 与 VBD 的稳定性与形变恢复表现。
- **经典稳定性复现**：将完整网格的所有顶点位置随机打乱为噪声状态后启动仿真，展示 VBD 在数帧内自动收敛还原为完好模型的能力。
- **实时交互 Demo**：通过交互预览窗口现场拖拽或发射软球撞击障碍物，直观验证实时物理求解效果。

---

## 目录结构

```text
CG_Project/
├── assets/
│   ├── raw/            # 原始静态美术模型与参考网格（如茶壶、球体 .obj）
│   └── processed/      # 预处理生成的四面体网格数据（.npz）与 3D SDF 体素场（默认忽略大文件）
├── configs/            # 仿真场景、物理材质参数及实验配置文件
├── docs/               # 技术文档、公式推导笔记与实验记录
├── outputs/            # 固定 OBJ、MDD 缓存、性能日志与成片（默认忽略大文件）
├── render/
│   └── blender/        # Blender 工程文件、材质节点设置、灯光与导入渲染脚本
├── scripts/            # 预处理、批量仿真、对比基准与序列导出入口脚本
├── src/
│   ├── baselines/      # 显式积分与 XPBD 等对照基准求解器实现
│   ├── collision/      # 空间哈希网格、代理球碰撞检测、SDF 碰撞与库仑摩擦势能模块
│   ├── geometry/       # 四面体网格预处理、图着色批次生成与 3D SDF 构建/查询模块
│   ├── io/             # 表面顶点 MDD 动画缓存导出
│   ├── solver/         # VBD 主求解循环、Stable Neo-Hookean 本构模型、阻尼与 SPD 修正
│   └── viewer/         # 实时交互调试与可视化预览窗口
├── tests/              # 单元测试（有限差分梯度/Hessian 校验、SDF 查询与碰撞测试等）
├── .gitignore          # Git 忽略规则配置
└── README.md           # 项目说明文档
```

---

## 整体管线概览

```text
assets/raw (原始模型)
    │
    ▼
src/geometry (四面体化 / 图着色 / 3D SDF 生成) ──▶ assets/processed
                                                        │
                                                        ▼
src/solver + src/collision (VBD 弹性求解与多体碰撞/摩擦)
    ├──▶ src/viewer (实时交互调试与施力预览)
    └──▶ src/io (固定 OBJ + MDD) ──▶ outputs/ ──▶ render/blender (离线材质与动画渲染)
```

---

## 参考文献

1. Anka He Chen, Ziheng Liu, Yin Yang, and Cem Yuksel. **Vertex Block Descent**. *ACM Transactions on Graphics (SIGGRAPH)*, 2024.
2. Breannan Smith, Fernando de Goes, and Theodore Kim. **Stable Neo-Hookean Flesh Simulation**. *ACM Transactions on Graphics*, 2018.
