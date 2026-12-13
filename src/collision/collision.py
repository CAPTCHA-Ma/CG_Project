import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None


def make_device_contact(sdf_query=None, k_floor=1000.0, k_sdf=2000.0):
    """
    构建用于 VBD_Solver 的 GPU 碰撞回调函数 (device_contact)。
    核心计算均在显存中通过 CuPy 执行，以规避主机与设备间的数据同步开销。

    参数:
        sdf_query: 角色1提供的 SDF 查询函数 (当前依赖 CPU 版 numpy)。
        k_floor: 地板碰撞刚度系数。
        k_sdf: SDF 碰撞刚度系数。

    返回:
        device_contact_callback: 符合求解器 GPU 接口规范的回调函数。
    """
    if cp is None:
        raise RuntimeError("必须安装 CuPy 才能启用 GPU 碰撞计算。")

    def device_contact_callback(x, vertices, previous, dt):
        count = len(vertices)
        
        # 在显存中初始化结果
        force = cp.zeros((count, 3), dtype=x.dtype)
        hessian = cp.zeros((count, 3, 3), dtype=x.dtype)

        # 1. GPU 地板碰撞计算
        y = x[vertices, 1]
        mask = y < 0.0
        if cp.any(mask):
            pen = -y[mask]
            force[mask, 1] += k_floor * pen
            hessian[mask, 1, 1] += k_floor

        # 2. SDF 碰撞兼容计算
        # 说明：鉴于角色1的 SDF 模块当前仅为 CPU 实现，此处需进行局部 Host-Device 同步。
        # 仅将当前批次的顶点数据拉取至主机进行查询，避免全量数据传输，查询后即刻将力与 Hessian 更新至 GPU 数组。
        if sdf_query is not None:
            x_cpu = cp.asnumpy(x[vertices])
            for idx in range(count):
                d, n = sdf_query(x_cpu[idx])
                if d < 0.0:
                    n_cp = cp.asarray(n, dtype=x.dtype)
                    force[idx] -= k_sdf * d * n_cp
                    hessian[idx] += k_sdf * cp.outer(n_cp, n_cp)

        # 3. 预留：空间哈希与球球碰撞加速接口
        # TODO: 在此处添加纯 GPU 的球球碰撞逻辑
        
        return force, hessian

    return device_contact_callback