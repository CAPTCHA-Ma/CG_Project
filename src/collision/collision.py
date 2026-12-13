import numpy as np


def _normalize(v):
    """把向量变成单位向量；如果长度接近 0，返回零向量。"""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.zeros(3, dtype=float)
    return v / n


def add_plane_collision(x, batch, solver, plane_y=0.0, k=1000.0, normal=(0.0, 1.0, 0.0)):
    """地板碰撞：点 x[i] 在平面下方时，给一个沿法线推出去的弹簧力。"""
    n = _normalize(normal)
    for i in batch:
        i = int(i)
        signed_dist = float(np.dot(x[i], n) - plane_y)
        if signed_dist < 0.0:
            pen = -signed_dist
            force = k * pen * n
            hessian = k * np.outer(n, n)
            solver.add_force_hessian(i, force, hessian)


def add_sdf_collision(x, batch, solver, query_sdf, k=2000.0):
    """茶壶 SDF 碰撞。约定 d < 0 表示在内部，n 是朝外法线。"""
    for i in batch:
        i = int(i)
        d, n = query_sdf(x[i])
        d = float(d)
        n = _normalize(n)
        if d < 0.0:
            pen = -d
            force = k * pen * n
            hessian = k * np.outer(n, n)
            solver.add_force_hessian(i, force, hessian)


def add_sphere_sphere_for_vertex(i, neighbors, x, radii, solver, k=1000.0):
    """球球排斥力：只处理当前顶点 i，避免并行冲突。"""
    i = int(i)
    for j in neighbors:
        j = int(j)
        if i == j:
            continue

        dx = x[i] - x[j]
        dist = float(np.linalg.norm(dx))
        if dist < 1e-12:
            continue

        r_sum = float(radii[i] + radii[j])
        pen = r_sum - dist
        if pen <= 0.0:
            continue

        n = dx / dist
        force_i = k * pen * n
        hessian = k * np.outer(n, n)
        solver.add_force_hessian(i, force_i, hessian)


def add_tangential_friction_for_vertex(
    i, x, x_prev, dt, contact_normal, solver, kf=50.0, eps=1e-12
):
    """简化摩擦：对当前顶点 i 加切向速度阻尼。"""
    i = int(i)
    n = _normalize(contact_normal)
    if np.linalg.norm(n) < 1e-12:
        return

    v = (x[i] - x_prev[i]) / dt
    v_normal = np.dot(v, n) * n
    v_tangent = v - v_normal

    if np.linalg.norm(v_tangent) < eps:
        return

    force = -kf * v_tangent
    hessian = kf * (np.eye(3) - np.outer(n, n))
    solver.add_force_hessian(i, force, hessian)


def compute_collision_and_friction(
    x, x_prev, dt, color_batch, solver, 
    sdf_query=None, neighbors=None, radii=None, 
    k_sdf=2000.0, k_sphere=1000.0, kf=50.0
):
    """
    角色3的统一交付接口（总插头）。
    角色2的求解器在每次迭代时，只需要调用这一个函数即可。
    """
    # 1. 处理静态茶壶（SDF）碰撞
    if sdf_query is not None:
        add_sdf_collision(x, color_batch, solver, sdf_query, k=k_sdf)

    # 2. 处理软球之间的碰撞
    if neighbors is not None and radii is not None:
        for i in color_batch:
            add_sphere_sphere_for_vertex(i, neighbors[i], x, radii, solver, k=k_sphere)

    # 3. 处理摩擦
    if sdf_query is not None and kf > 0.0:
        for i in color_batch:
            d, n = sdf_query(x[i])
            if d < 0.05: # 距离很近时加摩擦
                add_tangential_friction_for_vertex(i, x, x_prev, dt, n, solver, kf=kf)