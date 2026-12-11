# 角色3碰撞模块接口约定

## 1. 求解器需要提供 (角色2看这里)
`solver.add_force_hessian(i, force, hessian)`
- `i`: 顶点编号
- `force`: 3 维向量，表示“广义力”，即 -∂E/∂x (注意符号约定，若是梯度请加负号)
- `hessian`: 3×3 矩阵，表示能量二阶导近似

## 2. 角色1的 SDF 查询约定 (角色1看这里)
`d, n = query_sdf(x)`
- `d < 0` 表示点在茶壶内部
- `n` 必须是朝外的单位法线

## 3. 角色3已实现的 API
```python
add_plane_collision(x, batch, solver, plane_y=0.0, k=1000.0)
add_sdf_collision(x, batch, solver, query_sdf, k=2000.0)
add_sphere_sphere_for_vertex(i, neighbors, x, radii, solver, k=1000.0)
add_tangential_friction_for_vertex(i, x, x_prev, dt, contact_normal, solver, kf=50.0)