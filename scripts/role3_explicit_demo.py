import numpy as np

def run_explicit(k=50000.0, dt=1.0 / 30.0, steps=60):
    x = 1.0
    v = 0.0
    max_abs_x = abs(x)
    for _ in range(steps):
        # 显式欧拉：大时间步长下极不稳定
        v += dt * (-k * x)
        x += dt * v
        max_abs_x = max(max_abs_x, abs(x))
        if abs(x) > 1e6:
            break
    return x, max_abs_x

def run_implicit(k=1000.0, dt=1.0 / 30.0, steps=60):
    x = 1.0
    v = 0.0
    max_abs_x = abs(x)
    for _ in range(steps):
        # 隐式欧拉：无条件稳定（这就是 VBD 稳定的基础）
        x_new = (x + dt * v) / (1.0 + dt * dt * k)
        v_new = (x_new - x) / dt
        x, v = x_new, v_new
        max_abs_x = max(max_abs_x, abs(x))
    return x, max_abs_x

if __name__ == "__main__":
    x_exp, max_exp = run_explicit()
    x_imp, max_imp = run_implicit()

    print(f"显式积分 60 帧后位置: {x_exp}")
    print(f"显式积分最大绝对值: {max_exp} ")
    print(f"隐式积分 60 帧后位置: {x_imp}")
    print(f"隐式积分最大绝对值: {max_imp} ")