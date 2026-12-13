import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.collision.collision import (
    add_plane_collision,
    add_sdf_collision,
    add_sphere_sphere_for_vertex,
    add_tangential_friction_for_vertex,
)

class MockSolver:
    def __init__(self, n_vertices):
        self.force = np.zeros((n_vertices, 3), dtype=float)
        self.hessian = np.zeros((n_vertices, 3, 3), dtype=float)

    def add_force_hessian(self, i, force, hessian):
        i = int(i)
        self.force[i] += np.asarray(force, dtype=float)
        self.hessian[i] += np.asarray(hessian, dtype=float)

def test_plane_pushes_vertex_up():
    x = np.array([[0.0, -0.1, 0.0]])
    solver = MockSolver(1)
    add_plane_collision(x, [0], solver, plane_y=0.0, k=1000.0)
    assert solver.force[0, 1] > 0.0
    assert solver.hessian[0, 1, 1] > 0.0

def test_sdf_pushes_vertex_out():
    x = np.array([[0.0, 0.0, 0.0]])
    solver = MockSolver(1)
    def fake_sdf(pos): return -0.05, np.array([0.0, 0.0, 1.0])
    add_sdf_collision(x, [0], solver, fake_sdf, k=1000.0)
    assert solver.force[0, 2] > 0.0
    assert solver.hessian[0, 2, 2] > 0.0

def test_sphere_sphere_force_direction():
    x = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    radii = np.array([0.1, 0.1])
    solver = MockSolver(2)
    add_sphere_sphere_for_vertex(0, [1], x, radii, solver, k=1000.0)
    assert solver.force[0, 0] < 0.0
    assert solver.hessian[0, 0, 0] > 0.0

def test_friction_opposes_tangent_velocity():
    x_prev = np.array([[0.0, 0.0, 0.0]])
    x = np.array([[0.1, 0.01, 0.0]])
    normal = np.array([0.0, 1.0, 0.0])
    solver = MockSolver(1)
    add_tangential_friction_for_vertex(0, x, x_prev, 0.1, normal, solver, kf=50.0)
    assert solver.force[0, 0] < 0.0
    assert solver.hessian[0, 0, 0] > 0.0

from src.collision.collision import compute_collision_and_friction

def test_compute_collision_and_friction_total_interface():
    x = np.array([[0.0, -0.1, 0.0]])
    x_prev = np.array([[0.0, -0.1, 0.0]])
    solver = MockSolver(1)
    
    def fake_sdf(pos): return -0.05, np.array([0.0, 1.0, 0.0])
    
    compute_collision_and_friction(
        x, x_prev, dt=0.1, color_batch=[0], solver=solver,
        sdf_query=fake_sdf, neighbors=None, radii=None
    )
    assert solver.force[0, 1] > 0.0