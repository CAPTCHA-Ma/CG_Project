import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.collision.collision as collision_mod
from src.collision.collision import (
    add_plane_collision,
    add_sdf_collision,
    add_sphere_sphere_for_vertex,
    add_tangential_friction_for_vertex,
    compute_collision_and_friction,
    find_spatial_hash_neighbors,
    make_contact_batch,
    make_device_contact,
)
from src.solver import VBD_Solver
from src.baselines import ExplicitSolver, XPBDSolver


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

    def fake_sdf(pos):
        return -0.05, np.array([0.0, 0.0, 1.0])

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
    add_tangential_friction_for_vertex(
        0, x, x_prev, 0.1, normal, solver, kf=50.0
    )
    assert solver.force[0, 0] < 0.0
    assert solver.hessian[0, 0, 0] > 0.0


def test_compute_collision_and_friction_total_interface():
    x = np.array([[0.0, -0.1, 0.0]])
    x_prev = np.array([[0.0, -0.1, 0.0]])
    solver = MockSolver(1)

    def fake_sdf(pos):
        return -0.05, np.array([0.0, 1.0, 0.0])

    compute_collision_and_friction(
        x,
        x_prev,
        dt=0.1,
        color_batch=[0],
        solver=solver,
        sdf_query=fake_sdf,
        neighbors=None,
        radii=None,
    )
    assert solver.force[0, 1] > 0.0


def test_spatial_hash_neighbors_and_sphere_collision():
    x = np.array(
        [[0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float
    )
    radii = np.array([0.1, 0.1, 0.1], dtype=float)
    neighbors = find_spatial_hash_neighbors(x, radii, query_vertices=[0])
    assert 1 in neighbors[0]
    assert 2 not in neighbors[0]

    solver = MockSolver(3)
    compute_collision_and_friction(
        x, x, 0.01, [0], solver, radii=radii, k_sphere=1000.0
    )
    assert solver.force[0, 0] < 0.0


def test_contact_batch_with_vbd_solver():
    rest = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    solver = VBD_Solver(
        rest, tets, mu=10.0, lambda_=50.0, fixed_vertices=[0, 1, 2]
    )

    x = rest.copy()
    x[3, 1] = -0.2
    v = np.zeros_like(x)

    cb = make_contact_batch(plane_y=0.0, k_plane=1000.0)
    x_new, v_new = solver.step(
        x, v, 0.01, iterations=5, gravity=(0.0, 0.0, 0.0), contact_batch=cb
    )
    assert np.all(np.isfinite(x_new))
    assert np.all(np.isfinite(v_new))
    assert x_new[3, 1] > x[3, 1]


def test_make_device_contact_requires_cupy():
    if collision_mod.cp is None:
        with pytest.raises(RuntimeError):
            make_device_contact()
    else:
        assert callable(make_device_contact)


def test_explicit_and_xpbd_baselines_step():
    rest = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)

    explicit = ExplicitSolver(
        rest, tets, mu=100.0, lambda_=1000.0, fixed_vertices=[0, 1, 2]
    )
    x = rest.copy()
    x[3, 0] += 0.1
    v = np.zeros_like(x)
    x_small, v_small = explicit.step(x, v, dt=0.001, gravity=(0.0, 0.0, 0.0))
    assert np.all(np.isfinite(x_small))
    assert np.all(np.isfinite(v_small))

    x_big, _ = explicit.step(x, np.zeros_like(x), dt=1.0, gravity=(0.0, 0.0, 0.0))
    assert (not np.all(np.isfinite(x_big))) or np.max(np.abs(x_big - x)) > 1.0

    xpbd = XPBDSolver(
        rest, tets, compliance=1e-4, fixed_vertices=[0, 1, 2]
    )
    x_xpbd, v_xpbd = xpbd.step(
        x, np.zeros_like(x), 0.01, iterations=2, substeps=2, gravity=(0.0, 0.0, 0.0)
    )
    assert np.all(np.isfinite(x_xpbd))
    assert np.all(np.isfinite(v_xpbd))
    assert np.allclose(x_xpbd[:3], rest[:3])