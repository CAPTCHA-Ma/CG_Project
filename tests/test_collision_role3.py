import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.collision.collision as collision_mod
from src.collision.collision import (
    add_plane_collision,
    add_regularized_coulomb_friction_for_vertex,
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


def test_spatial_hash_variable_radii():
    x = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [3.0, 0.0, 0.0]])
    radii = np.array([0.5, 0.1, 0.1])
    neighbors = find_spatial_hash_neighbors(x, radii, query_vertices=[0])
    assert 1 in neighbors[0]
    assert 2 not in neighbors[0]


def test_friction_hessian_has_inv_dt_factor():
    x_prev = np.array([[0.0, 0.0, 0.0]])
    x = np.array([[0.1, 0.0, 0.0]])
    dt = 0.01
    kf = 50.0
    solver = MockSolver(1)
    add_tangential_friction_for_vertex(
        0, x, x_prev, dt, np.array([0.0, 1.0, 0.0]), solver, kf=kf
    )
    assert np.isclose(solver.hessian[0, 0, 0], kf / dt, rtol=1e-6)
    assert np.isclose(solver.hessian[0, 2, 2], kf / dt, rtol=1e-6)
    assert np.isclose(solver.hessian[0, 1, 1], 0.0, atol=1e-9)


def test_regularized_coulomb_hessian_has_inv_dt_factor():
    x_prev = np.zeros((1, 3))
    x = np.array([[0.1, 0.0, 0.0]])
    dt = 0.01
    mu = 0.5
    load = 100.0
    eps = 1e-8
    solver = MockSolver(1)
    add_regularized_coulomb_friction_for_vertex(
        0,
        x,
        x_prev,
        dt,
        np.array([0.0, 1.0, 0.0]),
        solver,
        mu,
        load,
        eps,
    )
    speed = 0.1 / dt
    expected = mu * load * eps / ((speed + eps) ** 2) / dt
    assert np.isclose(solver.hessian[0, 0, 0], expected, rtol=1e-6)


def test_neighbors_dict_and_list_are_equivalent():
    x = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    radii = np.array([0.1, 0.1])
    for neighbors in ([[1], []], {0: [1], 1: []}):
        solver = MockSolver(2)
        compute_collision_and_friction(
            x,
            x,
            0.01,
            [0],
            solver,
            neighbors=neighbors,
            radii=radii,
            k_sphere=1000.0,
        )
        assert solver.force[0, 0] < 0.0


def test_xpbd_applies_contact_batch():
    rest = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    x = rest.copy()
    x[3, 1] = -0.2
    v = np.zeros_like(x)

    kwargs = dict(compliance=1e-4, fixed_vertices=[0, 1, 2])
    without = XPBDSolver(rest, tets, **kwargs)
    with_contact = XPBDSolver(rest, tets, **kwargs)
    cb = make_contact_batch(plane_y=0.0, k_plane=1000.0)

    x_without, _ = without.step(
        x, v, 0.01, iterations=2, substeps=1, gravity=(0.0, 0.0, 0.0)
    )
    x_with, _ = with_contact.step(
        x,
        v,
        0.01,
        iterations=2,
        substeps=1,
        gravity=(0.0, 0.0, 0.0),
        contact_batch=cb,
    )
    assert np.all(np.isfinite(x_with))
    assert x_with[3, 1] > x_without[3, 1]


def test_explicit_solver_passes_velocity_to_friction():
    rest = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    x = rest.copy()
    x[3, 1] = -0.01
    v = np.zeros_like(x)
    v[3, 0] = 1.0

    def contact_batch(x_cur, vertices, accumulator, previous, dt):
        for i in vertices:
            if x_cur[i, 1] < 0.0:
                add_tangential_friction_for_vertex(
                    int(i),
                    x_cur,
                    previous,
                    dt,
                    np.array([0.0, 1.0, 0.0]),
                    accumulator,
                    kf=1.0,
                )

    solver = ExplicitSolver(
        rest, tets, mu=100.0, lambda_=1000.0, fixed_vertices=[0, 1, 2]
    )
    _, v_with = solver.step(
        x,
        v,
        0.01,
        gravity=(0.0, 0.0, 0.0),
        contact_batch=contact_batch,
    )
    _, v_without = solver.step(
        x, v, 0.01, gravity=(0.0, 0.0, 0.0)
    )
    assert v_with[3, 0] < v_without[3, 0]


def _cuda_available():
    cp = collision_mod.cp
    if cp is None:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _cuda_available(), reason="CuPy with NVIDIA CUDA device is required")
def test_make_device_contact_direct_plane():
    cp = collision_mod.cp
    cb = make_device_contact(plane_y=0.0, k_plane=1000.0)
    x = cp.asarray([[0.0, -0.1, 0.0]], dtype=cp.float64)
    vertices = cp.asarray([0], dtype=cp.int32)
    previous = x.copy()
    force, hessian = cb(x, vertices, previous, 0.01)
    assert float(force[0, 1]) > 0.0
    assert float(hessian[0, 1, 1]) > 0.0

@pytest.mark.skipif(not _cuda_available(), reason="CuPy with NVIDIA CUDA device is required")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("friction_mu", [0.0, 0.32])
def test_device_plane_matches_cpu(dtype, friction_mu, monkeypatch):
    cp = collision_mod.cp
    plane_y, k_plane, eps, dt = 0.25, 1800.0, 0.15, 1 / 60
    # Sliding, above plane, stationary, exactly on plane, and normal motion.
    vertices = np.array([5, 0, 3, 2, 6], dtype=np.int32)
    x = np.zeros((7, 3), dtype=dtype)
    x[vertices, 1] = [0.125, 0.5, 0.0, 0.25, 0.1875]
    previous = x.copy()
    previous[5, [0, 2]] = [-0.06, 0.04]
    previous[0, 0] = 0.1
    previous[2, 2] = -0.1
    previous[6, 1] = 0.2

    cpu = MockSolver(len(x))
    add_plane_collision(x, vertices, cpu, plane_y=plane_y, k=k_plane)
    for i in vertices:
        add_regularized_coulomb_friction_for_vertex(
            i, x, previous, dt, (0, 1, 0), cpu, friction_mu,
            normal_load=k_plane * max(plane_y - float(x[i, 1]), 0), eps_u=eps,
        )

    def reject_host_copy(*args, **kwargs):
        pytest.fail("Plane-only callback attempted a host copy")

    callback = make_device_contact(plane_y=plane_y, k_plane=k_plane,
                                   plane_friction_mu=friction_mu, plane_eps_u=eps)
    device_x, device_vertices, device_prev = map(cp.asarray, (x, vertices, previous))
    with monkeypatch.context() as patch:
        patch.setattr(cp, "asnumpy", reject_host_copy)
        force, hessian = callback(device_x, device_vertices, device_prev, dt)
        empty_force, empty_hessian = callback(device_x, device_vertices[:0], device_prev, dt)
    assert empty_force.shape == (0, 3)
    assert empty_hessian.shape == (0, 3, 3)
    for actual, expected in ((force, cpu.force[vertices]), (hessian, cpu.hessian[vertices])):
        assert actual.dtype == dtype
        assert actual.device.id == device_x.device.id
        assert actual.shape == expected.shape
        values = actual.get()
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values, expected, rtol=3e-6, atol=1e-8)


def test_xpbd_contact_force_independent_of_iterations():
    rest = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    solver = XPBDSolver(
        rest, tets, masses=np.ones(4), fixed_vertices=(), compliance=1e-5
    )

    def constant_force_batch(x, vertices, accumulator, previous, dt):
        for i in vertices:
            accumulator.add_force_hessian(
                int(i), np.array([1.0, 0.0, 0.0]), np.zeros((3, 3))
            )

    for iterations in (1, 2, 4, 8):
        x_new, v_new = solver.step(
            rest,
            np.zeros_like(rest),
            0.01,
            iterations=iterations,
            substeps=1,
            gravity=(0.0, 0.0, 0.0),
            contact_batch=constant_force_batch,
        )
        assert np.all(np.isfinite(x_new))
        assert np.isclose(v_new[0, 0], 0.01, rtol=1e-5)


def _unit_cube_6_tets():
    vertices = np.array(
        [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)],
        dtype=float,
    )
    tets = np.array(
        [
            [0, 1, 3, 7],
            [0, 3, 2, 7],
            [0, 2, 6, 7],
            [0, 6, 4, 7],
            [0, 4, 5, 7],
            [0, 5, 1, 7],
        ],
        dtype=np.int64,
    )
    return vertices, tets


def test_xpbd_multi_tet_stability():
    rest, tets = _unit_cube_6_tets()
    x_init = rest * 1.01
    solver = XPBDSolver(rest, tets, compliance=1e-5, density=1.0)

    for iterations in (1, 4, 8, 16):
        x_new, v_new = solver.step(
            x_init,
            np.zeros_like(x_init),
            0.01,
            iterations=iterations,
            substeps=1,
            gravity=(0.0, 0.0, 0.0),
        )
        assert np.all(np.isfinite(x_new))
        assert np.all(np.isfinite(v_new))
        max_dev = float(np.max(np.abs(x_new - x_init)))
        assert max_dev < 0.25, f"XPBD unstable at iterations={iterations}: {max_dev}"


def test_regularized_coulomb_hessian_tangent_anisotropy():
    x_prev = np.zeros((1, 3))
    x = np.array([[0.1, 0.0, 0.0]])
    dt = 0.01
    mu = 0.5
    load = 100.0
    eps = 1e-4
    n = np.array([0.0, 1.0, 0.0])

    solver = MockSolver(1)
    add_regularized_coulomb_friction_for_vertex(
        0, x, x_prev, dt, n, solver, mu, load, eps
    )

    speed = 0.1 / dt
    denom = speed + eps
    k_parallel = mu * load * eps / (denom * denom * dt)
    k_perp = mu * load / (denom * dt)

    assert np.isclose(solver.hessian[0, 0, 0], k_parallel, rtol=1e-6)
    assert np.isclose(solver.hessian[0, 2, 2], k_perp, rtol=1e-6)
    assert np.isclose(solver.hessian[0, 1, 1], 0.0, atol=1e-9)
    assert k_perp > k_parallel

    def fd_column(axis):
        h = 1e-7
        xp = x.copy()
        xm = x.copy()
        xp[0, axis] += h
        xm[0, axis] -= h
        sp = MockSolver(1)
        sm = MockSolver(1)
        add_regularized_coulomb_friction_for_vertex(
            0, xp, x_prev, dt, n, sp, mu, load, eps
        )
        add_regularized_coulomb_friction_for_vertex(
            0, xm, x_prev, dt, n, sm, mu, load, eps
        )
        return -(sp.force[0] - sm.force[0]) / (2.0 * h)

    np.testing.assert_allclose(
        fd_column(0), solver.hessian[0, :, 0], rtol=1e-4, atol=1e-6
    )
    np.testing.assert_allclose(
        fd_column(2), solver.hessian[0, :, 2], rtol=1e-4, atol=1e-6
    )
