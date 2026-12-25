import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.collision import collision as collision_module
from src.collision.proxies import make_surface_proxies

from src.viewer.core import Controller
from src.viewer.physics import Solid, StepMetrics, VBDSimulation, sphere_contacts, sphere_mesh


def require_cuda():
    cp = collision_module.cp
    if cp is None:
        pytest.skip("CuPy is required")
    try:
        available = cp.cuda.runtime.getDeviceCount() > 0
    except cp.cuda.runtime.CUDARuntimeError:
        available = False
    if not available:
        pytest.skip("NVIDIA CUDA device is required")
    return cp


@pytest.mark.parametrize("args, expected", [([], 12), (["--iterations", "7"], 7)])
def test_viewer_iteration_selection(monkeypatch, args, expected):
    import sys
    from unittest.mock import Mock
    from src.viewer import __main__ as entry

    monkeypatch.setitem(sys.modules, "src.viewer.polyscope_backend", Mock())
    monkeypatch.setattr(sys, "argv", ["viewer", "--sphere-faces", "1280", *args])
    with patch.object(entry, "launch") as launch:
        entry.main()
    assert launch.call_args.args[0].iterations == expected
    assert launch.call_args.args[0].substeps is None


def test_substeps_use_relative_speed_and_preserve_frame_time():
    scene = VBDSimulation(iterations=None, substeps=None)
    a, b, _ = scene.solids
    for s in scene.solids:
        s.v[:, 0] = 25
    assert scene._substep_count(None, None) == 1
    b.v[:, 0] = 10
    assert scene._substep_count(None, None) == 2
    b.v[:, 0] = -25
    assert scene._substep_count(None, None) == 4
    scene.reset()
    scene.substeps = 4
    scene.iterations = 3
    a.v[:, 0] = 2.
    start = a.center.copy()
    c = Controller(scene)
    c.gravity = False
    with patch.object(a.solver, "step", wraps=a.solver.step) as solve:
        c.single_step()
    assert c.frame == 1 and scene.last_substeps == solve.call_count == 4
    for call in solve.call_args_list:
        assert call.args[2] == scene.dt / 4 and call.kwargs["iterations"] == 3
    np.testing.assert_allclose(a.center - start, [2 * scene.dt, 0., 0.], atol=1e-8)


@pytest.mark.parametrize("level,speed", [(2, 12.), (3, 25.)])
def test_adaptive_substeps_transfer_momentum_without_crossing(level, speed):
    require_cuda()
    scene = VBDSimulation(backend="cuda", batch_mode="fused", iterations=None,
                          substeps=None, subdivisions=level, single_sphere=True)
    a = scene.solids[0]
    b = Solid(sphere_mesh((.93, 1.24, .08), .88, level), "B", (1, 0, 0), "standard", "cuda")
    scene.solids.append(b)
    scene.bodies.append(b)
    a.v[:, 0] = speed
    with patch.object(a, "sync", wraps=a.sync) as sync:
        for _ in range(20):
            scene.step((0., 0., 0.), None)
            assert b.center[0] > a.center[0]
        assert sync.call_count == 20
    assert b.velocity[0] > .5 * speed
    assert b.center[0] - a.center[0] > a.radius + b.radius


def test_iteration_override_survives_rebuild_and_reset():
    scene = VBDSimulation(single_sphere=True, iterations=None)
    c = Controller(scene)
    assert scene.iterations == 2
    c.set_sphere_faces(320)
    assert scene.iterations == 5
    c.single_step()
    scene.iterations = 7
    assert c.frame == 1
    c.set_sphere_faces(1280)
    c.reset()
    assert scene.iterations == 7
    scene.iterations = None
    assert scene.iterations == 12
    with pytest.raises(ValueError, match="1280"):
        VBDSimulation(subdivisions=4)
    assert VBDSimulation(subdivisions=2).iterations == 2
    assert VBDSimulation(subdivisions=2, iterations=3).iterations == 3


@pytest.mark.parametrize("direction", [-1, 1])
def test_drag_keeps_moving_center_after_local_deformation(direction):
    scene = VBDSimulation(single_sphere=True, subdivisions=2)
    c = Controller(scene)
    c.toggle_interaction()
    b = c.selected
    k = b.positions[:, 0].argmin()
    c.begin_grab(b, b.positions[k])
    grab = c.grab
    np.testing.assert_allclose(b.grab_forces(grab), 0, atol=1e-12)
    grab.target[0] += direction * .1
    # Moving only the grabbed vertex to the target should leave a net force.
    b.x[b.surface[k]] = grab.target
    accel = b.grab_forces(grab).sum(axis=0) / b.mass
    assert 20 < direction * accel[0] < 30
    grab.target[0] += direction * 10.
    assert np.linalg.norm(b.grab_forces(grab).sum(axis=0)) <= 65 * b.mass + 1e-9
    b.v[:, 0] = direction * 7.
    np.testing.assert_allclose(b.grab_forces(grab), 0, atol=1e-10)
    b.v[:, 0] = direction * 10.
    assert direction * b.grab_forces(grab)[:, 0].sum() < 0
    np.testing.assert_array_equal(b.v[:, 0], direction * 10.)


def test_proxy_sampling_ignores_duplicate_and_degenerate_faces():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [2., 0., 0.]])
    proxies = make_surface_proxies(vertices, np.array([[0, 1, 2], [2, 1, 0], [0, 1, 3]]))
    np.testing.assert_allclose(proxies.radius, 0.65 * np.array([1, (1 + np.sqrt(2)) / 2,
                                                                (1 + np.sqrt(2)) / 2, 0]))
    assert proxies.weight[3] == 0
    np.testing.assert_allclose(proxies.offsets(vertices)[:3, 2], -proxies.inset[:3])
    assert np.isfinite(proxies.offsets(np.zeros_like(vertices))).all()


@pytest.mark.parametrize("subdivisions", [1, 2, 3])
@pytest.mark.parametrize("radii", [(0.8, 0.8), (0.88, 0.62)])
def test_adaptive_proxy_head_on_glancing_and_separated(subdivisions, radii):
    class SumForce:
        def __init__(self):
            self.force = np.zeros(3)

        def add_force_hessian(self, vertex, force, hessian):
            self.force += force

    solids = [Solid(sphere_mesh((0, 3, 0), r, subdivisions), str(i),
                    (1, 1, 1), "standard", "cpu") for i, r in enumerate(radii)]
    a, b = solids
    assert sphere_contacts([a], 0, np.zeros(3)) == [None]
    for direction, gap in (([1, 0, 0], -0.09), ([0.8, 0, 0.6], -0.09), ([1, 0, 0], 0.20)):
        b.x[:] = b.rest + (sum(radii) + gap) * np.asarray(direction)
        b.sync()
        metrics = StepMetrics()
        contacts = sphere_contacts(solids, 0, np.zeros(3), metrics)
        if gap > 0:
            assert contacts == [None, None]
            assert metrics.candidate_pairs == 0
            continue
        forces = [SumForce(), SumForce()]
        for solid, callback, result in zip(solids, contacts, forces):
            assert callback is not None
            callback(solid.x, solid.surface, result, solid.x, 1 / 60)
        assert forces[1].force @ direction > 0
        assert 0 < metrics.active_pairs <= metrics.candidate_pairs
        np.testing.assert_allclose(forces[0].force, -forces[1].force, atol=1e-10)


def test_cuda_single_sphere_ground_only():
    cp = require_cuda()
    cpu = VBDSimulation(single_sphere=True)
    gpu = VBDSimulation(single_sphere=True, backend="cuda")
    gravity = [0, -9.81, 0]
    for scene in (cpu, gpu):
        scene.solids[0].v[:, 0] = 1.0
        scene.solids[0].sync()
    body = gpu.solids[0]
    vertical_speed = []
    contact_count = 0
    with patch.object(body.solver, "step", wraps=body.solver.step) as solve:
        with patch.object(cp, "asnumpy", side_effect=AssertionError("Unexpected batch readback")):
            for _ in range(32):
                metrics = StepMetrics()
                cpu.step(gravity, None)
                gpu.step(gravity, None, metrics=metrics)
                assert metrics.batch_position_readbacks == 0
                assert solve.call_args.kwargs["contact_batch"] is None
                assert callable(solve.call_args.kwargs["device_contact"])
                contact_count += metrics.ground_contacts
                vertical_speed.append(body.velocity[1])
                np.testing.assert_allclose(body.x.get(), cpu.solids[0].x, atol=2e-4)
                np.testing.assert_allclose(body.v.get(), cpu.solids[0].v, atol=4e-3)
    assert contact_count > 0
    assert min(vertical_speed) < -1 and max(vertical_speed) > 0.1
    assert 0 < body.velocity[0] < 0.95


def test_cuda_mixed_sphere_and_ground_contacts():
    require_cuda()
    cpu = VBDSimulation()
    gpu = VBDSimulation(backend="cuda")
    gravity = [0, -9.81, 0]
    for scene in (cpu, gpu):
        a, b, _ = scene.solids
        a.x[:, 1] -= 0.4
        b.x[:] += b.xp.asarray([-0.18, -1.1, 0.12])
        a.sync()
        b.sync()
    metrics = StepMetrics()
    cpu.step(gravity, None)
    gpu.step(gravity, None, metrics=metrics)
    assert metrics.batch_position_readbacks == 0
    assert metrics.active_pairs > 0 and metrics.ground_contacts > 0
    for actual, expected in zip(gpu.solids, cpu.solids):
        np.testing.assert_allclose(actual.x.get(), expected.x, atol=2e-5)
        np.testing.assert_allclose(actual.v.get(), expected.v, atol=1e-3)


class PhysicsViewerTests(unittest.TestCase):
    def test_benchmark_metrics_leave_trajectory_unchanged(self):
        measured = VBDSimulation()
        reference = VBDSimulation()
        gravity = np.array([0.0, -9.81, 0.0])
        samples = []
        for _ in range(55):
            metrics = StepMetrics()
            measured.step(gravity, None, metrics=metrics)
            reference.step(gravity, None)
            samples.append(metrics)
        self.assertEqual(samples[0].active_pairs, 0)
        self.assertTrue(any(sample.ground_contacts for sample in samples))
        self.assertTrue(any(sample.candidate_pairs and sample.active_pairs for sample in samples))
        self.assertTrue(all(0 <= sample.contact_ns <= sample.solver_ns for sample in samples))
        for actual, expected in zip(measured.bodies, reference.bodies):
            np.testing.assert_array_equal(actual.x, expected.x)
            np.testing.assert_array_equal(actual.v, expected.v)

    def test_archive_mapping_gravity_and_reset(self):
        mesh = sphere_mesh((0, 0, 0), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mesh_data.npz"
            np.savez(path, **mesh)
            c = Controller(VBDSimulation(path))
        b = c.selected
        self.assertEqual(b.tet_count, len(mesh["tets"]))
        self.assertNotIn(0, b.surface)  # The center is an interior physical vertex.
        self.assertGreater(b.positions[:, 1].min(), 0)
        np.testing.assert_array_equal(b.surface[b.faces], mesh["surface_faces"])
        start = b.x.copy()
        c.single_step()
        np.testing.assert_allclose(b.velocity, [0, -9.81 / 60, 0], atol=1e-10)
        np.testing.assert_array_equal(b.positions, b.x[b.surface])
        c.reset()
        self.assertIs(c.selected, b)
        np.testing.assert_array_equal(b.x, start)
        np.testing.assert_array_equal(b.v, 0)

    def test_grab_maps_to_physical_vertex_and_releases(self):
        c = Controller(VBDSimulation())
        c.gravity = False
        c.toggle_interaction()
        b = c.selected
        motion = []
        for stiffness in ("soft", "standard", "firm"):
            c.reset()
            b.stiffness = stiffness
            start = b.positions[0].copy()
            c.begin_grab(b, start)
            c.grab.target[1] += 0.4
            with patch.object(b.solver, "step", wraps=b.solver.step) as step:
                c.single_step()
                forces = step.call_args.kwargs["external_forces"]
                self.assertEqual(np.argmax(forces[:, 1] / b.masses), b.surface[0])
                motion.append(b.positions[0, 1] - start[1])
                c.grab = None
                c.single_step()
                self.assertIsNone(step.call_args.kwargs["external_forces"])
            np.testing.assert_allclose(c.bodies[1].velocity, 0, atol=1e-10)
        self.assertGreater(motion[0], motion[1])
        self.assertGreater(motion[1], motion[2])
        self.assertGreater(motion[2], 0)

    def test_drop_ground_and_inter_body_response(self):
        c = Controller(VBDSimulation())
        c.toggle_visibility(c.bodies[1])
        for _ in range(55):
            c.single_step()
        # The off-center impact pushes the first two spheres apart.
        self.assertLess(c.bodies[0].center[0], -1.25)
        self.assertGreater(c.bodies[1].center[0], 0.0)
        for b in c.bodies:
            self.assertTrue(np.isfinite(b.x).all())
            self.assertGreater(b.positions[:, 1].min(), -0.06)

    def test_static_sdf_repels_and_remains_fixed(self):
        mesh = sphere_mesh((0, 0, 0), 1)
        coords = np.linspace(-1.5, 1.5, 25)
        xyz = np.stack(np.meshgrid(coords, coords, coords, indexing="ij"), axis=-1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "obstacle.npz"
            np.savez(path, **mesh, sdf_origin=np.full(3, -1.5), sdf_cell=0.125,
                     sdf_data=np.linalg.norm(xyz, axis=-1) - 1)
            c = Controller(VBDSimulation(obstacle=path))
        fixed = c.bodies[-1]
        self.assertFalse(fixed.dynamic)
        c.gravity = False
        c.single_step()
        self.assertGreater(c.selected.velocity[1], 0.01)
        np.testing.assert_array_equal(fixed.positions, mesh["surface_V"])


def test_g01_device_spheres_match_viewer_on_contact():
    require_cuda()
    from scripts.benchmark_viewer import GRAVITY

    host = VBDSimulation(backend="cuda", host_spheres=True)
    device = VBDSimulation(backend="cuda")
    before, after = StepMetrics(), StepMetrics()
    for scene, metrics in ((host, before), (device, after)):
        # Bring the second sphere into contact without touching the floor.
        scene.solids[1].x += scene.solids[1].xp.asarray([-0.4, -0.35, 0.18])
        scene.solids[1].sync()
        scene.step(GRAVITY, None, metrics=metrics)
    assert before.candidate_pairs == after.candidate_pairs > 0
    assert before.active_pairs == after.active_pairs > 0
    assert before.ground_contacts == after.ground_contacts == 0
    assert before.batch_position_readbacks > 0
    assert after.batch_position_readbacks == 0
    # The first solve switches physical positions to float32. Later steps
    # must keep the host hash's float64 proxy centers for penetration tests.
    for _ in range(4):
        host.step(GRAVITY, None)
        device.step(GRAVITY, None)
        for a, b in zip(host.solids, device.solids):
            np.testing.assert_allclose(a.x, b.x.get(), atol=2e-6)
            np.testing.assert_allclose(a.v, b.v.get(), atol=2e-4)


@pytest.mark.parametrize("model", ["adaptive", "legacy"])
def test_cuda_viewer_friction_and_solve_order(model):
    cp = require_cuda()

    def run(backend, mu, reverse=False):
        scene = VBDSimulation(backend=backend, proxy_model=model, sphere_friction=mu)
        second = scene.solids[1]
        second.x += second.xp.asarray([-0.4, -0.35, 0.18])
        second.v[:, 2] = 0.7
        second.sync()
        if reverse:
            scene.solids.reverse()
        metrics = StepMetrics()
        with patch.object(cp, "asnumpy", side_effect=AssertionError("host batch")):
            scene.step(np.zeros(3), None, metrics=metrics)
        assert metrics.active_pairs > 0
        assert metrics.batch_position_readbacks == 0
        return np.vstack([s.v.get() if backend == "cuda" else s.v for s in scene.bodies])

    sliding = run("cuda", 0.3)
    np.testing.assert_allclose(sliding, run("cpu", 0.3), atol=2e-4)
    np.testing.assert_allclose(sliding, run("cuda", 0.3, True), atol=2e-5)
    assert np.linalg.norm(sliding - run("cuda", 0.)) > 1e-3


def test_cuda_viewer_static_sdf_with_spheres(tmp_path):
    cp = require_cuda()
    path = tmp_path / "sphere.npz"
    coords = np.linspace(-4., 4., 33)
    xyz = np.stack(np.meshgrid(coords, coords, coords, indexing="ij"), axis=-1)
    np.savez(path, **sphere_mesh((0, 0, 0), 1), sdf_origin=np.full(3, -4.),
             sdf_cell=0.25, sdf_data=np.linalg.norm(xyz, axis=-1) - 1.)
    with patch("src.viewer.physics.make_sdf_query_from_mesh_data",
               side_effect=AssertionError("CPU SDF query")):
        scene = VBDSimulation(backend="cuda", obstacle=path, sphere_friction=0.3)
    fixed = scene.bodies[-1].positions.copy()
    ref = VBDSimulation(backend="cuda", sphere_friction=0.3)
    for sim in (scene, ref):
        sim.solids[1].x += sim.solids[1].xp.asarray([-0.4, -0.35, 0.18])
        sim.solids[1].sync()
    metrics = StepMetrics()
    solver = scene.solids[0].solver
    with patch.object(solver, "step", wraps=solver.step) as solve:
        with patch.object(cp, "asnumpy", side_effect=AssertionError("host batch")):
            scene.step(np.zeros(3), None, metrics=metrics)
        assert solve.call_args.kwargs["contact_batch"] is None
        assert callable(solve.call_args.kwargs["device_contact"])
    ref.step(np.zeros(3), None)
    assert metrics.active_pairs > 0 and metrics.batch_position_readbacks == 0
    assert cp.linalg.norm(scene.solids[0].v - ref.solids[0].v) > 1e-3
    np.testing.assert_array_equal(scene.bodies[-1].positions, fixed)


def test_cuda_resident_controls_and_headless(scalar_readbacks_only):
    cp = require_cuda()
    scene = VBDSimulation(backend="cuda", sync_display=False)
    c = Controller(scene)
    body = c.selected
    initial = body.positions.copy()
    c.toggle_interaction()
    c.begin_grab(body, initial[0])
    c.grab.target[1] += .5
    body.stiffness = "firm"
    with scalar_readbacks_only():
        c.advance(scene.dt)
        assert c.frame == 0
        c.single_step()
        assert c.frame == 1
    for field in (body.x, body.v, body.rest, body.masses, body.surface):
        assert isinstance(field, cp.ndarray)
    np.testing.assert_array_equal(body.positions, initial)
    assert body.v[body.host_surface[0], 1].item() > 0
    c.toggle_visibility(body)
    assert c.grab is None
    scene.sync_display = True
    c.single_step()
    np.testing.assert_array_equal(body.positions, initial)
    c.toggle_visibility(body)
    np.testing.assert_allclose(body.positions, body.x[body.surface].get())
    np.testing.assert_allclose(body.center, np.average(body.x.get(), axis=0, weights=body.masses.get()))
    c.reset()
    np.testing.assert_allclose(body.positions, initial)
    assert isinstance(body.x, cp.ndarray)
    assert not body.v.any()


def test_cuda_contact_settings_refresh_cached_scene(scalar_readbacks_only):
    cp = require_cuda()
    scene = VBDSimulation(backend="cuda", sync_display=False)

    def step_in_contact(sim):
        sim.reset()
        sim.solids[1].x += cp.asarray([-.4, -.35, .18])
        sim.solids[1].v[:, 2] = .7
        with scalar_readbacks_only():
            sim.step(np.zeros(3), None)
        return cp.vstack([s.v for s in sim.solids]).get()

    step_in_contact(scene)
    cached = scene._device_scene
    step_in_contact(scene)
    assert scene._device_scene is cached
    for name, value in (("sphere_friction", .3), ("sphere_eps", .5), ("proxy_model", "legacy")):
        setattr(scene, name, value)
        actual = step_in_contact(scene)
        assert scene._device_scene is not cached
        cached = scene._device_scene
        fresh = VBDSimulation(backend="cuda", sync_display=False, proxy_model=scene.proxy_model,
                              sphere_friction=scene.sphere_friction, sphere_eps=scene.sphere_eps)
        np.testing.assert_allclose(actual, step_in_contact(fresh), atol=2e-5)
