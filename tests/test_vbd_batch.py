"""CPU indexing and CUDA parity for the multi-solid VBD path (issue #8)."""

import sys
from unittest.mock import Mock

import numpy as np
import pytest

from src.solver import VBD_Solver, StableNeoHookean
from src.solver.batched import BatchLayout, BatchedCudaSolver
from src.viewer.core import Controller, Grab
from src.viewer.physics import Solid, StepMetrics, VBDSimulation, sphere_mesh


@pytest.fixture
def gpu():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount():
            return cp
    except cp.cuda.runtime.CUDARuntimeError:
        pass
    pytest.skip("CUDA device required")


def meshes(backend="cpu", dtype="float32"):
    rest = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0., 0., -1.]])
    opts = dict(backend=backend, cuda_dtype=dtype, damping=.008)
    a = VBD_Solver(rest[:4], [[0, 1, 2, 3]], mu=35., lambda_=140., fixed_vertices=[0], **opts)
    b = VBD_Solver(rest + 3, [[0, 1, 2, 3], [0, 2, 1, 4]], mu=480., lambda_=1920.,
                   fixed_vertices=[2], **opts)
    return [a, b], np.vstack([rest[:4], rest + 3])


def test_global_indices_with_missing_colors():
    solvers, _ = meshes()
    layout = BatchLayout(solvers)
    assert layout.starts == [0, 4, 9] and layout.tet_starts == [0, 1, 3]
    assert [b.vertices.tolist() for b in layout._batches] == [[4], [1, 5], [2], [3, 7, 8]]
    for b in layout._batches:
        incident = b.vertices[b.rows]
        assert (layout._tets[b.elements] == incident[:, None]).any(axis=1).all()
        np.testing.assert_array_equal(layout.tet_owner[b.elements], layout.vertex_owner[incident])
        assert len(np.unique(b.elements)) == len(b.elements)
    with pytest.raises(ValueError, match="CUDA"):
        BatchedCudaSolver(solvers)
    solvers[1].damping = .5
    with pytest.raises(ValueError, match="damping"):
        BatchLayout(solvers)


def test_mixed_regional_material_cpu_cuda_and_batch(gpu):
    rest = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0., 0., -1.]])
    def build(backend, scale):
        return VBD_Solver(rest, [[0, 1, 2, 3], [0, 2, 1, 4]], mu=120., lambda_=480.,
                          material_scale=scale, damping=.008, backend=backend, cuda_dtype="float64")
    scales = [None, [[.3, 1.2], [.05, .25]]]
    x = rest.copy()
    x[0] += [.03, .02, -.01]
    v = np.zeros_like(rest)
    v[4, 0] = 2.
    solvers = [build("cuda", scale) for scale in scales]
    batch = BatchedCudaSolver(solvers)
    packed = batch.step(gpu.asarray(np.vstack([x, x])), gpu.asarray(np.vstack([v, v])), .01, iterations=3)
    for i, (s, scale) in enumerate(zip(solvers, scales)):
        cpu = build("cpu", scale).step(x, v, .01, iterations=3)
        cuda = s.step(gpu.asarray(x), gpu.asarray(v), .01, iterations=3)
        for ref, single, combined in zip(cpu, cuda, packed):
            np.testing.assert_allclose(single.get(), ref, atol=1e-11)
            np.testing.assert_allclose(combined[i*5:i*5+5].get(), ref, atol=1e-11)
    assert not gpu.allclose(packed[0][:5], packed[0][5:])


@pytest.mark.parametrize("options", [dict(backend="cpu"), dict(backend="cuda", host_spheres=True)])
def test_batch_requires_resident_cuda(options):
    with pytest.raises(ValueError, match="resident"):
        VBDSimulation(batch_mode="fused", **options)


@pytest.mark.parametrize("args,mode", [([], "reference"), (["--backend", "cuda"], "fused"),
                                        (["--backend", "cuda", "--batch-mode", "reference"], "reference")])
def test_viewer_cli_selection(monkeypatch, args, mode):
    from src.viewer import __main__ as entry, physics

    scene = Mock()
    monkeypatch.setitem(sys.modules, "src.viewer.polyscope_backend", Mock())
    monkeypatch.setattr(physics, "VBDSimulation", scene)
    monkeypatch.setattr(entry, "launch", Mock())
    monkeypatch.setattr(sys, "argv", ["viewer", *args])
    entry.main()
    assert scene.call_args.kwargs["batch_mode"] == mode


@pytest.mark.parametrize("dtype,tol", [("float32", 2e-6), ("float64", 1e-12)])
def test_fixed_material_and_per_body_inversion_restore(gpu, dtype, tol):
    cp = gpu
    solvers, rest = meshes("cuda", dtype)
    batch = BatchedCudaSolver(solvers)
    x = cp.asarray(rest, dtype=dtype)
    v = cp.zeros_like(x)
    v[3, 2] = -120  # only the first body's prediction inverts
    v[5, 0] = 2
    v[6, 1] = 3
    original = None
    for mu in (35., 400.):
        solvers[0].material = StableNeoHookean(mu, 4*mu)
        actual = batch.step(x, v, .01, iterations=2)
        ref = [s.step(x[a:b], v[a:b], .01, iterations=2)
               for s, a, b in zip(solvers, batch.starts, batch.starts[1:])]
        for field, parts in zip(actual, zip(*ref)):
            cp.testing.assert_allclose(field, cp.vstack(parts), atol=tol, rtol=tol)
        cp.testing.assert_array_equal(actual[0][[0, 6]], x[[0, 6]])
        if original is not None:
            assert bool(cp.any(original[:4] != actual[0][:4]))
            cp.testing.assert_array_equal(original[4:], actual[0][4:])
        original = actual[0]


@pytest.mark.parametrize("mu", [0., .3])
def test_fused_contact_force_and_hessian(gpu, mu):
    from src.collision.batch_contacts import BatchContacts
    from src.collision.sphere_contacts import SphereProxyData, make_sphere_device_contact
    from src.collision import make_device_contact

    cp = gpu
    data = SphereProxyData([1, 3, 5], [0, 1, 2], [0, 0, 0], [.5, .6, .4],
                           [0., 0., 0.], [1., .8, 1.4], geometric_weights=True)
    x = cp.zeros((6, 3), dtype=cp.float32)
    x[1, 1] = x[3, 1] = -.1  # coincident centers, ground and multiple neighbors
    x[5, 0] = .5
    prev = x.copy()
    prev[5, 2] = .01
    shift = cp.zeros_like(x, dtype=cp.float64)
    shift[5, 1] = .02
    old, predicted = prev + shift, x + shift
    ref = make_sphere_device_contact(data, k_normal=650., friction_mu=mu, eps_u=.15)
    ground = make_device_contact(plane_y=0., k_plane=1800., plane_friction_mu=.32, plane_eps_u=.15)
    fused = BatchContacts(data, shift, len(x), stiffness=650., friction=mu, eps=.15,
                          ground=(1800., .32, .15))
    ref.prepare_step(predicted, old)
    fused.prepare(predicted, old)
    assert fused.pair_count == 3
    x[5, 0] += .05  # own-side position changes without changing the frozen neighbor
    for indices in ([5, 3, 1, 0], [3], []):
        ids = cp.asarray(indices, dtype=cp.int32)
        actual = fused(x, ids, prev, .01)
        if not indices:
            assert actual[0].shape == (0, 3) and actual[1].shape == (0, 3, 3)
            continue
        plane = ground(x, ids, prev, .01)
        sphere = ref(x + shift, ids, old, .01)
        for got, g, s in zip(actual, plane, sphere):
            cp.testing.assert_allclose(got, g + s.astype(g.dtype), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("mode", ["batch", "fused"])
@pytest.mark.parametrize("model", ["legacy", "adaptive"])
def test_contact_order_drag_material_and_reset(gpu, scalar_readbacks_only, mode, model):
    cp = gpu
    ref, sim = [VBDSimulation(backend="cuda", batch_mode=m, proxy_model=model,
                              sphere_friction=.3, sync_display=False) for m in ("reference", mode)]
    for scene in (ref, sim):
        scene.solids[1].x += cp.asarray([-.4, -.35, .18])
        scene.solids[1].v[:, 2] = .7
        scene.solids[2].x[:, 1] -= .27
    sim.solids.reverse()
    for step in range(6):
        metrics = []
        for scene in (ref, sim):
            body = scene.bodies[1]
            if step == 2:
                body.stiffness = "firm"
            grab = Grab(body, 3, body.positions[3] + [.1, .4, .1]) if step in (2, 3) else None
            m = StepMetrics()
            with scalar_readbacks_only():
                scene.step((0, -9.81, 0), grab, metrics=m)
            metrics.append((m.candidate_pairs, m.active_pairs, m.ground_contacts))
            assert not m.batch_position_readbacks
        assert metrics[0] == metrics[1]
        if step == 0:
            assert min(metrics[0]) > 0
        for a, b in zip(ref.bodies, sim.bodies):
            cp.testing.assert_allclose(a.x, b.x, atol=3e-6, rtol=1e-6)
            cp.testing.assert_allclose(a.v, b.v, atol=3e-4, rtol=1e-6)
    sim.reset()
    for s in sim.solids:
        cp.testing.assert_array_equal(s.x, s.rest)
        assert not s.v.any()
    sim.solids.reverse()
    sim.sync_display = True
    sim.step((0, -9.81, 0), None)
    for s in sim.solids:
        np.testing.assert_array_equal(s.positions, s.x[s.surface].get())


def test_mixed_mesh_sdf_and_fixed_vertex(gpu, tmp_path):
    cp = gpu
    path = tmp_path / "obstacle.npz"
    xyz = np.stack(np.meshgrid(*([np.linspace(-4., 4., 33)]*3), indexing="ij"), axis=-1)
    np.savez(path, **sphere_mesh((0, 0, 0), 1), sdf_origin=np.full(3, -4.),
             sdf_cell=.25, sdf_data=np.linalg.norm(xyz, axis=-1) - 1)
    ref, sim = [VBDSimulation(backend="cuda", batch_mode=m, obstacle=path)
                for m in ("reference", "fused")]
    for scene in (ref, sim):
        scene.solids[1] = scene.bodies[1] = Solid(
            sphere_mesh((-.55, 2.41, 0.), .69, 2), "dense", (1., 0., 0.), "soft",
            "cuda", fixed_vertices=[0, 1])
    fixed = sim.bodies[-1].positions.copy()
    for _ in range(3):
        for scene in (ref, sim):
            m = StepMetrics()
            scene.step((0, 0, 0), None, metrics=m)
            assert m.batch_position_readbacks == 0
        for a, b in zip(ref.solids, sim.solids):
            cp.testing.assert_allclose(a.x, b.x, atol=3e-6)
            cp.testing.assert_allclose(a.v, b.v, atol=3e-4)
    cp.testing.assert_array_equal(sim.solids[1].x[:2], sim.solids[1].rest[:2].astype(cp.float32))
    np.testing.assert_array_equal(sim.bodies[-1].positions, fixed)


@pytest.mark.parametrize("mu", [0., .3])
def test_many_steps_on_ground(gpu, mu):
    cp = gpu
    ref, sim = [VBDSimulation(backend="cuda", batch_mode=m, sphere_friction=mu, sync_display=False)
                for m in ("reference", "fused")]
    for _ in range(90):
        for scene in (ref, sim):
            scene.step((0., -9.81, 0.), None)
    for a, b in zip(ref.solids, sim.solids):
        assert bool(cp.isfinite(b.x).all() & cp.isfinite(b.v).all())
        assert float(b.x[:, 1].min()) > -.06
        cp.testing.assert_allclose(a.x, b.x, atol=1e-3, rtol=0.)
        cp.testing.assert_allclose(a.v, b.v, atol=1e-2, rtol=0.)


def test_resolution_rebuild_preserves_scene_settings():
    scene = VBDSimulation()
    c = Controller(scene)
    selected = c.bodies[1]
    selected.stiffness, selected.finish = "firm", "wax"
    c.toggle_visibility(c.bodies[2])
    c.toggle_interaction()
    c.begin_grab(selected, selected.positions[0])
    c.playing, c.frame, c.elapsed = True, 3, .01
    c.set_sphere_faces(80)
    assert c.playing and c.grab is not None
    c.set_sphere_faces(320)
    assert not c.playing and not c.frame and not c.elapsed and c.grab is None
    assert c.selected is scene.solids[1] and c.selected is not selected
    assert (c.selected.stiffness, c.selected.finish) == ("firm", "wax")
    assert not c.bodies[2].visible
    assert all(len(s.faces) == s.tet_count == 320 for s in scene.solids)
    c.single_step()
    assert all(np.isfinite(s.x).all() for s in scene.solids)
    c.reset()
    assert scene.sphere_faces == 320


def test_cuda_rebuild_contact_cache(gpu):
    scene = VBDSimulation(backend="cuda", batch_mode="fused")
    c = Controller(scene)
    for faces in (80, 320, 1280, 80):
        c.set_sphere_faces(faces)
        assert scene._device_scene is None
        c.single_step()
        assert scene._device_scene.solids == tuple(scene.solids)
        assert all(len(s.faces) == faces and np.isfinite(s.positions).all() for s in scene.solids)


def test_dense_contact_counts_and_trajectory(gpu):
    from scripts.benchmark_batch import build, GRAVITY

    cp = gpu
    ref, sim = [build(10, m, None, 1) for m in ("reference", "fused")]
    for _ in range(5):
        stats = []
        for scene in (ref, sim):
            m = StepMetrics()
            scene.step(GRAVITY, None, metrics=m)
            stats.append((m.candidate_pairs, m.active_pairs))
        assert stats[0] == stats[1]
        for a, b in zip(ref.solids, sim.solids):
            cp.testing.assert_allclose(a.x, b.x, atol=3e-6, rtol=1e-6)
            cp.testing.assert_allclose(a.v, b.v, atol=3e-4, rtol=1e-6)
    assert min(stats[0]) > 0
