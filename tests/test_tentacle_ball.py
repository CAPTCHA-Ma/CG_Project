"""Mesh conformity, volume, VBD coupling and cache regressions."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.measure_tentacles import bends
from scripts.compare_stiffness import metrics
from scripts.simulate_scene import bake, expand_pour, make_scene, tet_stats
from src.geometry.graph_coloring import verify_coloring
from src.geometry.tentacle_ball import tentacle_ball
from src.geometry.test_meshes import make_icosphere


@pytest.mark.parametrize("level", [1, 2])
def test_conforming_ball(level):
    m = tentacle_ball([1, 2, 3], .91, level)
    v, f = make_icosphere(1., level)
    t = m["tets"]
    assert t.shape == (16*len(f),4)
    assert len(m["surface_indices"]) == len(v)+12*len(f)
    assert m["surface_F"].shape == (25*len(f),3)
    assert verify_coloring(t, m["colors"])
    assert np.all(m["W"] > 0)
    # The base faces are shared by the outer core and the first prism.
    keys = np.sort(t[:, [[0,1,2],[0,1,3],[0,2,3],[1,2,3]]].reshape(-1,3),axis=1)
    faces, counts = np.unique(keys, axis=0, return_counts=True)
    assert counts.max() == 2
    inside = set(map(tuple, faces[counts == 2]))
    assert set(map(tuple, np.sort(f+1+len(v), axis=1))) <= inside
    # One connected sealed surface, with each edge oriented both ways.
    boundary = m["surface_F"]
    edges = boundary[:, [[0,1],[1,2],[2,0]]].reshape(-1,2)
    directed = set(map(tuple, edges))
    assert len(directed) == len(edges)
    assert directed == set(map(tuple, edges[:,::-1]))
    assert len(m["surface_indices"])-len(edges)//2+len(boundary) == 2
    a,b,c = m["surface_V"][boundary].transpose(1,0,2)
    np.testing.assert_allclose((a*np.cross(b,c)).sum()/6, m["W"].sum(), rtol=1e-8)
    assert bends(m["surface_V"]).max() < 1e-7


def single_ball():
    cfg = json.loads((Path(__file__).parents[1]/"configs/teapot_integrated.json").read_text())
    del cfg["teapot"], cfg["pour"]
    cfg.update(sphere_faces=80, iterations=2, substeps=1, frames=3,
               spheres=[dict(id="test", position=[0,1,0], radius=.91,
                             stiffness="standard", color="#BB2266")])
    return cfg


def test_core_responds_to_local_tip_motion():
    cfg = single_ball()
    sim = make_scene(cfg, "cpu")
    s, = sim.solids
    np.testing.assert_allclose(tet_stats(sim.solids)[:3], [1,1,1], atol=1e-10)
    tip = s.surface[-3:]
    s.v[tip, 0] = .3
    before = s.x.copy()
    # The tip has no prescribed motion after this impulse.
    for _ in range(3):
        sim.step(np.zeros(3), None)
    assert bends(s.positions).max() > 0.1
    assert np.max(np.abs(s.x[s.surface[:42]]-before[s.surface[:42]])) > 1e-9
    assert tet_stats(sim.solids)[0] > 0


def test_regional_material_preserves_geometry_and_mass():
    cfg = single_ball()
    base, = make_scene(cfg, "cpu").solids
    cfg["regional_material"] = dict(core=[40, 600], tentacles=[12, 180])
    graded, = make_scene(cfg, "cpu").solids
    np.testing.assert_array_equal(base.rest, graded.rest)
    np.testing.assert_array_equal(base.masses, graded.masses)
    np.testing.assert_array_equal(base.solver._tets, graded.solver._tets)
    scale = graded.solver._material_scale
    # A displaced tip only strains the tentacles. A displaced center only strains the core.
    for vertex, region, params in [(0, slice(0, 320), [40, 600]),
                                   (-1, slice(320, None), [12, 180])]:
        np.testing.assert_allclose(scale[region] * [120, 480],
                                   np.broadcast_to(params, scale[region].shape))
        x = graded.rest.copy()
        x[vertex, 0] += .02
        ref = make_scene(single_ball(), "cpu").solids[0].solver
        ref.material = type(ref.material)(*params)
        assert graded.solver.elastic_energy(x) == pytest.approx(ref.elastic_energy(x), abs=1e-12)
    assert make_scene(single_ball(), "cpu").solids[0].solver._material_scale is None
    cfg["regional_material"]["tentacles"][0] = 0
    with pytest.raises(ValueError, match="positive"):
        make_scene(cfg, "cpu")


def test_fixed_surface_export(tmp_path):
    shot = json.loads(bake(single_ball(), tmp_path, "cpu").read_text())
    assert len(shot["objects"]) == 1
    assert shot["objects"][0]["vertices"] == 1002
    assert "release_lift" not in shot["objects"][0]
    assert len(list((tmp_path/"cache").glob("*.mdd"))) == 1
    assert (tmp_path/"cache/test.mdd").stat().st_size == 8+3*4+3*1002*12
    stats = np.loadtxt(tmp_path/"quality.csv", delimiter=",", skiprows=1)
    assert stats.shape == (3,8) and stats[:,2].min() > 0


def test_staggered_release():
    cfg = json.loads((Path(__file__).parents[1]/"configs/teapot_integrated.json").read_text())
    balls = expand_pour(cfg)["spheres"]
    positions = np.array([b["position"] for b in balls]).reshape(24, 9, 3)
    i, j = np.triu_indices(9, 1)
    assert np.linalg.norm(positions[:, i]-positions[:, j], axis=2).min() > 2*balls[0]["radius"]
    central = np.linalg.norm(positions[:, :, [0, 2]], axis=2).min(axis=1)
    assert np.allclose(central.reshape(-1, 3), [0., 3.14, 3.14])
    cfg["pour"]["ring_radius"] = 1.
    with pytest.raises(ValueError, match="Overlapping ring"):
        expand_pour(cfg)


def test_new_layer_clears_earlier_bodies(tmp_path):
    cfg = single_ball()
    cfg["frames"] = 2
    cfg["spheres"].append({**cfg["spheres"][0], "id": "late", "start_frame": 2})
    shot = json.loads(bake(cfg, tmp_path, "cpu").read_text())
    assert shot["objects"][1]["release_lift"] > 0
    early, late = [np.fromfile(tmp_path/o["cache"], ">f4", offset=16).reshape(2, -1, 3)
                   for o in shot["objects"]]
    assert late[1,:,2].min() - early[1,:,2].max() == pytest.approx(.05, abs=1e-6)
    with pytest.raises(ValueError, match="released"):
        metrics(tmp_path, 1, 2)
    row = metrics(tmp_path, 2, 2)
    assert row["median_nearest_m"] == pytest.approx(
        np.linalg.norm(late[1,:42].mean(0)-early[1,:42].mean(0)), abs=1e-6)
    assert abs(row["first_core_compression_pct"]) < 1e-4


def test_flex_pour_only_changes_duration_and_material():
    folder = Path(__file__).parents[1]/"configs"
    baseline = json.loads((folder/"teapot_spread.json").read_text())
    flex = json.loads((folder/"teapot_flex.json").read_text())
    assert flex.pop("frames") - baseline.pop("frames") == 360
    regions = flex.pop("regional_material")
    assert np.all(np.array(regions["tentacles"]) < regions["core"])
    assert baseline == flex


def test_spread_at_mouth():
    cfg = json.loads((Path(__file__).parents[1]/"configs/teapot_spread.json").read_text())
    target = cfg["pour"]["spread"]
    for b in expand_pour(cfg)["spheres"]:
        p = np.array(b["position"])
        v = np.array(b["velocity"])
        projected = p + target["seconds"] * v
        assert v[1] == -2.
        radius = target["radius"] if np.linalg.norm(p[[0, 2]]) else 0.
        assert np.linalg.norm(projected[[0, 2]]) == pytest.approx(radius)


@pytest.mark.parametrize("lagged", [False, True])
def test_sdf_friction_smoothing_matches_device_formula(lagged):
    from src.collision.collision import make_contact_batch
    from src.collision.sdf_gpu import sdf_contact_terms_xp

    class Accumulator:
        force = np.zeros((1,3))
        hessian = np.zeros((1,3,3))

        def add_force_hessian(self, i, force, hessian):
            self.force[i] += force
            self.hessian[i] += hessian

    x = np.array([[.5, .48, .5]])
    prev = x - [.0002, 0, 0]
    acc = Accumulator()
    dt = 1/240
    query = lambda p: (p[1]-.5, np.array([0.,1.,0.]))
    callback = make_contact_batch(sdf_query=query, friction_mu=.32, sdf_eps_u=.15, lagged_friction=lagged)
    callback(x, [0], acc, prev, dt)
    grid = np.indices((2,2,2))[1]-.5
    force, hessian = sdf_contact_terms_xp(np, x, prev, dt, np.zeros(3), 1., grid,
                                          friction_mu=.32, eps_u=.15, lagged_friction=lagged)
    np.testing.assert_allclose(acc.force, force, atol=1e-9)
    np.testing.assert_allclose(acc.hessian, hessian, atol=1e-9)


def test_fused_contact_changes_both_bodies():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("No CUDA device")
    cfg = single_ball()
    a, = cfg["spheres"]
    a["position"] = [-.89, 2, 0]
    cfg["spheres"].append({**a, "id":"other", "position":[.89, 2, 0]})
    sim = make_scene(cfg, "cuda")
    sim.step(np.zeros(3), None)
    assert sim._device_scene.contact.pair_count > 0
    assert all(float(cp.linalg.norm(s.v)) > 0 for s in sim.solids)
    assert tet_stats(sim.solids)[0] > 0
