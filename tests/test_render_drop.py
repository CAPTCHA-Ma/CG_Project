import json
from pathlib import Path
import struct

import numpy as np
import pytest

from scripts.prepare_teapot import prepare
from scripts.measure_pour import shape_metrics
from scripts.simulate_scene import bake, expand_pour, make_scene
from src.geometry.io_mesh import load_surface_mesh, save_obj
from src.geometry.test_meshes import make_box
from src.geometry.sdf import SDF
from src.io.mdd import blender_positions, mdd_writer


def small_shot():
    config = Path(__file__).parents[1] / "configs/material_drop.json"
    cfg = json.loads(config.read_text(encoding="utf8"))
    cfg.update(frames=4, steps_per_frame=2, sphere_faces=80, iterations=2, substeps=1)
    return cfg


def test_three_ball_surface_cache(tmp_path):
    cfg = small_shot()
    cfg["spheres"][0]["velocity"] = [0, 0, 1]
    shot = json.loads(bake(cfg, tmp_path, "cpu").read_text(encoding="utf8"))
    assert shot["playback_speed"] == 1 and len(shot["objects"]) == 3
    for item in shot["objects"]:
        mesh, faces = load_surface_mesh(tmp_path / item["mesh"])
        assert mesh.shape == (42, 3) and faces.shape == (80, 3)
        data = (tmp_path / item["cache"]).read_bytes()
        assert struct.unpack_from(">ii", data) == (4, 42)
        np.testing.assert_allclose(np.frombuffer(data, ">f4", 4, 8), np.arange(4) / 30)
        verts = np.frombuffer(data, ">f4", offset=24).reshape(4, 42, 3)
        np.testing.assert_allclose(verts[0], mesh, atol=1e-6)
        assert np.all(np.diff(verts[:, :, 2], axis=0) < 0)
        if item["id"] == "cobalt":
            np.testing.assert_allclose(verts[-1, :, 1] - verts[0, :, 1], -.1, atol=1e-6)
    with pytest.raises(FileExistsError):
        bake(cfg, tmp_path, "cpu")


def test_cache_rejects_invalid_frames(tmp_path):
    np.testing.assert_array_equal(blender_positions([[1, 2, 3]]), [[1, -3, 2]])
    for points in (np.zeros((1, 3)), np.full((2, 3), np.nan)):
        with pytest.raises(ValueError, match="sample"):
            with mdd_writer(tmp_path / "bad.mdd", 1, 2, 30) as write:
                write(points)
    with pytest.raises(ValueError, match="Expected"):
        with mdd_writer(tmp_path / "short.mdd", 2, 2, 30) as write:
            write(np.zeros((2, 3)))


def test_bake_rejects_duplicate_ids():
    cfg = small_shot()
    cfg["spheres"][1]["id"] = "Cobalt"
    with pytest.raises(ValueError, match="duplicate"):
        make_scene(cfg, "cpu")


def test_static_surface_matches_sdf_and_delayed_release(tmp_path):
    source, obstacle = tmp_path / "pot.obj", tmp_path / "pot.npz"
    points, triangles = make_box()
    points += [0, .25, 2]
    save_obj(source, points, triangles)
    prepare(source, obstacle, scale=1.5, resolution=16)
    sdf = SDF.from_npz(obstacle)
    assert sdf.query_sdf([0, .75, -.375])[0] < 0
    cfg = small_shot()
    cfg["teapot"] = str(obstacle)
    cfg["spheres"][1]["start_frame"] = 3
    root = tmp_path / "shot"
    shot = json.loads(bake(cfg, root, "cpu").read_text())
    pot, = shot["static"]
    assert "cache" not in pot
    mesh, faces = load_surface_mesh(root / pot["mesh"])
    points[:, 2] -= points[:, 2].min()
    np.testing.assert_allclose(mesh, points * 1.5)
    np.testing.assert_array_equal(faces, triangles)
    delayed = shot["objects"][1]
    assert delayed["start_frame"] == 3
    frames = np.fromfile(root / delayed["cache"], ">f4", offset=24).reshape(4, 42, 3)
    np.testing.assert_array_equal(frames[0], frames[2])
    assert np.all(frames[3, :, 2] < frames[2, :, 2])


@pytest.mark.parametrize("frame", [0, 5, 1.5])
def test_invalid_release(frame):
    cfg = small_shot()
    cfg["spheres"][0]["start_frame"] = frame
    with pytest.raises(ValueError, match="start_frame"):
        make_scene(cfg, "cpu")


def test_large_pour():
    config = Path(__file__).parents[1] / "configs/teapot_large.json"
    cfg = json.loads(config.read_text(encoding="utf8"))
    balls = expand_pour(cfg)["spheres"]
    assert len(balls) == len({b["id"] for b in balls}) == 216
    assert balls[-1]["start_frame"] < cfg["frames"]
    for layer in range(24):
        batch = balls[9*layer:9*layer+9]
        assert {b["start_frame"] for b in batch} == {1 + layer * 34}
        pos = np.array([b["position"] for b in batch])
        r = cfg["pour"]["radius"]
        assert np.linalg.norm(pos[:, [0, 2]], axis=1).max() + r < .638 * 7
        a, b = np.triu_indices(9, 1)
        assert np.linalg.norm(pos[a] - pos[b], axis=1).min() > 2 * r
    cfg["pour"]["spacing"] = 1.
    with pytest.raises(ValueError, match="pour"):
        expand_pour(cfg)


def test_volume_preserving_compression():
    vertices, faces = make_box()
    compressed = vertices * [2., 1., .5] + [3., -1., 8.]
    metrics = shape_metrics(np.stack([vertices, compressed]), faces)
    np.testing.assert_allclose(metrics[1], [8., .5, 1.5, 1.])


@pytest.mark.parametrize("name", ["soft", "gel"])
def test_material_comparison_preserves_release_schedule(name):
    folder = Path(__file__).parents[1] / "configs"
    reference = json.loads((folder / "teapot_large.json").read_text())
    cfg = json.loads((folder / f"teapot_{name}.json").read_text())
    reference["pour"]["stiffness"] = name
    reference["render_inset"] = 0.
    if name == "gel":
        reference["glass_clearance"] = .075
    assert cfg == reference
    mini = small_shot()
    mini["spheres"][0]["stiffness"] = name
    assert make_scene(mini, "cpu").solids[0].stiffness == name
