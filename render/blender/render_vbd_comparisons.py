"""Render VBD presentation comparison videos and graph-coloring stills in Blender 4.5."""

import argparse
import json
from math import pi
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import aim, cached_sphere, enable_gpu, linear_color, material, mesh_object, render_mp4, studio


COLOR_PALETTE = [
    (0.92, 0.22, 0.24),  # 0: red
    (0.15, 0.52, 0.94),  # 1: blue
    (0.12, 0.72, 0.45),  # 2: green
    (0.96, 0.65, 0.10),  # 3: amber
    (0.62, 0.30, 0.88),  # 4: purple
    (0.08, 0.76, 0.82),  # 5: cyan
    (0.95, 0.32, 0.64),  # 6: pink
    (0.68, 0.82, 0.16),  # 7: lime
    (0.95, 0.46, 0.20),  # 8: orange
    (0.32, 0.42, 0.90),  # 9: indigo
    (0.24, 0.80, 0.66),  # 10: mint
    (0.84, 0.24, 0.78),  # 11: magenta
]


def add_label(text: str, location: tuple[float, float, float], size: float = 0.24,
              color=(0.88, 0.94, 1.0)):
    curve = bpy.data.curves.new(f"Label_{text}", "FONT")
    curve.body = text
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.size = size
    obj = bpy.data.objects.new(f"Label_{text}", curve)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler.x = pi / 2
    obj.data.materials.append(material(f"Ink_{text}", color, 0.4))
    return obj


def setup_clean_studio(scene, width=1600, height=900, samples=32):
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.view_settings.look = "AgX - Medium High Contrast"
    studio(scene, dict(bounds=([-4, -2, 0], [4, 2, 4]), frames=120,
                       simulation_dt=1 / 60, config=dict(steps_per_frame=1)))
    floor = bpy.data.objects["Infinity sweep"]
    floor.active_material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (
        0.11, 0.15, 0.21, 1.0
    )
    scene.world.color = (0.09, 0.12, 0.17)


def render_solver_comparison(folder: Path, samples: int = 32, video: bool = True):
    shot = json.loads((folder / "scene.json").read_text(encoding="utf8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = shot["frames"]
    scene.render.fps = shot["fps"]
    setup_clean_studio(scene, width=1600, height=900, samples=samples)

    cam = scene.camera
    cam.animation_data_clear()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 8.4
    aim(cam, (0.0, -14.0, 2.2), (0.0, 0.0, 1.65))

    for info in shot["objects"]:
        obj, _ = cached_sphere(folder, info, shot)
        # Keep unsubdivided for explicit (which explodes), smooth subsurf 1 for xpbd/vbd
        if info["id"] != "explicit":
            sub = obj.modifiers.new("Polish", "SUBSURF")
            sub.levels, sub.render_levels = 0, 1
        add_label(info["label"], (info["x_offset"], -1.5, 3.65), size=0.26)

    enable_gpu(scene)
    for key_frame in (1, 16, 40, 62, 90):
        if key_frame <= shot["frames"]:
            scene.frame_set(key_frame)
            scene.render.filepath = str(folder / f"still_{key_frame:04d}.png")
            bpy.ops.render.render(write_still=True)

    if video:
        out_mp4 = folder / "solver_comparison.mp4"
        if out_mp4.exists():
            out_mp4.unlink()
        render_mp4(scene, out_mp4, 100, samples)


def render_scrambled_recovery(folder: Path, out_name: str, samples: int = 32, video: bool = True):
    shot = json.loads((folder / "scene.json").read_text(encoding="utf8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = shot["frames"]
    scene.render.fps = shot["fps"]
    two_up = len(shot["objects"]) > 1
    setup_clean_studio(scene, width=1600 if two_up else 1280, height=900 if two_up else 960, samples=samples)

    cam = scene.camera
    cam.animation_data_clear()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 6.2 if two_up else 3.4
    aim(cam, (0.0, -12.0, 1.85), (0.0, 0.0, 1.55))

    for info in shot["objects"]:
        obj, _ = cached_sphere(folder, info, shot)
        # Flat-ish facets make tangled -> smooth recovery crystal clear
        obj.data.polygons.foreach_set("use_smooth", np.zeros(len(obj.data.polygons), dtype=bool))
        add_label(info["label"], (info["x_offset"], -1.5, 2.75), size=0.22 if two_up else 0.19)

    enable_gpu(scene)
    hold = shot.get("hold_frames", 0)
    for key_frame in (1, hold + 3, hold + 12, hold + 30, shot["frames"]):
        if key_frame <= shot["frames"]:
            scene.frame_set(key_frame)
            scene.render.filepath = str(folder / f"{out_name}_{key_frame:04d}.png")
            bpy.ops.render.render(write_still=True)

    if video:
        out_mp4 = folder / f"{out_name}.mp4"
        if out_mp4.exists():
            out_mp4.unlink()
        render_mp4(scene, out_mp4, 100, samples)


def _colored_mesh_object(name: str, payload: dict, offset_x: float, scale: float = 1.0,
                         dot_radius: float = 0.048):
    pts = np.asarray(payload["vertices"], dtype=float) * scale
    pts[:, 0] += offset_x
    pts[:, 2] += 1.45
    faces = payload["faces"]
    obj = mesh_object(name, pts.tolist(), faces)
    obj.data.polygons.foreach_set("use_smooth", np.zeros(len(obj.data.polygons), dtype=bool))

    # Clean matte slate base mesh with subtle wireframe edges so vertex colors pop clearly
    base_mat = material(f"SlateBase_{name}", (0.16, 0.21, 0.28), 0.55, jelly=False)
    obj.data.materials.append(base_mat)

    wire_obj = mesh_object(f"{name}_wire", pts.tolist(), faces)
    wmod = wire_obj.modifiers.new("Wire", "WIREFRAME")
    wmod.thickness = 0.008 if dot_radius > 0.03 else 0.004
    wmod.use_replace = True
    wire_obj.data.materials.append(material(f"WireInk_{name}", (0.45, 0.54, 0.66), 0.45))

    # Group vertex spheres by color ID into one mesh per color (super fast & crystal clear!)
    v_colors = np.asarray(payload["vertex_colors"], dtype=int)
    u = np.linspace(0, 2 * pi, 10, endpoint=False)
    v = np.linspace(0, pi, 7)
    # Build low-poly icosphere-like unit ball template via bpy once
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=dot_radius, location=(0, 0, 0))
    tpl = bpy.context.active_object
    tpl_v = np.array([vert.co[:] for vert in tpl.data.vertices], dtype=float)
    tpl_f = np.array([poly.vertices[:] for poly in tpl.data.polygons], dtype=int)
    bpy.data.objects.remove(tpl, do_unlink=True)

    for cid in sorted(set(v_colors.tolist())):
        idx = np.flatnonzero(v_colors == cid)
        if not len(idx):
            continue
        centers = pts[idx]
        all_v = (centers[:, None, :] + tpl_v[None, :, :]).reshape(-1, 3)
        offsets = (np.arange(len(idx)) * len(tpl_v))[:, None, None]
        all_f = (tpl_f[None, :, :] + offsets).reshape(-1, 3)
        bead_obj = mesh_object(f"{name}_color_{cid}", all_v.tolist(), all_f.tolist())
        bead_obj.data.materials.append(
            material(f"Color_{name}_{cid}", COLOR_PALETTE[cid % len(COLOR_PALETTE)], 0.22, jelly=False)
        )
    return obj


def render_graph_coloring(folder: Path, samples: int = 64):
    sphere_data = json.loads((folder / "sphere_320_coloring.json").read_text(encoding="utf8"))
    tentacle_data = json.loads((folder / "tentacle_320_coloring.json").read_text(encoding="utf8"))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_clean_studio(scene, width=1920, height=1080, samples=samples)

    cam = scene.camera
    cam.animation_data_clear()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 5.4
    aim(cam, (0.0, -11.0, 2.3), (0.0, 0.0, 1.45))

    _colored_mesh_object("Sphere320Coloring", sphere_data, offset_x=-1.42, scale=1.05, dot_radius=0.055)
    _colored_mesh_object("Tentacle320Coloring", tentacle_data, offset_x=1.42, scale=1.22, dot_radius=0.022)

    add_label(f"320-Face Sphere (K = {sphere_data['num_colors']} colors)", (-1.42, -1.5, 2.68), size=0.19)
    add_label(f"320-Tentacle Ball (K = {tentacle_data['num_colors']} colors)", (1.42, -1.5, 2.68), size=0.19)

    enable_gpu(scene)
    scene.render.filepath = str(folder / "graph_coloring.png")
    bpy.ops.render.render(write_still=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=Path("build/report_renders"))
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--stills-only", action="store_true")
    parser.add_argument("--only", choices=("all", "solver_comparison", "scrambled", "graph_coloring"), default="all")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    root = args.root.resolve()
    video = not args.stills_only

    if args.only in ("all", "solver_comparison") and (root / "solver_comparison/scene.json").is_file():
        render_solver_comparison(root / "solver_comparison", samples=args.samples, video=video)
    if args.only in ("all", "scrambled") and (root / "scrambled_recovery/sphere_noise/scene.json").is_file():
        render_scrambled_recovery(root / "scrambled_recovery/sphere_noise", "sphere_noise_recovery",
                                  samples=args.samples, video=video)
    if args.only in ("all", "scrambled") and (root / "scrambled_recovery/tentacle_noise/scene.json").is_file():
        render_scrambled_recovery(root / "scrambled_recovery/tentacle_noise", "tentacle_noise_recovery",
                                  samples=args.samples, video=video)
    if args.only in ("all", "graph_coloring") and (root / "graph_coloring/tentacle_320_coloring.json").is_file():
        render_graph_coloring(root / "graph_coloring", samples=max(args.samples, 48))


if __name__ == "__main__":
    main()
