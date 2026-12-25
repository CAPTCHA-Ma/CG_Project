"""Render two synchronized 216-ball pours, coloured by vertical height loss."""

import argparse
import json
from math import pi
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import mesh_object, read_mesh


def label(text, x, z, size):
    font = bpy.data.curves.new("Label", "FONT")
    font.body, font.size, font.align_x = text, size, "CENTER"
    obj = bpy.data.objects.new("Label", font)
    bpy.context.collection.objects.link(obj)
    obj.location, obj.rotation_euler = (x, -10, z), (pi/2, 0, 0)
    return font


def load(root, shot, offset):
    infos = shot["objects"]
    points, faces = read_mesh(root, infos[0])
    n, frames = len(points), shot["frames"]
    if any(o["vertices"] != n or o["triangles"] != len(faces)
           or read_mesh(root, o)[1] != faces for o in infos):
        raise ValueError("Comparison requires uniform sphere topology")
    # The built-in spheres share one indexed surface. Pack the entire batch
    # into a single dynamic mesh to keep preview updates inexpensive.
    starts = np.array([o["start_frame"] for o in infos])
    samples = np.stack([np.memmap(root/o["cache"], mode="r", dtype=">f4",
                                  offset=8+4*frames, shape=(frames, n, 3))
                        for o in infos], axis=1)
    triangles = np.array(faces)[None] + n*np.arange(len(infos))[:, None, None]
    obj = mesh_object("Layer study", points*len(infos), triangles.reshape(-1, 3).tolist())
    obj.location.x = offset
    colors = obj.data.color_attributes.new(name="Height", type="FLOAT_COLOR", domain="POINT")
    height = np.ptp(samples[0, :, :, 2], axis=1)
    label(infos[0]["stiffness"].upper(), offset, 13.95, .78)
    # Outline the actual glass at the central vertical section, behind the balls.
    vertices, triangles = read_mesh(root, shot["static"][0])
    v = np.array(vertices)
    neighbors = {}
    for a, b, c in triangles:
        for i, j in [(a,b), (b,c), (c,a)]:
            if abs(v[i,1]) < 1e-5 and abs(v[j,1]) < 1e-5:
                neighbors.setdefault(i, set()).add(j)
                neighbors.setdefault(j, set()).add(i)
    # Start at the base and ignore disconnected spout and handle sections.
    pending = [min(neighbors, key=lambda i: v[i,2])]
    edges = set()
    while pending:
        i = pending.pop()
        for j in neighbors.pop(i, ()):
            edges.add(tuple(sorted((i,j))))
            pending.append(j)
    curve = bpy.data.curves.new("Vessel section", "CURVE")
    curve.dimensions, curve.bevel_depth, curve.bevel_resolution = "3D", .025, 1
    for a, b in edges:
        line = curve.splines.new("POLY")
        line.points.add(1)
        for pt, i in zip(line.points, (a,b)):
            pt.co = (v[i,0]+offset, 8, v[i,2], 1)
    bpy.context.collection.objects.link(bpy.data.objects.new("Vessel", curve))

    def update(frame):
        xyz = samples[frame-1].copy()
        loss = 1 - np.ptp(xyz[:,:,2], axis=1)/height
        value = np.clip(loss/.35, 0, 1)[:, None]
        cold, hot = np.array([.055,.49,.95,1]), np.array([1,.095,.014,1])
        rgba = np.repeat(cold + value*(hot-cold), n, axis=0).astype("f")
        xyz[starts > frame] += 100
        obj.data.vertices.foreach_set("co", xyz.ravel())
        colors.data.foreach_set("color", rgba.ravel())
        obj.data.update()
        return int((starts <= frame).sum())
    return update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shots", type=Path, nargs=2)
    parser.add_argument("--still", type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    shots = [json.loads((root/"scene.json").read_text()) for root in args.shots]
    for key in ("frames", "fps", "playback_speed", "simulation_dt"):
        if shots[0][key] != shots[1][key]:
            raise ValueError("Mismatched timing")
    if [o["start_frame"] for o in shots[0]["objects"]] != [o["start_frame"] for o in shots[1]["objects"]]:
        raise ValueError("Mismatched release schedule")
    updates = [load(root, shot, x) for root, shot, x in zip(args.shots, shots, [-7.65,7.65])]
    status = label("", 0, -.83, .53)

    def animate(scene):
        counts = [update(scene.frame_current) for update in updates]
        status.body = (f"BALLS   {counts[0]:03}    /    FRAME   {scene.frame_current:03}        "
                       "HEIGHT LOSS     BLUE   0%     /     ORANGE   35%+")

    bpy.app.handlers.frame_change_pre.append(animate)
    cam = bpy.data.cameras.new("Elevation")
    cam.type, cam.ortho_scale = "ORTHO", 31.4
    scene.camera = bpy.data.objects.new("Elevation", cam)
    scene.collection.objects.link(scene.camera)
    scene.camera.location, scene.camera.rotation_euler = (0,-40,6.65), (pi/2,0,0)
    r = scene.render
    r.engine = "BLENDER_WORKBENCH"
    s = scene.display.shading
    s.light, s.color_type, s.background_type = "STUDIO", "VERTEX", "WORLD"
    scene.world = bpy.data.worlds.new("Slate")
    scene.world.color = (.012,.022,.048)
    scene.display.render_aa = "FXAA"
    scene.view_settings.view_transform = "Standard"
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1280, 720, 100
    r.fps, scene.frame_end = shots[0]["fps"], shots[0]["frames"]
    root = args.shots[1].resolve()
    if args.still:
        scene.frame_set(args.still)
        r.filepath = str(root/f"compare_{args.still:04}.png")
        bpy.ops.render.render(write_still=True)
    else:
        if (root/"compare.mp4").exists():
            parser.error("Output compare.mp4 already exists")
        r.image_settings.file_format = "FFMPEG"
        r.ffmpeg.format, r.ffmpeg.codec = "MPEG4", "H264"
        r.ffmpeg.constant_rate_factor = "HIGH"
        r.filepath = str(root/"compare.mp4")
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
