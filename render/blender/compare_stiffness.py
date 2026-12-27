"""Side-by-side, constant-scale view of four real contact pairs (Blender 4.5)."""

import argparse
import json
from math import pi
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import aim, cached_sphere, enable_gpu, material, render_mp4, studio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--frame", type=int, default=200)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    root = args.root.resolve()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 174, 200
    render = scene.render
    render.engine = "CYCLES"
    render.fps = 12
    render.resolution_x, render.resolution_y, render.resolution_percentage = 2880, 1200, 100
    scene.cycles.samples = 72
    scene.cycles.use_denoising = True
    scene.view_settings.look = "AgX - Medium High Contrast"
    studio(scene, dict(bounds=([0,0,0],[8,4,4]), frames=200, simulation_dt=1/60,
                       config=dict(steps_per_frame=1)))
    floor = bpy.data.objects["Infinity sweep"]
    floor.location.z = .84
    floor.active_material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (
        .13, .21, .28, 1.)
    cam = scene.camera
    cam.animation_data_clear()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 9.25
    aim(cam, (0,-18,4.65), (0,0,2.05))
    ink = material("Lettering", (.80,.91,1.), .48)
    for i, name in enumerate(("reference", "uniform", "flex", "pliable")):
        folder = root/name
        shot = json.loads((folder/"scene.json").read_text(encoding="utf8"))
        dx = 2.27*(i-1.5)
        for index, color in [(5, "#DD216E"), (32, "#FF7648")]:
            info = shot["objects"][index-1]
            if info["id"] != f"jelly_{index:03}" or info["start_frame"] > scene.frame_start:
                raise ValueError("Expected the central pair from a four-batch spread")
            obj, _ = cached_sphere(folder, dict(info, color=color), shot)
            obj.location.x = dx
            sub = obj.modifiers.new("Polish", "SUBSURF")
            sub.levels, sub.render_levels = 0, 2
            sub.use_limit_surface = False
            sub.quality = 1
        label = bpy.data.curves.new(name, "FONT")
        label.body = "ABCD"[i]
        label.align_x = label.align_y = "CENTER"
        label.size = .23
        marker = bpy.data.objects.new(name, label)
        bpy.context.collection.objects.link(marker)
        marker.location = dx, -2.0, .975
        marker.rotation_euler.x = pi/2
        marker.data.materials.append(ink)
    enable_gpu(scene)
    scene.frame_set(args.frame)
    render.filepath = str(root/f"pair_{args.frame}.png")
    bpy.ops.render.render(write_still=True)
    if args.video:
        render_mp4(scene, root/"pair.mp4", 60, 24)


if __name__ == "__main__":
    main()
