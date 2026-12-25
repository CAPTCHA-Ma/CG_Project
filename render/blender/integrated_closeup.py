"""A cutaway of three central bodies from a 320-face integrated teapot bake."""

import argparse
from math import cos, sin
from pathlib import Path
import struct
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import aim, cached_sphere, enable_gpu, render_mp4, studio


def detail(root, target, scene, index, color):
    # Use complete frames up to 189, even while later layers are still baking.
    name = f"jelly_{index:03}"
    mesh, cache = f"meshes/{name}.obj", f"cache/{name}.mdd"
    with (root/cache).open("rb") as src:
        total, count = struct.unpack(">ii", src.read(8))
        if total < scene.frame_end or count != 4002:
            raise ValueError("Expected the integrated 320-face pour")
        src.seek(8+4*total)
        size = 12*count*scene.frame_end
        data = src.read(size)
        if len(data) != size:
            raise ValueError("The requested simulation frames have not been written yet")
    with (target/cache).open("wb") as dst:
        dst.write(struct.pack(">ii", scene.frame_end, count))
        dst.write((np.arange(scene.frame_end)/scene.render.fps).astype(">f4").tobytes())
        dst.write(data)
    (target/mesh).write_bytes((root/mesh).read_bytes())
    info = dict(id=name, stiffness="standard", color=color, vertices=count,
                triangles=8000, mesh=mesh, cache=cache)
    obj, _ = cached_sphere(target, info, dict(frames=scene.frame_end, fps=scene.render.fps,
                                             config=dict(tentacles=True, sphere_faces=320)))
    sub = obj.modifiers.new("Surface polish", "SUBSURF")
    sub.levels, sub.render_levels = 1, 2
    sub.quality = 2
    sub.use_limit_surface = False
    return obj, cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=Path)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    root = args.shot.resolve()
    target = root/"detail"
    target.mkdir(exist_ok=False)
    (target/"cache").mkdir()
    (target/"meshes").mkdir()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 70, 189
    r = scene.render
    r.engine = "CYCLES"
    r.fps = 24
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 1080, 100
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    items = [detail(root, target, scene, i, color)
             for i, color in [(5,"#E71C69"), (14,"#FF7951"), (23,"#B252D9")]]
    # Hide the glass and other balls. Mark the actual inner base at Z=0.84.
    studio(scene, dict(bounds=([0,0,0],[6,6,5]), frames=189, simulation_dt=1/60,
                       config=dict(steps_per_frame=1)))
    floor = bpy.data.objects["Infinity sweep"]
    floor.location.z = .84
    base = floor.active_material.node_tree.nodes.get("Principled BSDF").inputs
    base["Base Color"].default_value = (.09,.18,.23,1.)
    base["Roughness"].default_value = .235
    scene.world.color = (.10,.14,.20)
    cam = scene.camera
    cam.animation_data_clear()
    cam.data.lens = 86
    for frame, angle, z, width, rise in [
        (70,-.34,2.45,5.65,1.45), (83,-.26,1.73,3.9,1.2),
        (100,-.12,1.9,3.96,.84), (113,.04,2.21,3.6,.42),
        (130,.17,2.24,3.45,.38), (145,.32,2.64,5.7,.75),
        (163,.46,2.86,7.75,1.14), (189,.62,2.79,7.95,1.55),
    ]:
        d = width*cam.data.lens/cam.data.sensor_width
        aim(cam, (d*sin(angle), -d*cos(angle), z+rise), (0,0,z))
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_euler", frame=frame)
    enable_gpu(scene)
    scene.frame_set(113)
    r.filepath = "//frames/contact_"
    for obj, path in items:
        obj.modifiers[0].filepath = "//"+path
    bpy.ops.wm.save_as_mainfile(filepath=str(target/"contact.blend"), relative_remap=False)
    if args.video:
        render_mp4(scene, target/"contact.mp4", 100, args.samples)


if __name__ == "__main__":
    main()
