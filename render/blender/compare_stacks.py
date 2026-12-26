"""Render equal-scale stills from verified teapot projects and assemble a 2x2 board."""

import argparse
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import aim, enable_gpu


def panel(path, frame, target):
    bpy.ops.wm.open_mainfile(filepath=str(path.resolve()))
    scene = bpy.context.scene
    if frame > scene.frame_end:
        raise ValueError(f"Missing frame {frame} in {path}")
    scene.frame_set(frame)
    cam = scene.camera
    cam.animation_data_clear()
    cam.data.lens = 62
    aim(cam, (4., -46., 15.7), (.4, 0, 7.4))
    enable_gpu(scene)
    scene.cycles.samples = 80
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1440, 1080, 100
    r.image_settings.file_format = "PNG"
    r.filepath = str(target)
    bpy.ops.render.render(write_still=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="stiffness experiment folder")
    parser.add_argument("baseline", type=Path, help="original 900-frame spread .blend")
    parser.add_argument("--assemble", action="store_true", help="reuse existing rendered panels")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    root = args.root.resolve()
    panels = [("A", args.baseline, 900),
              ("B", root/"full_uniform/scene.blend", 900),
              ("C", root/"full_flex/scene.blend", 900),
              ("C", root/"full_flex/scene.blend", 1260)]
    if not args.assemble:
        for name, path, frame in panels:
            panel(path, frame, root/f"{name}_{frame}.png")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.view_settings.view_transform = "Standard"
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = 2880, 2160, 100
    strips = scene.sequence_editor_create().strips
    for i, (name, _, frame) in enumerate(panels):
        x, y = i%2, 1-i//2
        image = strips.new_image(f"{name}_{frame}", str(root/f"{name}_{frame}.png"),
                                 i+1, 1, fit_method="ORIGINAL")
        image.transform.offset_x = (x-.5)*1440
        image.transform.offset_y = (y-.5)*1080
        label = strips.new_effect(f"Title {i}", "TEXT", 5+i, 1, frame_end=2)
        label.text = f"{name}    /    {frame}"
        label.font_size = 38
        label.location = (.066+x*.5, .46+y*.5)
        label.use_shadow = True
    r.image_settings.file_format = "PNG"
    r.filepath = str(root/"stacks.png")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
