"""Render a saved Blender shot, including any artistic edits, without rebaking."""

import argparse
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import enable_gpu, render_mp4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not bpy.data.filepath or args.samples < 1:
        parser.error("Load a saved .blend and use a positive sample count")
    target = args.output or Path(bpy.data.filepath).with_suffix(".mp4")
    if target.suffix.lower() != ".mp4" or target.exists():
        parser.error(f"Choose a new MP4 output path: {target}")
    scene = bpy.context.scene
    for obj in scene.objects:
        for mod in obj.modifiers:
            if mod.type == "MESH_CACHE" and not Path(bpy.path.abspath(mod.filepath)).is_file():
                raise FileNotFoundError(mod.filepath)
    enable_gpu(scene)
    render_mp4(scene, target.resolve(), 100, args.samples)


if __name__ == "__main__":
    main()
