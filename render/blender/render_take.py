"""Render a C-pour frame sequence from a saved, verified Blender project."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from time import monotonic

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import enable_gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=1260)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    root = args.folder.resolve()
    root.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    shot = json.loads(Path(bpy.data.filepath).with_name("scene.json").read_text(encoding="utf8"))
    if shot["config"].get("regional_material") != {"core": [40, 600], "tentacles": [12, 180]}:
        raise ValueError("Expected C material preset")
    if (scene.frame_start, scene.frame_end, scene.render.fps) != (1, 1260, 30):
        raise ValueError("Expected 1260 frames at 30 fps")
    if not 1 <= args.first <= args.last <= scene.frame_end:
        raise ValueError("Invalid range")
    for info in shot["objects"]:
        obj = scene.objects[info["id"]]
        cache = obj.modifiers[0]
        path = Path(bpy.path.abspath(cache.filepath))
        if cache.type != "MESH_CACHE" or path.stat().st_size != 8 + 1260*(4+12*info["vertices"]):
            raise ValueError(f"Missing or incomplete cache for {obj.name}")
        sub = obj.modifiers["Surface polish"]
        sub.render_levels = 1 if args.preview else 2
        sub.use_limit_surface = False
    if len(shot["objects"]) != 216:
        raise ValueError("Expected 216 meshes")
    r = scene.render
    enable_gpu(scene)
    if scene.cycles.device != "GPU":
        raise RuntimeError("GPU unavailable")
    r.resolution_x, r.resolution_y = (960, 540) if args.preview else (3840, 2160)
    r.resolution_percentage = 100
    r.use_persistent_data = True
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    r.image_settings.compression = 15
    scene.cycles.samples = 12 if args.preview else 160
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 20
    scene.cycles.transmission_bounces = 16
    print("Validated 216 caches", r.resolution_x, scene.cycles.samples, flush=True)
    for i in range(args.first, args.last+1, 3 if args.preview else 1):
        if (root.parent / "PAUSE").exists():
            break
        dest = root / f"C_{i:04}.png"
        if dest.exists():
            continue
        if shutil.disk_usage(root).free < 5 * 1024**3:
            raise OSError("Less than 5 GiB available on output drive")
        tmp = root / f"C_{i:04}.part.png"
        t = monotonic()
        scene.frame_set(i)
        r.filepath = str(tmp)
        bpy.ops.render.render(write_still=True)
        with tmp.open("rb") as f:
            f.seek(-12, 2)
            if f.read() != bytes.fromhex("0000000049454e44ae426082"):
                raise ValueError("Incomplete PNG")
        tmp.replace(dest)
        print(f"Finished C {i} in {monotonic()-t:.2f}s", flush=True)


if __name__ == "__main__":
    main()
