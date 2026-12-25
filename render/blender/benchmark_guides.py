"""Render one benchmark frame from dynamic MDD guides, interpolating edge and face strands."""

import argparse
import json
from pathlib import Path
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import cached_sphere, enable_gpu, glass_teapot, material, read_mesh, studio


def fibers(root, info, shot, guide, frame):
    count, nodes = guide["guides"], guide["nodes"]
    if info["vertices"] != count:
        raise ValueError("Use one physical guide per sphere vertex for this render")
    start = info["start_frame"]
    total = shot["frames"]-start+1
    path = root/"strands"/(info["id"]+".mdd")
    if np.fromfile(path, ">i4", count=2).tolist() != [total, count*nodes]:
        raise ValueError(f"Mismatch in {path}")
    return np.fromfile(path, ">f4", count=count*nodes*3,
                       offset=8+4*total+(frame-start)*count*nodes*12).reshape(count, nodes, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=Path)
    parser.add_argument("--frame", type=int, default=900)
    parser.add_argument("--samples", type=int, default=32)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    root = args.shot.resolve()
    shot = json.loads((root/"scene.json").read_text())
    guide = json.loads((root/"strands/guides.json").read_text())
    if not 1 <= args.frame <= shot["frames"]:
        parser.error("frame out of range")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_end = shot["frames"]
    scene.render.engine = "CYCLES"
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    scene.render.resolution_percentage = 100
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles_curves.shape = "THICK"
    scene.cycles_curves.subdivisions = 1
    scene.view_settings.look = "AgX - Medium High Contrast"
    glass_teapot(root, shot["static"][0], scene)
    studio(scene, shot)
    enable_gpu(scene)
    t = time.perf_counter()
    chains = []
    for info in shot["objects"]:
        if info["start_frame"] > args.frame:
            continue
        obj, _ = cached_sphere(root, info, shot)
        sub = obj.modifiers.new("Smooth body", "SUBSURF")
        sub.render_levels = 1
        core = obj.modifiers.new("Inset", "DISPLACE")
        core.mid_level, core.strength = 0., -.115
        chains.append(fibers(root, info, shot, guide, args.frame))
    _, faces = read_mesh(root, shot["objects"][0])
    faces = np.asarray(faces)
    edges = np.unique(np.sort(faces[:, [[0,1],[1,2],[2,0]]].reshape(-1,2), axis=1), axis=0)
    x = np.stack(chains)
    # All six points, including the bent tips, interpolate in the same basis.
    xyz = np.concatenate([x, x[:, edges].mean(axis=2), x[:, faces].mean(axis=2)], axis=1)
    nodes = guide["nodes"]
    count = xyz.shape[0]*xyz.shape[1]
    hair = bpy.data.hair_curves.new("Dynamic strands")
    hair.add_curves([nodes]*count)
    hair.attributes["position"].data.foreach_set("vector", xyz.astype("f").ravel())
    radius = hair.attributes.new("radius", "FLOAT", "POINT")
    radius.data.foreach_set("value", np.tile(np.linspace(.038, .011, nodes, dtype="f"), count))
    hair.materials.append(material("Rose filaments", (.78,.022,.205), .37))
    bpy.context.collection.objects.link(bpy.data.objects.new("Guide benchmark", hair))
    scene.frame_set(args.frame)
    scene.render.filepath = str(root/f"dynamic_{args.frame:04}.png")
    print(f"{count} curves, setup {time.perf_counter()-t:.2f} s")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
