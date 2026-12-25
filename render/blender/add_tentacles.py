"""Blender 4.5: add instanced visual bristles to an existing OBJ/MDD scene."""

import argparse
from math import cos, sin, tau
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import enable_gpu, material, mesh_object


def brush():
    # One shared tapered, bent strand in local +Z. Roots sit inside the core.
    rings = [(-.025, .042, 0), (.06, .037, .004), (.132, .028, .019),
             (.172, .019, .033), (.183, .009, .038)]
    points, faces = [], []
    sides = 6
    for z, r, x in rings:
        for j in range(sides):
            a = tau*j/sides
            points.append((x + r*cos(a), r*sin(a), z))
    for i in range(len(rings)-1):
        for j in range(sides):
            a, b = i*sides+j, i*sides+(j+1)%sides
            faces.append((a, b, b+sides, a+sides))
    faces.append(tuple(range(len(points)-sides, len(points))))
    tip = mesh_object("Shared filament", points, faces)
    tip.data.materials.append(material("Rose tips", (.78, .022, .205), .35))
    tip.hide_render = True
    tip.hide_set(True)

    tree = bpy.data.node_groups.new("Filaments on evaluated normals", "GeometryNodeTree")
    for direction in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    def node(kind, x, y):
        result = tree.nodes.new(kind)
        result.location = (x, y)
        return result

    source = node("NodeGroupInput", -700, 300)
    target = node("NodeGroupOutput", 520, 300)
    normal = node("GeometryNodeInputNormal", -700, -150)
    align = node("FunctionNodeAlignRotationToVector", -430, -150)
    align.axis = "Z"
    info = node("GeometryNodeObjectInfo", -440, 100)
    info.inputs["Object"].default_value = tip
    instances = node("GeometryNodeInstanceOnPoints", -80, 120)
    join = node("GeometryNodeJoinGeometry", 280, 300)
    link = tree.links.new
    link(source.outputs[0], instances.inputs["Points"])
    link(info.outputs["Geometry"], instances.inputs["Instance"])
    link(normal.outputs[0], align.inputs["Vector"])
    link(align.outputs["Rotation"], instances.inputs["Rotation"])
    link(source.outputs[0], join.inputs[0])
    link(instances.outputs[0], join.inputs[0])
    link(join.outputs[0], target.inputs[0])
    return tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--still", type=int)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--replace", action="store_true", help="rebuild the generated tentacles.blend")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    scene = bpy.context.scene
    root = Path(bpy.data.filepath).parent
    output = root / "tentacles.blend"
    balls = [obj for obj in scene.objects if any(m.type == "MESH_CACHE" for m in obj.modifiers)]
    if not bpy.data.filepath or not balls or output == Path(bpy.data.filepath) or (output.exists() and not args.replace):
        parser.error("Load a baked scene and choose a shot without tentacles.blend")
    tree = brush()
    for ball in balls:
        core = ball.modifiers.new("Reserve space for tips", "DISPLACE")
        core.mid_level, core.strength = 0, -.155
        ball.modifiers.new("Visual tentacles", "NODES").node_group = tree
    scene.render.filepath = "//frames/tentacles_"
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    if args.still:
        enable_gpu(scene)
        scene.frame_set(args.still)
        scene.cycles.samples = args.samples
        scene.render.filepath = str(root / f"tentacles_{args.still:04}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
