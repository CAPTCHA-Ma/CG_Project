"""Compare normal-following strands and solved MDD guides on the same three bodies."""

from math import pi
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import mesh_object, read_mesh
from compare_pours import label


def unit(a):
    return a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-7)


def tubes(x):
    # Small pentagonal tubes, drawn one for each physical guide.
    tangent = unit(np.gradient(x, axis=1))
    side = unit(np.cross(tangent, [.32, .68, .9]))
    up = np.cross(tangent, side)
    a = np.arange(5)*2*pi/5
    radial = side[:,:,None]*np.cos(a)[:,None]+up[:,:,None]*np.sin(a)[:,None]
    return x[:,:,None]+radial*np.linspace(.028, .012, x.shape[1])[None,:,None,None]


def batch(root, shot, info, nodes):
    start = info["start_frame"]
    count, n = shot["frames"], info["vertices"]
    surface = np.memmap(root/info["cache"], ">f4", "r", offset=8+4*count, shape=(count,n,3))
    frames = count-start+1
    guide = np.memmap(root/"strands"/(info["id"]+".mdd"), ">f4", "r",
                      offset=8+4*frames, shape=(frames,n,nodes,3))
    points, faces = read_mesh(root, info)
    a = np.arange(n*nodes*5).reshape(n,nodes,5)[:, :-1]
    b = np.roll(a,-1,axis=2)
    quads = np.stack([a,b,b+5,a+5],axis=-1).reshape(-1,4).tolist()
    objects = []
    for shift in (-2.1,2.1):
        body = mesh_object("Core", points, faces)
        strands = mesh_object("Guides", [(0.,0.,0.)]*(n*nodes*5), quads)
        for obj, color in [(body, (.09,.18,.31,1)), (strands, (.1,.74,.9,1))]:
            obj.location.x = shift
            field = obj.data.color_attributes.new(name="Tint", type="FLOAT_COLOR", domain="POINT")
            field.data.foreach_set("color", np.tile(np.array(color, "f"),len(obj.data.vertices)))
        objects.append((body,strands))

    def update(frame):
        x = guide[frame-start].astype("f")
        normal = unit(surface[frame-1]-x[:,0])
        side = unit(np.cross(normal, [.37,.67,.64]))
        t = np.linspace(0,1,nodes)[None,:,None]
        rest = x[:,:1]+.215*t*normal[:,None]+.035*t**2*side[:,None]
        deviation = np.linalg.norm(x[:,-1]-rest[:,-1], axis=1)
        blend = np.clip(deviation/.12,0,1)[:,None]
        colors = (1-blend)*np.array([.1,.74,.9,1])+blend*np.array([1,.15,.02,1])
        for index, (body, strands) in enumerate(objects):
            body.data.vertices.foreach_set("co", x[:,0].ravel())
            body.data.update()
            if index:
                rgba = np.repeat(colors,nodes*5,axis=0).astype("f")
                strands.data.color_attributes["Tint"].data.foreach_set("color",rgba.ravel())
            strands.data.vertices.foreach_set("co", tubes(x if index else rest).astype("f").ravel())
            strands.data.update()
    return update


def main():
    root = Path(sys.argv[sys.argv.index("--")+1]).resolve()
    shot = json.loads((root/"scene.json").read_text())
    report = json.loads((root/"strands/guides.json").read_text())
    if report["guides"] != shot["objects"][0]["vertices"]:
        raise ValueError("Use one guide per mesh vertex")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    updates = [batch(root, shot, shot["objects"][i], report["nodes"]) for i in (4,13,22)]
    label("NORMAL FOLLOW", -2.1,4.37,.205)
    label("DYNAMIC GUIDES", 2.1,4.37,.205)
    status = label("",0,.37,.145)
    mesh_object("Inner base", [(x,0,z) for x,z in [(-4,.816),(4,.816),(4,.84),(-4,.84)]],[(0,1,2,3)])
    # Header masks the incoming strands above the comparison window.
    header = mesh_object("Header", [(x,-6,z) for x,z in [(-5,4.16),(5,4.16),(5,6),(-5,6)]],[(0,1,2,3)])
    field = header.data.color_attributes.new(name="Tint", type="FLOAT_COLOR", domain="POINT")
    field.data.foreach_set("color",np.tile(np.array([.02,.04,.075,1],"f"),4))

    def animate(scene):
        frame = scene.frame_current+69
        for update in updates:
            update(frame)
        status.body = f"FRAME  {frame:03}       /       TIP OFFSET     CYAN   0      ORANGE   0.12 m+"
    bpy.app.handlers.frame_change_pre.append(animate)
    cam = bpy.data.cameras.new("Front")
    cam.type, cam.ortho_scale = "ORTHO", 8.6
    scene.camera = bpy.data.objects.new("Front",cam)
    scene.collection.objects.link(scene.camera)
    scene.camera.location, scene.camera.rotation_euler = (0,-40,2.45),(pi/2,0,0)
    r = scene.render
    r.engine = "BLENDER_WORKBENCH"
    shade = scene.display.shading
    shade.light, shade.color_type, shade.background_type = "STUDIO","VERTEX","WORLD"
    scene.world = bpy.data.worlds.new("Slate")
    scene.world.color = (.012,.022,.048)
    scene.display.render_aa = "FXAA"
    scene.view_settings.view_transform = "Standard"
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1280,720,100
    r.fps, scene.frame_end = 15,120
    r.image_settings.file_format = "FFMPEG"
    r.ffmpeg.format, r.ffmpeg.codec = "MPEG4","H264"
    r.ffmpeg.constant_rate_factor = "HIGH"
    r.filepath = str(root/"guide_closeup.mp4")
    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
