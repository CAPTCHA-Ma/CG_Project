"""Blender background entry point. Build, verify and light a Z-up OBJ/MDD shot."""

import argparse
import json
from math import cos, pi, sin
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np


def mesh_object(name, points, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def material(name, color, roughness, jelly=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*color, 1)
    bsdf = mat.node_tree.nodes.get("Principled BSDF").inputs
    bsdf["Base Color"].default_value = mat.diffuse_color
    bsdf["Roughness"].default_value = roughness
    if jelly:
        bsdf["IOR"].default_value = 1.43
        bsdf["Coat Weight"].default_value = .32
        bsdf["Coat Roughness"].default_value = .12
        bsdf["Transmission Weight"].default_value = .12
        bsdf["Subsurface Weight"].default_value = .16
        bsdf["Subsurface Scale"].default_value = .12
    return mat


def linear_color(hex_color):
    def convert(n):
        c = n / 255
        return c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4
    return tuple(convert(v) for v in bytes.fromhex(hex_color[1:]))


def silicone(obj, info, base_faces):
    """Bind colour to material coordinates so the gradient follows flexion."""
    rings = 3 * base_faces
    base = len(obj.data.vertices) - 4*rings
    if base != 2 + base_faces//2:
        raise ValueError("Unexpected integrated surface layout")
    color = np.array(linear_color(info["color"]))
    colors = np.empty((len(obj.data.vertices), 4), dtype="f")
    colors[:, 3] = 1
    colors[:base, :3] = color * (.39, .2, .38)
    for i, (brightness, glow) in enumerate(((.60,0), (.93,0), (1.,.025), (1.,.20))):
        colors[base+i*rings:base+(i+1)*rings, :3] = (
            brightness * color * (1-glow) + glow*np.array([1., .66, .47]))
    field = obj.data.color_attributes.new(name="Petal", type="FLOAT_COLOR", domain="POINT")
    field.data.foreach_set("color", colors.ravel())
    mat = bpy.data.materials.get("Satin silicone")
    if mat is None:
        mat = material("Satin silicone", (.88,.035,.18), .34, True)
        tree = mat.node_tree
        bsdf = tree.nodes.get("Principled BSDF")
        bsdf.inputs["Subsurface Scale"].default_value = .038
        bsdf.inputs["Subsurface Weight"].default_value = .23
        bsdf.inputs["Transmission Weight"].default_value = .035
        bsdf.inputs["Coat Weight"].default_value = .20
        bsdf.inputs["Coat Roughness"].default_value = .21
        gradient = tree.nodes.new("ShaderNodeVertexColor")
        gradient.layer_name = "Petal"
        gradient.location = (-530, 320)
        tree.links.new(gradient.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.append(mat)


def read_mesh(root, info):
    # Our writer emits only v and f. Preserve the exact point order and winding.
    points, faces = [], []
    for line in (root / info["mesh"]).read_text(encoding="utf8").splitlines():
        tag, *fields = line.split()
        if tag == "v":
            points.append(tuple(map(float, fields)))
        elif tag == "f":
            faces.append(tuple(int(i) - 1 for i in fields))
    if len(points) != info["vertices"] or len(faces) != info["triangles"]:
        raise ValueError(f"Unexpected topology in {info['mesh']}")
    return points, faces


def cached_sphere(root, info, shot):
    points, faces = read_mesh(root, info)
    path = root / info["cache"]
    n = len(points)
    frames = shot["frames"]
    if (path.stat().st_size != 8 + 4 * frames + 12 * frames * n or
            np.fromfile(path, dtype=">i4", count=2).tolist() != [frames, n]):
        raise ValueError(f"MDD header or length mismatch: {path}")
    times = np.fromfile(path, dtype=">f4", count=frames, offset=8)
    np.testing.assert_allclose(times, np.arange(frames) / shot["fps"], err_msg=str(path))
    samples = np.memmap(path, mode="r", dtype=">f4", offset=8 + 4 * frames,
                        shape=(frames, n, 3))
    np.testing.assert_allclose(samples[0], points, atol=1e-6)
    obj = mesh_object(info["id"], points, faces)
    obj["VBD stiffness"] = info["stiffness"]
    if "regional_material" in shot["config"]:
        for region, (mu, lam) in shot["config"]["regional_material"].items():
            obj[f"VBD {region} mu"] = float(mu)
            obj[f"VBD {region} lambda"] = float(lam)
    if shot["config"].get("tentacles"):
        silicone(obj, info, shot["config"]["sphere_faces"])
    else:
        obj.data.materials.append(material(info["id"], linear_color(info["color"]), .22, True))
    cache = obj.modifiers.new("VBD | Surface motion", "MESH_CACHE")
    cache.cache_format = "MDD"
    cache.filepath = str(path)
    cache.forward_axis, cache.up_axis = "POS_Y", "POS_Z"
    cache.time_mode, cache.play_mode = "FRAME", "SCENE"
    cache.frame_start = 1
    cache.interpolation = "LINEAR"
    return obj, samples


def glass_teapot(root, info, scene):
    pot = mesh_object("Glass teapot", *read_mesh(root, info))
    glass = material("Borosilicate", (.91, .98, 1.), .045)
    inputs = glass.node_tree.nodes.get("Principled BSDF").inputs
    inputs["Transmission Weight"].default_value = 1
    inputs["IOR"].default_value = 1.46
    pot.data.materials.append(glass)
    # Let the studio lights reach the jelly through both sides of the shell.
    pot.visible_shadow = False
    scene.cycles.max_bounces = 16
    scene.cycles.transmission_bounces = 12
    return pot


def integrated_lighting(scene, scale):
    """Narrow edge highlights and soft, tinted shadows through the glass."""
    pot = bpy.data.objects["Glass teapot"]
    pot.visible_shadow = True
    tree = pot.active_material.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = .028
    bsdf.inputs["Base Color"].default_value = (.965, .995, 1., 1.)
    ray = tree.nodes.new("ShaderNodeLightPath")
    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    transparent.inputs[0].default_value = (.84, .91, .94, 1.)
    mix = tree.nodes.new("ShaderNodeMixShader")
    out = tree.nodes.get("Material Output")
    ray.location, transparent.location, mix.location, out.location = (30,640),(30,410),(380,260),(640,260)
    tree.links.new(ray.outputs["Is Shadow Ray"], mix.inputs[0])
    tree.links.new(bsdf.outputs[0], mix.inputs[1])
    tree.links.new(transparent.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    scene.world.color = (.13, .16, .23)
    floor = bpy.data.objects["Infinity sweep"].active_material
    base = floor.node_tree.nodes.get("Principled BSDF").inputs
    base["Base Color"].default_value = (.235,.315,.425,1.)
    base["Roughness"].default_value = .27
    for name, loc, target, size, watts, tint in [
        ("Key | softbox", (-5,-3,7), (0,0,1), (2.2,5), 920,(1.,.90,.82)),
        ("Edge | ribbon", (1,4,6), (0,0,1.3), (6,.65), 1350,(.84,.92,1.)),
        ("Fill | strip", (6,-1,3), (0,0,1.2), (.65,4.5), 390,(.77,.89,1.)),
        ("Sweep | wash", (-1,3,4), (1,7,2), (6,4), 990,(.59,.79,1.)),
        ("Left bounce", (-6.43,-3,3.35), (0,0,1.29), (1.11,4.71), 173,(1.,.86,.83)),
    ]:
        obj = bpy.data.objects.get(name)
        if obj is None:
            obj = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
            bpy.context.collection.objects.link(obj)
            obj.data.specular_factor = 0.
            obj.visible_glossy = False
        obj.data.shape = "RECTANGLE"
        obj.data.size, obj.data.size_y = size[0]*scale, size[1]*scale
        obj.data.energy, obj.data.color = watts*scale**2, tint
        aim(obj, Vector(loc)*scale, Vector(target)*scale)


def teapot_cameras(scene, shot):
    scale = shot["static"][0]["scale"]
    starts = sorted({o["start_frame"] for o in shot["objects"]})
    if len(starts) > 6:
        # Hold the entire stream in frame instead of cutting on every layer.
        camera = bpy.data.cameras.new("Continuous pour")
        camera.lens = 62
        cam = bpy.data.objects.new(camera.name, camera)
        bpy.context.collection.objects.link(cam)
        scene.camera = cam
        height = shot["bounds"][1][2]
        end_height = shot.get("end_height", 0)
        keys = [
            (1, -.12, max(4.35 * scale, 2.35 * height), .48 * height),
            (starts[-1], .08, max(4.35 * scale, 2.35 * height), .48 * height),
            (shot["frames"], .14, max(3.95 * scale, 2.35 * end_height),
             max(.76 * scale, .48 * end_height)),
        ]
        if any("release_lift" in o for o in shot["objects"]):
            # Begin pulling back before later elevated releases enter the frame.
            specs = shot["config"]["spheres"]
            initial = max(s["position"][1] + s["radius"] for s in specs)
            higher = [o["start_frame"] for o, s in zip(shot["objects"], specs)
                      if s["position"][1] + s["radius"] + o.get("release_lift", 0) > initial]
            if higher and min(higher) > starts[1]:
                width = max(4.35 * scale, 2.35 * initial)
                keys[:1] = [(1, -.12, width, .48 * initial),
                            (starts[starts.index(min(higher))-1], -.04, width, .48 * initial)]
        for frame, angle, width, z in keys:
            d = width * camera.lens / camera.sensor_width
            aim(cam, (d*sin(angle), -d*cos(angle), z + .24*d), (0, 0, z))
            cam.keyframe_insert("location", frame=frame)
            cam.keyframe_insert("rotation_euler", frame=frame)
        return
    # Each batch begins with a wide view. Move closer as it clears the rim.
    for index, (start, stop) in enumerate(zip(starts, starts[1:] + [shot["frames"] + 1])):
        name = f"Pour {index+1:02}"
        camera = bpy.data.cameras.new(name)
        camera.lens = 55
        cam = bpy.data.objects.new(name, camera)
        bpy.context.collection.objects.link(cam)
        if not index:
            scene.camera = cam
        scene.timeline_markers.new(name, frame=start).camera = cam
        angle, elevation = [(-.16, .22), (.38, .62), (.12, .12),
                            (-.42, .78), (.29, .28), (-.11, .4)][index % 6]
        height = shot["bounds"][1][2]
        fall = round(1.05 / shot["simulation_dt"] / shot["config"]["steps_per_frame"])
        keys = [(start, angle, max(4.5*scale, 2.25*height), .49*height)]
        if start + fall < stop:
            keys.append((start + fall, angle + .08, 4.55*scale, .79*scale))
        if start + fall < stop - 1:
            keys.append((stop - 1, angle + .23, 4.4*scale, .76*scale))
        for frame, azimuth, width, z in keys:
            distance = width * camera.lens / camera.sensor_width
            aim(cam, (distance*cos(elevation)*sin(azimuth),
                      -distance*cos(elevation)*cos(azimuth), z + distance*sin(elevation)),
                (0, 0, z))
            cam.keyframe_insert("location", frame=frame)
            cam.keyframe_insert("rotation_euler", frame=frame)


def verify(scene, objects):
    # Verify Blender's evaluated coordinates, not just the bytes we wrote.
    for frame in range(1, scene.frame_end + 1):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        for obj, samples in objects:
            actual = np.empty(samples.shape[1:], dtype=np.float32)
            obj.evaluated_get(graph).data.vertices.foreach_get("co", actual.ravel())
            if not np.all(np.abs(actual - samples[frame - 1]) <= 2e-5):
                raise ValueError(f"Cache mismatch on {obj.name} frame {frame}")
        if frame % 100 == 0:
            print(f"Checked {frame}/{scene.frame_end} frames", flush=True)
    print(f"Verified {len(objects)} meshes x {scene.frame_end} frames")
    scene.frame_set(1)


def aim(obj, position, target):
    obj.location = position
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def verify_releases(scene, items, shot):
    starts = [info.get("start_frame", 1) for info in shot["objects"]]
    for frame in sorted(set(starts) | {s - 1 for s in starts if s > 1}):
        scene.frame_set(frame)
        for (obj, _), start in zip(items, starts):
            if obj.hide_render != (frame < start) or obj.hide_viewport != (frame < start):
                raise ValueError(f"Unexpected visibility for {obj.name} at frame {frame}")
    scene.frame_set(1)


def studio(scene, shot):
    scale = shot["static"][0]["scale"] / 3 if shot.get("static") else 1.
    # Continuous curved cyclorama, with a slightly reflective floor.
    profile = [(-25, 0)] + [(4 + 4*sin(i*pi/48), 4 - 4*cos(i*pi/48))
                            for i in range(25)] + [(8, 24)]
    floor = mesh_object("Infinity sweep", [(x, y, z) for y, z in profile for x in (-30, 30)],
                        [(i, i+1, i+3, i+2) for i in range(0, 2*len(profile)-2, 2)])
    floor.scale = (scale,) * 3
    floor.data.materials.append(material("Pearl grey", (.46, .53, .65), .32))
    scene.world = bpy.data.worlds.new("Cool fill")
    scene.world.color = (.22, .26, .34)
    for name, position, target, w, h, watts, tint in [
        ("Key | softbox", (-4, -4, 7), (0, 0, 1), 4, 3, 640, (1, .91, .81)),
        ("Edge | ribbon", (1, 3, 5), (0, 0, 1), 7, 1.1, 820, (.75, .88, 1)),
        ("Fill | strip", (5, -2, 4), (0, 0, 1), 1.3, 4, 300, (.83, .92, 1)),
        ("Sweep | wash", (-3, 2, 4), (1, 7, 2), 5, 3, 420, (.58, .72, 1)),
    ]:
        light = bpy.data.lights.new(name, "AREA")
        light.shape = "RECTANGLE"
        light.size, light.size_y = w * scale, h * scale
        light.energy, light.color = watts * scale**2, tint
        obj = bpy.data.objects.new(name, light)
        bpy.context.collection.objects.link(obj)
        aim(obj, Vector(position) * scale, Vector(target) * scale)

    if shot.get("static"):
        if shot["config"].get("tentacles"):
            integrated_lighting(scene, scale)
        teapot_cameras(scene, shot)
        return
    camera = bpy.data.cameras.new("Drop | 62 mm")
    camera.lens = 62
    cam = bpy.data.objects.new("Material study", camera)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam
    low, high = shot["bounds"]
    width = max(1.21 * (high[0] - low[0]), high[2] * 2.15)
    distance = width * camera.lens / camera.sensor_width
    # Ease down towards the contact patch during the first fall.
    impact = min(shot["frames"], round(0.78 / shot["simulation_dt"] / shot["config"]["steps_per_frame"]) + 1)
    for frame, height, zoom in [(1, .59, 1.03), (impact, .265, .96)]:
        z = high[2] * height
        aim(cam, (0, -distance*zoom, z + 2.7), (0, 0, z))
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_euler", frame=frame)


def enable_gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "HIP", "METAL"):
        try:
            prefs.compute_device_type = backend
        except (TypeError, ValueError):
            continue
        prefs.refresh_devices()
        if any(d.type == backend for d in prefs.devices):
            for device in prefs.devices:
                device.use = device.type == backend
            scene.cycles.device = "GPU"
            if backend == "OPTIX":
                scene.cycles.denoiser = "OPTIX"
            print("Cycles GPU:", backend)
            return
    scene.cycles.device = "CPU"
    print("Cycles CPU")


def render_mp4(scene, target, scale, samples):
    scene.frame_set(scene.frame_start)
    render = scene.render
    render.resolution_percentage = scale
    scene.cycles.samples = samples
    render.use_persistent_data = True
    render.image_settings.file_format = "FFMPEG"
    render.ffmpeg.format, render.ffmpeg.codec = "MPEG4", "H264"
    render.ffmpeg.constant_rate_factor = "HIGH"
    render.filepath = str(target)
    bpy.ops.render.render(animation=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--preview", action="store_true", help="also render a 960x540 MP4")
    parser.add_argument("--still", type=int, help="also render one numbered 1080p PNG")
    parser.add_argument("--replace", action="store_true", help="replace the generated blend")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    root = args.manifest.resolve().parent
    shot = json.loads(args.manifest.read_text(encoding="utf8"))
    if shot["version"] != 1 or shot["axes"] != "Z_UP":
        raise ValueError("Expected version 1 Z-up shot")
    output = root / "scene.blend"
    if output.exists() and not args.replace:
        raise FileExistsError(f"{output} exists. Use --replace only for a generated scene.")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, shot["frames"]
    render = scene.render
    render.fps, render.fps_base = shot["fps"], 1
    render.resolution_x, render.resolution_y, render.resolution_percentage = 1920, 1080, 100
    render.engine = "CYCLES"
    scene.cycles.samples = 96
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    items = [cached_sphere(root, info, shot) for info in shot["objects"]]
    verify(scene, items)
    if shot["config"].get("tentacles"):
        shot["end_height"] = max(float(data[-1,:,2].max()) for _, data in items)
    # Release large MDD mappings before Cycles builds its acceleration structures.
    items = [(obj, None) for obj, _ in items]
    for (obj, _), info in zip(items, shot["objects"]):
        start = info.get("start_frame", 1)
        if start > 1:
            for frame, hidden in [(1, True), (start, False)]:
                obj.hide_render = obj.hide_viewport = hidden
                obj.keyframe_insert("hide_render", frame=frame)
                obj.keyframe_insert("hide_viewport", frame=frame)
        sub = obj.modifiers.new("Surface polish", "SUBSURF")
        if shot["config"].get("tentacles"):
            # Thousands of extraordinary vertices per mesh make OpenSubdiv's
            # limit patches very expensive. Use finite Catmull-Clark steps.
            sub.levels, sub.render_levels = 0, 1
            sub.quality = 1
            sub.use_limit_surface = False
        else:
            sub.levels, sub.render_levels = 1, 2
        inset = shot["config"].get("render_inset", 0)
        if inset > 0:
            # Compensate for penalty contact overlap after smoothing, leaving
            # the simulation mesh and its MDD samples untouched.
            gap = obj.modifiers.new("Glass contact clearance", "DISPLACE")
            gap.direction = "NORMAL"
            gap.mid_level = 0
            gap.strength = -inset
    for info in shot.get("static", []):
        pot = glass_teapot(root, info, scene)
        clearance = shot["config"].get("glass_clearance", 0)
        if clearance > 0:
            for obj, _ in items:
                wrap = obj.modifiers.new("Keep surface outside glass", "SHRINKWRAP")
                wrap.target = pot
                wrap.wrap_method = "NEAREST_SURFACEPOINT"
                wrap.wrap_mode = "OUTSIDE"
                wrap.offset = clearance
    studio(scene, shot)
    verify_releases(scene, items, shot)
    enable_gpu(scene)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.spaces.active.overlay.show_overlays = False
                area.spaces.active.shading.color_type = "MATERIAL"
    render.image_settings.file_format = "PNG"
    render.filepath = "//frames/drop_"
    # Blender needs the .blend location before it can resolve //cache paths.
    bpy.ops.wm.save_as_mainfile(filepath=str(output), relative_remap=False)
    for (obj, _), info in zip(items, shot["objects"]):
        obj.modifiers[0].filepath = "//" + info["cache"]
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_mainfile()
    if args.still:
        scene.frame_set(args.still)
        render.filepath = str(root / f"still_{args.still:04}.png")
        bpy.ops.render.render(write_still=True)
    if args.preview:
        scene.cycles.max_bounces = 12 if shot.get("static") else 4
        render_mp4(scene, root / "preview.mp4", 50, 12)


if __name__ == "__main__":
    main()
