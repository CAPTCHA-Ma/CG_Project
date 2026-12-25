"""Bake a VBD shot to one Z-up OBJ and one MDD per sphere, plus scene.json."""

import argparse
from contextlib import ExitStack
import json
from math import cos, pi, sin
from pathlib import Path
import re

import numpy as np

from src.geometry.io_mesh import save_obj
from src.io.mdd import blender_positions, mdd_writer
from src.viewer.core import SPHERE_LEVELS
from src.viewer.physics import MATERIALS, VBDSimulation


def vector(value):
    data = np.asarray(value, dtype=float)
    if data.shape != (3,) or not np.isfinite(data).all():
        raise ValueError(f"Expected a finite 3D vector: {value}")
    return data


def expand_pour(config):
    """Release a rotated 3 by 3 layer at each interval (VBD Fig. 11)."""
    if "pour" not in config:
        return config
    p = config["pour"]
    if ("spheres" in config or not p["palette"] or p["spacing"] < 2 * p["radius"]
            or any(type(p[k]) is not int or p[k] < 1 for k in ("interval", "layers"))):
        raise ValueError("Invalid pour dimensions, palette or conflicting spheres")
    spheres = []
    for layer in range(p["layers"]):
        angle = layer * pi / 3
        for i in range(9):
            x, z = (i % 3 - 1) * p["spacing"], (i // 3 - 1) * p["spacing"]
            n = len(spheres)
            spheres.append(dict(id=f"jelly_{n+1:03}", start_frame=1 + layer * p["interval"],
                                position=[x*cos(angle) - z*sin(angle), p["height"],
                                          x*sin(angle) + z*cos(angle)],
                                radius=p["radius"], stiffness=p["stiffness"],
                                velocity=p["velocity"], color=p["palette"][n % len(p["palette"])]))
    return {**{k: v for k, v in config.items() if k != "pour"}, "spheres": spheres}


def make_scene(config, backend):
    for key in ("frames", "fps", "steps_per_frame", "iterations", "substeps"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    obstacle = config.get("teapot")
    specs, names = [], {"teapot"} if obstacle else set()
    for item in config["spheres"]:
        start = item.get("start_frame", 1)
        if type(start) is not int or not 1 <= start <= config["frames"]:
            raise ValueError("start_frame must be within the shot")
        name, color = item["id"], item["color"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name) or name.lower() in names:
            raise ValueError(f"Invalid or duplicate sphere id: {name}")
        names.add(name.lower())
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", color) or item["stiffness"] not in MATERIALS:
            raise ValueError(f"Invalid color or stiffness for {name}")
        center, radius = vector(item["position"]), float(item["radius"])
        if not np.isfinite(radius) or radius <= 0 or center[1] < radius:
            raise ValueError(f"Invalid radius or sphere intersects floor: {name}")
        rgb = tuple(v / 255 for v in bytes.fromhex(color[1:]))
        specs.append((center, radius, rgb, item["stiffness"]))
    sim = VBDSimulation(backend=backend, batch_mode="fused" if backend == "cuda" else "reference",
                        subdivisions=SPHERE_LEVELS[config["sphere_faces"]], sphere_specs=specs,
                        iterations=config["iterations"], substeps=config["substeps"],
                        obstacle=obstacle, sphere_friction=config.get("sphere_friction", 0.),
                        sync_display=False)
    for solid, item in zip(sim.solids, config["spheres"]):
        solid.v[:] = solid.xp.asarray(vector(item.get("velocity", [0, 0, 0])))
    return sim


def bake(config, folder, backend="cuda"):
    config = expand_pour(config)
    gravity = vector(config["gravity"])
    frames, fps, stride = config["frames"], config["fps"], config["steps_per_frame"]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {folder}")
    sim = make_scene(config, backend)
    solids = tuple(sim.solids)
    (folder / "meshes").mkdir()
    (folder / "cache").mkdir()
    objects = []
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    static = []
    if config.get("teapot"):
        pot = next(body for body in sim.bodies if not body.dynamic)
        points = blender_positions(pot.positions)
        save_obj(folder / "meshes/teapot.obj", points, pot.faces)
        lo, hi = points.min(axis=0), points.max(axis=0)
        with np.load(config["teapot"], allow_pickle=False) as archive:
            static.append(dict(id="teapot", mesh="meshes/teapot.obj", vertices=len(points),
                               triangles=len(pot.faces), source_sha256=str(archive["source_sha256"]),
                               cell=float(archive["sdf_cell"]), scale=float(archive["scale"])))
    with ExitStack() as stack:
        writers = []
        for body, item in zip(sim.solids, config["spheres"]):
            name = item["id"]
            mesh, cache = f"meshes/{name}.obj", f"cache/{name}.mdd"
            save_obj(folder / mesh, blender_positions(body.positions), body.faces)
            writers.append(stack.enter_context(mdd_writer(folder / cache, frames,
                                                           len(body.positions), fps)))
            objects.append(dict(id=name, color=item["color"], stiffness=body.stiffness,
                                mesh=mesh, cache=cache, start_frame=item.get("start_frame", 1),
                                vertices=len(body.positions),
                                triangles=len(body.faces)))
        for i in range(frames):
            # Sample zero is the initial pose. Substeps must not change shot timing.
            # Integrate only bodies released at the previous sample. A newly
            # released sphere first appears at its exact configured pose.
            if i and sim.solids:
                for _ in range(stride):
                    sim.step(gravity, None)
            sim.solids = [s for s, info in zip(solids, objects) if info["start_frame"] <= i + 1]
            for body, write in zip(solids, writers):
                surface = body.x[body.surface]
                points = blender_positions(surface.get() if sim.device_spheres else surface)
                write(points)
                lo = np.minimum(lo, points.min(axis=0))
                hi = np.maximum(hi, points.max(axis=0))
            if (i + 1) % 30 == 0:
                print(f"Baked {i+1}/{frames}", flush=True)
    scene = dict(version=1, axes="Z_UP", fps=fps, frames=frames, backend=backend,
                 simulation_dt=sim.dt, playback_speed=sim.dt * stride * fps,
                 bounds=[lo.tolist(), hi.tolist()], objects=objects, static=static, config=config)
    manifest = folder / "scene.json"
    manifest.write_text(json.dumps(scene, indent=2, allow_nan=False), encoding="utf8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/material_drop.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/material_drop"))
    parser.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    print(bake(json.loads(args.config.read_text(encoding="utf8")), args.output, args.backend))
