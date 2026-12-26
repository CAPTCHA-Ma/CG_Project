"""Bake a VBD shot to one Z-up OBJ and one MDD per sphere, plus scene.json."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from math import cos, pi, sin
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from src.geometry.io_mesh import save_obj
from src.io.mdd import blender_positions, mdd_writer
from src.viewer.core import SPHERE_LEVELS
from src.viewer.physics import MATERIALS, VBDSimulation, sphere_mesh
from src.geometry.tentacle_ball import tentacle_ball


def vector(value):
    data = np.asarray(value, dtype=float)
    if data.shape != (3,) or not np.isfinite(data).all():
        raise ValueError(f"Expected a finite 3D vector: {value}")
    return data


def expand_pour(config):
    """Rotate nine-ball layers, optionally alternating grids with two rings."""
    if "pour" not in config:
        return config
    p = config["pour"]
    if ("spheres" in config or not p["palette"] or p["spacing"] < 2 * p["radius"]
            or any(type(p[k]) is not int or p[k] < 1 for k in ("interval", "layers"))):
        raise ValueError("Invalid pour dimensions, palette or conflicting spheres")
    spheres = []
    ring = p.get("ring_radius")
    if ring is not None and (not np.isfinite(ring) or ring * sin(pi / 9) < p["radius"]):
        raise ValueError("Overlapping ring")
    if "spread" in p and p["spread"]["seconds"] <= 0:
        raise ValueError("Spread time must be positive")
    for layer in range(p["layers"]):
        angle = layer * pi / (9 if ring is not None else 3)
        height = p.get("first_height", p["height"]) if layer == 0 else p["height"]
        for i in range(9):
            x, z = (i % 3 - 1) * p["spacing"], (i // 3 - 1) * p["spacing"]
            if ring is not None and layer % 3:
                x, z = ring*cos(i*2*pi/9), ring*sin(i*2*pi/9)
            px, pz = x*cos(angle) - z*sin(angle), x*sin(angle) + z*cos(angle)
            velocity = p["velocity"]
            distance = np.hypot(px, pz)
            if "spread" in p and distance:
                # Aim off-axis bodies at a shared radius near the mouth.
                # The trajectory after release is entirely unconstrained.
                target = p["spread"]
                speed = (target["radius"] - distance) / target["seconds"]
                velocity = (vector(velocity) + speed * np.array([px, 0., pz])/distance).tolist()
            n = len(spheres)
            spheres.append(dict(id=f"jelly_{n+1:03}", start_frame=1 + layer * p["interval"],
                                position=[px, height, pz],
                                radius=p["radius"], stiffness=p["stiffness"],
                                velocity=velocity, color=p["palette"][n % len(p["palette"])]))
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
    factory = tentacle_ball if config.get("tentacles") else sphere_mesh
    if "regional_material" in config:
        if not config.get("tentacles") or any(spec[3] != "standard" for spec in specs):
            raise ValueError("regional_material requires integrated balls with standard base material")
        base = MATERIALS["standard"]
        regions = config["regional_material"]
        params = np.asarray([regions["core"], regions["tentacles"]], dtype=float)
        if params.shape != (2, 2) or not np.isfinite(params).all() or np.any(params <= 0):
            raise ValueError("Each region requires positive finite [mu, lambda]")
        factory = partial(tentacle_ball, material_scale=params / [base.mu, base.lambda_])
    sim = VBDSimulation(backend=backend, batch_mode="fused" if backend == "cuda" else "reference",
                        sphere_factory=factory,
                        obstacle_eps=.15 if config.get("tentacles") else 1e-8,
                        obstacle_k=350. if config.get("tentacles") else 2000.,
                        lagged_friction=bool(config.get("tentacles")),
                        subdivisions=SPHERE_LEVELS[config["sphere_faces"]], sphere_specs=specs,
                        iterations=config["iterations"], substeps=config["substeps"],
                        obstacle=obstacle, sphere_friction=config.get("sphere_friction", 0.),
                        sync_display=False)
    for solid, item in zip(sim.solids, config["spheres"]):
        solid.v[:] = solid.xp.asarray(vector(item.get("velocity", [0, 0, 0])))
    return sim


def tet_stats(solids):
    """Check actual solved positions including internal vertices at cache time."""
    xp = solids[0].xp
    mesh = solids[0].solver
    tets = xp.asarray(mesh._tets)
    volumes = xp.asarray(mesh._volumes)
    # All bodies in this pour share connectivity and dimensions.
    points = xp.stack([body.x for body in solids])
    edges = points[:, tets[:, 1:]] - points[:, tets[:, :1]]
    det = xp.sum(xp.cross(edges[:, :, 0], edges[:, :, 1])*edges[:, :, 2], axis=2)
    j = det/(6*volumes)
    span = (points.max(axis=1)-points.min(axis=1)).max()
    return float(j.min()), float(j.max()), float(det.sum()/(len(solids)*6*volumes.sum())), float(span)


def bake(config, folder, backend="cuda"):
    started = perf_counter()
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
        monitor = None
        if config.get("tentacles"):
            if len({s["radius"] for s in config["spheres"]}) != 1:
                raise ValueError("Integrated benchmark requires a uniform radius")
            monitor = stack.enter_context((folder/"quality.csv").open("w", encoding="utf8"))
            monitor.write("frame,active,min_J,max_J,volume_ratio,elapsed_s,pool_MiB,max_span\n")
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
            if i and monitor and sim.solids and any(o["start_frame"] == i+1 for o in objects):
                # Keep new material clear of the pile even if it jams at the rim.
                top = max(float(s.x[:, 1].max()) for s in sim.solids)
                for s, info in zip(solids, objects):
                    if info["start_frame"] == i+1:
                        lift = max(0., top + .05 - float(s.x[:, 1].min()))
                        if lift:
                            s.x[:, 1] += lift
                            info["release_lift"] = lift
            sim.solids = [s for s, info in zip(solids, objects) if info["start_frame"] <= i + 1]
            if monitor and sim.solids:
                low, high, ratio, span = tet_stats(sim.solids)
                pool = solids[0].xp.get_default_memory_pool().total_bytes()/2**20 if sim.device_spheres else 0
                monitor.write(f"{i+1},{len(sim.solids)},{low},{high},{ratio},{perf_counter()-started:.3f},{pool:.1f},{span}\n")
                monitor.flush()
                if not np.isfinite([low, high, ratio]).all() or low <= 0:
                    raise FloatingPointError(f"Invalid tetrahedron at frame {i+1}: J={low}")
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
