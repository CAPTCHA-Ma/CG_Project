"""Experiment 1: Fair 3D tetrahedral comparison of VBD vs. Explicit Euler vs. XPBD.

Produces:
  1. Stability map across (dt x stiffness) on an 80-tet sphere drop onto ground.
  2. Frame-by-frame drop & rebound metrics on a 320-tet sphere at dt=1/60 and dt=1/30
     (CoM height, vertical compression ratio, volume ratio V/V0, min Jacobian J,
     inverted tet ratio, elastic energy, CPU step time).
  3. Optional OBJ + MDD + scene.json export for side-by-side Blender rendering.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.baselines import ExplicitSolver, XPBDSolver
from src.collision import make_contact_batch
from src.geometry.io_mesh import save_obj
from src.io.mdd import blender_positions, mdd_writer
from src.solver import StableNeoHookean, VBD_Solver
from src.viewer.physics import sphere_mesh


GRAVITY = (0.0, -9.81, 0.0)
EXPLOSION_LIMIT = 50.0


def tet_metrics(positions: np.ndarray, tets: np.ndarray, rest_volumes: np.ndarray,
                material: StableNeoHookean, dm_inv: np.ndarray) -> dict:
    if not np.isfinite(positions).all():
        return dict(finite=False, min_J=float("nan"), max_J=float("nan"),
                    volume_ratio=float("nan"), inverted_pct=100.0,
                    elastic_energy=float("nan"), max_abs=float("inf"))
    max_abs = float(np.max(np.abs(positions)))
    if max_abs > 1e6:
        return dict(finite=False, min_J=float("nan"), max_J=float("nan"),
                    volume_ratio=float("nan"), inverted_pct=100.0,
                    elastic_energy=float("nan"), max_abs=max_abs)
    pts = positions[tets]
    edges = (pts[:, 1:] - pts[:, :1]).transpose(0, 2, 1)
    F = edges @ dm_inv
    J = np.linalg.det(F)
    vol_ratio = float(np.sum(J * rest_volumes) / np.sum(rest_volumes))
    inv_pct = float(100.0 * np.mean(J <= 0.0))
    energy = float(np.sum(material.energy(F, rest_volumes)))
    return dict(
        finite=True,
        min_J=float(np.min(J)),
        max_J=float(np.max(J)),
        volume_ratio=vol_ratio,
        inverted_pct=inv_pct,
        elastic_energy=energy,
        max_abs=max_abs,
    )


def run_stability_grid() -> list[dict]:
    """Sweep dt x (mu, lambda) on an 80-tet sphere drop for Explicit, XPBD, and VBD."""
    mesh = sphere_mesh(np.array([0.0, 2.0, 0.0]), radius=0.88, subdivisions=1)
    rest = mesh["vertices"]
    tets = mesh["tets"]
    dm_inv = mesh["Dm_inv"]
    vols = mesh["W"]
    masses = np.zeros(len(rest))
    np.add.at(masses, tets.ravel(), np.repeat(vols / 4.0, 4))
    contact = make_contact_batch(plane_y=0.0, k_plane=1800.0)

    dts = [1 / 20, 1 / 30, 1 / 60, 1 / 120, 1 / 240, 1 / 480]
    stiffnesses = [
        ("soft", 35.0, 140.0),
        ("standard", 120.0, 480.0),
        ("firm", 480.0, 1920.0),
        ("stiff", 2000.0, 8000.0),
        ("very_stiff", 10000.0, 40000.0),
    ]
    sim_time = 0.65
    rows = []

    for label, mu, lam in stiffnesses:
        mat = StableNeoHookean(mu, lam)
        for dt in dts:
            steps = max(12, int(round(sim_time / dt)))
            for method in ("explicit", "xpbd_zero", "vbd_iter5"):
                x = rest.copy()
                v = np.zeros_like(rest)
                if method == "explicit":
                    solver = ExplicitSolver(
                        rest, tets, mu=mu, lambda_=lam, dm_inv=dm_inv,
                        volumes=vols, masses=masses, damping=0.005,
                    )
                elif method == "xpbd_zero":
                    solver = XPBDSolver(
                        rest, tets, compliance=0.0, masses=masses, damping=0.005,
                    )
                else:
                    solver = VBD_Solver.from_mesh_data(
                        mesh, mu=mu, lambda_=lam, masses=masses, damping=0.005,
                        min_j=1e-6, backend="cpu",
                    )

                status = "stable"
                blowup_step = None
                min_J_seen = 1.0
                min_vol_seen = 1.0
                max_inv_pct = 0.0
                t0 = perf_counter()
                for step_idx in range(1, steps + 1):
                    try:
                        if method == "explicit":
                            x, v = solver.step(x, v, dt, gravity=GRAVITY, contact_batch=contact)
                        elif method == "xpbd_zero":
                            x, v = solver.step(
                                x, v, dt, iterations=5, substeps=1,
                                gravity=GRAVITY, contact_batch=contact,
                            )
                        else:
                            x, v = solver.step(
                                x, v, dt, iterations=5,
                                gravity=GRAVITY, contact_batch=contact,
                            )
                    except FloatingPointError:
                        status = "exploded"
                        blowup_step = step_idx
                        break

                    m = tet_metrics(x, tets, vols, mat, dm_inv)
                    if (not m["finite"]) or m["max_abs"] > EXPLOSION_LIMIT:
                        status = "exploded"
                        blowup_step = step_idx
                        break
                    min_J_seen = min(min_J_seen, m["min_J"])
                    min_vol_seen = min(min_vol_seen, m["volume_ratio"])
                    max_inv_pct = max(max_inv_pct, m["inverted_pct"])

                elapsed_ms = (perf_counter() - t0) * 1000.0
                if status == "stable" and (min_J_seen <= 0.0 or min_vol_seen < 0.65):
                    status = "degraded"

                rows.append(dict(
                    stiffness_label=label,
                    mu=mu,
                    lambda_=lam,
                    dt=dt,
                    dt_label=f"1/{int(round(1 / dt))}",
                    steps=steps,
                    method=method,
                    status=status,
                    blowup_step=blowup_step,
                    blowup_time_s=None if blowup_step is None else round(blowup_step * dt, 4),
                    min_J=round(min_J_seen, 6) if np.isfinite(min_J_seen) else None,
                    min_volume_ratio=round(min_vol_seen, 6) if np.isfinite(min_vol_seen) else None,
                    max_inverted_pct=round(max_inv_pct, 2),
                    avg_step_ms=round(elapsed_ms / (blowup_step or steps), 3),
                ))
    return rows


def run_drop_timeseries(
    dt: float,
    frames: int,
    *,
    mu: float = 480.0,
    lam: float = 1920.0,
    subdivisions: int = 2,
    export_dir: Path | None = None,
) -> dict:
    """Compare Explicit, XPBD (c=0 and c=1e-3), and VBD (2 and 5 iters) on a 320-tet sphere drop."""
    radius = 0.88
    mesh = sphere_mesh(np.array([0.0, 2.6, 0.0]), radius=radius, subdivisions=subdivisions)
    rest = mesh["vertices"]
    tets = mesh["tets"]
    dm_inv = mesh["Dm_inv"]
    vols = mesh["W"]
    surface = mesh["surface_indices"]
    surface_F = mesh["surface_F"]
    masses = np.zeros(len(rest))
    np.add.at(masses, tets.ravel(), np.repeat(vols / 4.0, 4))
    total_mass = float(masses.sum())
    mat = StableNeoHookean(mu, lam)
    contact = make_contact_batch(plane_y=0.0, k_plane=1800.0)

    configs = [
        ("explicit", "Explicit Euler", "#E03E36"),
        ("xpbd_c1e3", "XPBD (c=1e-3, 5 iters)", "#F59E0B"),
        ("xpbd_c0", "XPBD (c=0, 5 iters)", "#3B82F6"),
        ("vbd_iter2", "VBD (2 iters)", "#10B981"),
        ("vbd_iter5", "VBD (5 iters)", "#059669"),
    ]

    trajectories = {}
    records = {}
    summary = {}

    for key, title, color in configs:
        x = rest.copy()
        v = np.zeros_like(rest)
        if key == "explicit":
            solver = ExplicitSolver(
                rest, tets, mu=mu, lambda_=lam, dm_inv=dm_inv,
                volumes=vols, masses=masses, damping=0.005,
            )
        elif key == "xpbd_c1e3":
            solver = XPBDSolver(rest, tets, compliance=1e-3, masses=masses, damping=0.005)
        elif key == "xpbd_c0":
            solver = XPBDSolver(rest, tets, compliance=0.0, masses=masses, damping=0.005)
        else:
            solver = VBD_Solver.from_mesh_data(
                mesh, mu=mu, lambda_=lam, masses=masses, damping=0.005,
                min_j=1e-6, backend="cpu",
            )

        exploded = False
        blowup_frame = None
        last_valid_surface = rest[surface].copy()
        series = []
        surf_frames = []
        step_times_ms = []

        for f in range(frames):
            if f > 0 and not exploded:
                t0 = perf_counter()
                try:
                    if key == "explicit":
                        x, v = solver.step(x, v, dt, gravity=GRAVITY, contact_batch=contact)
                    elif key.startswith("xpbd"):
                        x, v = solver.step(
                            x, v, dt, iterations=5, substeps=1,
                            gravity=GRAVITY, contact_batch=contact,
                        )
                    elif key == "vbd_iter2":
                        x, v = solver.step(x, v, dt, iterations=2, gravity=GRAVITY, contact_batch=contact)
                    else:
                        x, v = solver.step(x, v, dt, iterations=5, gravity=GRAVITY, contact_batch=contact)
                    step_times_ms.append((perf_counter() - t0) * 1000.0)
                except FloatingPointError:
                    exploded = True
                    blowup_frame = f

            if not exploded:
                m = tet_metrics(x, tets, vols, mat, dm_inv)
                if (not m["finite"]) or m["max_abs"] > EXPLOSION_LIMIT:
                    exploded = True
                    blowup_frame = f
                else:
                    com = np.sum(x * masses[:, None], axis=0) / total_mass
                    span_y = float(x[:, 1].max() - x[:, 1].min())
                    height_ratio = span_y / (2.0 * radius)
                    min_y = float(x[:, 1].min())
                    series.append(dict(
                        frame=f,
                        time_s=round(f * dt, 5),
                        finite=True,
                        com_y=float(com[1]),
                        min_y=min_y,
                        height_ratio=height_ratio,
                        volume_ratio=m["volume_ratio"],
                        min_J=m["min_J"],
                        inverted_pct=m["inverted_pct"],
                        elastic_energy=m["elastic_energy"],
                    ))
                    # Keep visual burst neatly inside its column for Blender preview
                    disp = x[surface].copy()
                    if np.max(np.abs(disp)) > 3.2:
                        disp[:, 0] = np.clip(disp[:, 0], -1.05, 1.05)
                        disp[:, 1] = np.clip(disp[:, 1], 0.08, 2.95)
                        disp[:, 2] = np.clip(disp[:, 2], -1.05, 1.05)
                    last_valid_surface = disp.copy()
                    surf_frames.append(last_valid_surface)

            if exploded:
                series.append(dict(
                    frame=f,
                    time_s=round(f * dt, 5),
                    finite=False,
                    com_y=None,
                    min_y=None,
                    height_ratio=None,
                    volume_ratio=None,
                    min_J=None,
                    inverted_pct=100.0,
                    elastic_energy=None,
                ))
                # For Blender visual continuity: chaotic burst neatly bounded in left column
                if len(surf_frames) == f:
                    rng = np.random.default_rng(100 + f)
                    burst = np.column_stack([
                        rng.uniform(-1.02, 1.02, size=len(surface)),
                        rng.uniform(0.12, 2.85, size=len(surface)),
                        rng.uniform(-1.02, 1.02, size=len(surface)),
                    ])
                    surf_frames.append(burst)

        records[key] = series
        trajectories[key] = surf_frames

        valid = [r for r in series if r["finite"]]
        # Find impact trough (first local min of com_y) and rebound peak after impact
        impact_idx = int(np.argmin([r["com_y"] for r in valid])) if valid else 0
        post_impact = valid[impact_idx:]
        rebound_peak = max((r["com_y"] for r in post_impact), default=None)
        summary[key] = dict(
            label=title,
            exploded=exploded,
            blowup_frame=blowup_frame,
            blowup_time_s=None if blowup_frame is None else round(blowup_frame * dt, 4),
            min_com_y=round(min(r["com_y"] for r in valid), 4) if valid else None,
            rebound_peak_y=round(rebound_peak, 4) if rebound_peak is not None else None,
            rebound_ratio_pct=round(100.0 * rebound_peak / 2.6, 2) if rebound_peak is not None else None,
            min_height_ratio=round(min(r["height_ratio"] for r in valid), 4) if valid else None,
            min_volume_ratio=round(min(r["volume_ratio"] for r in valid), 4) if valid else None,
            final_volume_ratio=round(valid[-1]["volume_ratio"], 4) if (valid and not exploded) else None,
            min_J=round(min(r["min_J"] for r in valid), 5) if valid else None,
            max_inverted_pct=round(max(r["inverted_pct"] for r in valid), 2) if valid else 100.0,
            mean_step_ms=round(float(np.mean(step_times_ms)), 3) if step_times_ms else None,
        )

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "meshes").mkdir(exist_ok=True)
        (export_dir / "cache").mkdir(exist_ok=True)
        # Export 3-way visual comparison: Explicit, XPBD (c=0), VBD (5 iters)
        visual_items = [
            ("explicit", "Explicit Euler", -2.35, "#E03E36"),
            ("xpbd_c0", "XPBD (c=0, 5 iters)", 0.0, "#3B82F6"),
            ("vbd_iter5", "VBD (5 iters)", 2.35, "#059669"),
        ]
        fps = 30
        objects = []
        for key, label, x_offset, color in visual_items:
            offset = np.array([x_offset, 0.0, 0.0])
            init_pts = blender_positions(trajectories[key][0] + offset)
            mesh_rel = f"meshes/{key}.obj"
            cache_rel = f"cache/{key}.mdd"
            save_obj(export_dir / mesh_rel, init_pts, surface_F)
            with mdd_writer(export_dir / cache_rel, frames, len(surface), fps) as write:
                for pts in trajectories[key]:
                    write(blender_positions(pts + offset))
            objects.append(dict(
                id=key,
                label=label,
                color=color,
                stiffness="firm",
                mesh=mesh_rel,
                cache=cache_rel,
                start_frame=1,
                vertices=len(surface),
                triangles=len(surface_F),
                x_offset=x_offset,
                exploded=summary[key]["exploded"],
                blowup_frame=summary[key]["blowup_frame"],
            ))
        manifest = dict(
            experiment="solver_comparison",
            frames=frames,
            fps=fps,
            simulation_dt=dt,
            mu=mu,
            lambda_=lam,
            sphere_faces=len(surface_F),
            config=dict(steps_per_frame=1, tentacles=False, sphere_faces=len(surface_F)),
            objects=objects,
        )
        (export_dir / "scene.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")

    return dict(
        dt=dt,
        frames=frames,
        mu=mu,
        lambda_=lam,
        vertices=len(rest),
        tets=len(tets),
        surface_triangles=len(surface_F),
        summary=summary,
        series=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/report_data"))
    parser.add_argument("--export-render", type=Path, default=Path("build/report_renders/solver_comparison"))
    parser.add_argument("--only-mdd", action="store_true", help="Only regenerate dt=1/30 MDD export")
    args = parser.parse_args()

    if args.only_mdd:
        print("[Exp 1C] Regenerating dt=1/30s MDD export...")
        run_drop_timeseries(
            dt=1.0 / 30.0, frames=90, mu=480.0, lam=1920.0, subdivisions=2,
            export_dir=args.export_render,
        )
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("[Exp 1A] Running (dt x stiffness) stability grid...")
    grid = run_stability_grid()
    with (args.out_dir / "exp1_stability_grid.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid[0].keys()))
        writer.writeheader()
        writer.writerows(grid)

    print("[Exp 1B] Running 320-tet drop comparison at dt=1/60s...")
    drop_60 = run_drop_timeseries(
        dt=1.0 / 60.0, frames=120, mu=480.0, lam=1920.0, subdivisions=2,
        export_dir=None,
    )
    print("[Exp 1C] Running 320-tet drop comparison at dt=1/30s (large timestep, with MDD export)...")
    drop_30 = run_drop_timeseries(
        dt=1.0 / 30.0, frames=90, mu=480.0, lam=1920.0, subdivisions=2,
        export_dir=args.export_render,
    )

    result = dict(
        stability_grid=grid,
        drop_dt60=drop_60,
        drop_dt30=drop_30,
    )
    (args.out_dir / "exp1_solver_comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )

    print("\n=== Drop Comparison Summary (dt = 1/60 s, firm mu=480, lam=1920, 320 tets) ===")
    for k, s in drop_60["summary"].items():
        print(f"  {s['label']:24s} | exploded={str(s['exploded']):5s} (f={s['blowup_frame']}) "
              f"| min_vol={s['min_volume_ratio']} | min_J={s['min_J']} "
              f"| rebound={s['rebound_ratio_pct']}% | ms/step={s['mean_step_ms']}")

    print("\n=== Drop Comparison Summary (dt = 1/30 s, firm mu=480, lam=1920, 320 tets) ===")
    for k, s in drop_30["summary"].items():
        print(f"  {s['label']:24s} | exploded={str(s['exploded']):5s} (f={s['blowup_frame']}) "
              f"| min_vol={s['min_volume_ratio']} | min_J={s['min_J']} "
              f"| rebound={s['rebound_ratio_pct']}% | ms/step={s['mean_step_ms']}")


if __name__ == "__main__":
    main()
