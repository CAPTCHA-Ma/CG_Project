"""Experiment 2: Iconic VBD scrambled/collapsed mesh self-recovery benchmark.

Reproduces the signature SIGGRAPH 2024 VBD stability showcase:
  - Case A (random_noise): all vertices initialized uniformly at random inside a cube.
  - Case B (collapsed_plane): all vertices squashed onto a flat 2D plane (100% J ~ 0).
  - Case C (tentacle_noise): an 80-base-face integrated tentacle ball (1,045 verts, 1,280 tets)
    scrambled into random noise and recovered by VBD.

Compares VBD (min_j=None) vs. XPBD (distance constraints) vs. Explicit Euler on Case A & B,
measuring proper-rotation Procrustes RMSE (det R = +1), inverted tetrahedra %, volume ratio,
min Jacobian J, and elastic energy. Exports OBJ + MDD caches for Blender side-by-side video.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.baselines import ExplicitSolver, XPBDSolver
from src.geometry.io_mesh import save_obj
from src.geometry.tentacle_ball import tentacle_ball
from src.io.mdd import blender_positions, mdd_writer
from src.solver import StableNeoHookean, VBD_Solver
from src.viewer.physics import sphere_mesh


NO_GRAVITY = (0.0, 0.0, 0.0)


def procrustes_rmse(current: np.ndarray, rest: np.ndarray) -> float:
    """Proper rigid alignment (SO(3), det(R)=+1) RMSE so reflections are NOT zero error."""
    c_cur = current.mean(axis=0)
    c_ref = rest.mean(axis=0)
    P = current - c_cur
    Q = rest - c_ref
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    R = Vt.T @ S @ U.T
    aligned = P @ R.T
    return float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1))))


def mesh_state_metrics(x: np.ndarray, rest: np.ndarray, tets: np.ndarray,
                       dm_inv: np.ndarray, vols: np.ndarray,
                       mat: StableNeoHookean, radius: float) -> dict:
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1e5:
        return dict(finite=False, rmse=None, rmse_pct_radius=None,
                    inverted_pct=100.0, min_J=None, volume_ratio=None,
                    elastic_energy=None)
    pts = x[tets]
    F = (pts[:, 1:] - pts[:, :1]).transpose(0, 2, 1) @ dm_inv
    J = np.linalg.det(F)
    vol_ratio = float(np.sum(J * vols) / np.sum(vols))
    inv_pct = float(100.0 * np.mean(J <= 0.0))
    energy = float(np.sum(mat.energy(F, vols)))
    rmse = procrustes_rmse(x, rest)
    return dict(
        finite=True,
        rmse=round(rmse, 6),
        rmse_pct_radius=round(100.0 * rmse / radius, 3),
        inverted_pct=round(inv_pct, 2),
        min_J=round(float(np.min(J)), 5),
        volume_ratio=round(vol_ratio, 5),
        elastic_energy=round(energy, 4),
    )


def run_recovery_case(
    name: str,
    mesh: dict,
    x_init: np.ndarray,
    *,
    radius: float,
    mu: float = 480.0,
    lam: float = 1920.0,
    damping: float = 0.0,
    vel_damping: float = 0.92,
    dt: float = 1.0 / 60.0,
    frames: int = 120,
    iterations: int = 12,
    methods: tuple[str, ...] = ("explicit", "xpbd", "vbd"),
    export_dir: Path | None = None,
) -> dict:
    rest = np.asarray(mesh["vertices"], dtype=float)
    tets = np.asarray(mesh["tets"], dtype=np.int64)
    dm_inv = np.asarray(mesh["Dm_inv"], dtype=float)
    vols = np.asarray(mesh["W"], dtype=float)
    surface = np.asarray(mesh["surface_indices"], dtype=np.int64)
    surface_F = np.asarray(mesh["surface_F"], dtype=np.int64)
    masses = np.zeros(len(rest))
    np.add.at(masses, tets.ravel(), np.repeat(vols / 4.0, 4))
    mat = StableNeoHookean(mu, lam)

    results = {}
    trajectories = {}

    for method in methods:
        x = x_init.copy()
        v = np.zeros_like(rest)
        if method == "explicit":
            solver = ExplicitSolver(
                rest, tets, mu=mu, lambda_=lam, dm_inv=dm_inv,
                volumes=vols, masses=masses, damping=damping,
            )
        elif method == "xpbd":
            solver = XPBDSolver(
                rest, tets, compliance=0.0, masses=masses, damping=0.0,
            )
        elif method == "vbd":
            solver = VBD_Solver.from_mesh_data(
                mesh, mu=mu, lambda_=lam, masses=masses, damping=damping,
                min_j=None, backend="cpu",
            )
        else:
            raise ValueError(method)

        series = []
        surf_frames = []
        exploded = False
        blowup_frame = None
        last_valid = x[surface].copy()

        for f in range(frames):
            if f > 0 and not exploded:
                try:
                    if method == "explicit":
                        x, v = solver.step(x, v, dt, gravity=NO_GRAVITY)
                    elif method == "xpbd":
                        x, v = solver.step(x, v, dt, iterations=iterations, substeps=1, gravity=NO_GRAVITY)
                        v *= vel_damping
                    else:
                        x, v = solver.step(x, v, dt, iterations=iterations, gravity=NO_GRAVITY)
                        v *= vel_damping
                except FloatingPointError:
                    exploded = True
                    blowup_frame = f

            if not exploded:
                m = mesh_state_metrics(x, rest, tets, dm_inv, vols, mat, radius)
                if not m["finite"]:
                    exploded = True
                    blowup_frame = f
                else:
                    series.append(dict(frame=f, time_s=round(f * dt, 4), **m))
                    last_valid = np.clip(x[surface], -8.0, 8.0)
                    surf_frames.append(last_valid.copy())

            if exploded:
                series.append(dict(
                    frame=f, time_s=round(f * dt, 4), finite=False,
                    rmse=None, rmse_pct_radius=None, inverted_pct=100.0,
                    min_J=None, volume_ratio=None, elastic_energy=None,
                ))
                surf_frames.append(last_valid.copy())

        trajectories[method] = surf_frames
        valid = [r for r in series if r["finite"]]
        final = series[-1]
        # First frame where inverted_pct == 0 and rmse_pct_radius < 5%
        zero_inv_frame = next((r["frame"] for r in valid if r["inverted_pct"] == 0.0), None)
        recovered_frame = next(
            (r["frame"] for r in valid if r["inverted_pct"] == 0.0 and r["rmse_pct_radius"] < 5.0),
            None,
        )
        results[method] = dict(
            exploded=exploded,
            blowup_frame=blowup_frame,
            initial=series[0],
            final=final,
            zero_inversion_frame=zero_inv_frame,
            recovered_5pct_frame=recovered_frame,
            series=series,
        )

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "meshes").mkdir(exist_ok=True)
        (export_dir / "cache").mkdir(exist_ok=True)
        fps = 30
        export_specs = []
        if "xpbd" in trajectories and "vbd" in trajectories:
            export_specs = [
                ("xpbd", "XPBD (Distance Constraints)", -1.55, "#3B82F6"),
                ("vbd", "VBD (min_j=None, Stable NH)", 1.55, "#059669"),
            ]
        elif "vbd" in trajectories:
            export_specs = [
                ("vbd", "VBD Tentacle Ball Recovery", 0.0, "#F42775"),
            ]
        objects = []
        for method, label, dx, color in export_specs:
            offset = np.array([dx, 0.0, 0.0])
            mesh_rel = f"meshes/{method}.obj"
            cache_rel = f"cache/{method}.mdd"
            # Hold frame 0 for 12 frames so the audience clearly sees the scrambled start
            hold = 12
            padded = [trajectories[method][0]] * hold + trajectories[method]
            total_frames = len(padded)
            save_obj(export_dir / mesh_rel, blender_positions(padded[0] + offset), surface_F)
            with mdd_writer(export_dir / cache_rel, total_frames, len(surface), fps) as write:
                for pts in padded:
                    write(blender_positions(pts + offset))
            objects.append(dict(
                id=method,
                label=label,
                color=color,
                stiffness="standard",
                mesh=mesh_rel,
                cache=cache_rel,
                start_frame=1,
                vertices=len(surface),
                triangles=len(surface_F),
                x_offset=dx,
            ))
        manifest = dict(
            experiment=f"scrambled_recovery_{name}",
            frames=len(padded),
            hold_frames=12,
            fps=fps,
            simulation_dt=dt,
            config=dict(steps_per_frame=1, tentacles=(name == "tentacle_noise"),
                        sphere_faces=80 if name == "tentacle_noise" else len(surface_F)),
            objects=objects,
        )
        (export_dir / "scene.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")

    return dict(
        case=name,
        vertices=len(rest),
        tets=len(tets),
        dt=dt,
        frames=frames,
        iterations=iterations,
        mu=mu,
        lambda_=lam,
        methods=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/report_data"))
    parser.add_argument("--export-render", type=Path, default=Path("build/report_renders/scrambled_recovery"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    center = np.array([0.0, 1.5, 0.0])
    radius = 0.88
    sphere = sphere_mesh(center, radius=radius, subdivisions=2)
    rng = np.random.default_rng(2024)

    # Case A: Random noise in [-R, R]^3 around center
    x_noise = center + rng.uniform(-radius, radius, size=sphere["vertices"].shape)
    print("[Exp 2A] Random noise cube recovery (320-tet sphere: Explicit vs XPBD vs VBD)...")
    case_noise = run_recovery_case(
        "random_noise", sphere, x_noise, radius=radius,
        frames=120, iterations=12,
        export_dir=args.export_render / "sphere_noise",
    )

    # Case B: Completely flattened 2D pancake (y = 1.5 +/- 1e-4)
    x_flat = sphere["vertices"].copy()
    x_flat[:, 1] = center[1] + rng.uniform(-1e-4, 1e-4, size=len(x_flat))
    print("[Exp 2B] Flattened 2D pancake recovery (320-tet sphere: Explicit vs XPBD vs VBD)...")
    case_flat = run_recovery_case(
        "collapsed_plane", sphere, x_flat, radius=radius,
        frames=90, iterations=12,
        export_dir=None,
    )

    # Case C: 80-base-face integrated tentacle ball scrambled into noise (VBD only)
    tball = tentacle_ball(center, radius=0.88, subdivisions=1)
    x_tnoise = center + np.random.default_rng(2024).uniform(-0.88, 0.88, size=tball["vertices"].shape)
    print("[Exp 2C] Tentacle ball random noise recovery (1,045 verts, 1,280 tets: VBD)...")
    case_tentacle = run_recovery_case(
        "tentacle_noise", tball, x_tnoise, radius=0.88,
        frames=150, iterations=12, methods=("vbd",),
        export_dir=args.export_render / "tentacle_noise",
    )

    out = dict(
        random_noise=case_noise,
        collapsed_plane=case_flat,
        tentacle_noise=case_tentacle,
    )
    (args.out_dir / "exp2_scrambled_recovery.json").write_text(
        json.dumps(out, indent=2), encoding="utf8"
    )

    for case_name, data in out.items():
        print(f"\n=== {case_name} ({data['vertices']} V, {data['tets']} T) ===")
        for m, info in data["methods"].items():
            init = info["initial"]
            fin = info["final"]
            print(f"  {m:10s} | exploded={str(info['exploded']):5s} "
                  f"| init inv={init['inverted_pct']:5.1f}% rmse={init['rmse_pct_radius']}% "
                  f"| final inv={fin['inverted_pct']:5.1f}% vol={fin['volume_ratio']} "
                  f"rmse={fin['rmse_pct_radius']}% | 0-inv@f={info['zero_inversion_frame']} "
                  f"| <5%rmse@f={info['recovered_5pct_frame']}")


if __name__ == "__main__":
    main()
