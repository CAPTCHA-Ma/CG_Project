"""Experiments 3 & 4: VBD Variational Energy Descent, Iteration Study, and Graph Coloring Analysis.

Produces:
  - Exp 3A: Single-step Incremental Potential E_IP(x) and gradient norm ||g|| vs. iteration
    at peak impact deformation (proving monotonic descent and fast second-order convergence).
  - Exp 3B: Macroscopic drop trajectory sensitivity to VBD iteration count k in {1, 2, 5, 10, 20}.
  - Exp 4: Graph coloring statistics across all project meshes (80/320/1280 spheres and
    80/320-base tentacle balls, plus 216-ball hero scale) and colored mesh JSON for Blender.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.collision import make_contact_batch
from src.geometry.tentacle_ball import tentacle_ball
from src.io.mdd import blender_positions
from src.solver import StableNeoHookean, VBD_Solver
from src.viewer.physics import sphere_mesh


GRAVITY = np.array([0.0, -9.81, 0.0])


def incremental_potential(
    solver: VBD_Solver,
    x: np.ndarray,
    x_tilde: np.ndarray,
    dt: float,
    plane_y: float = 0.0,
    k_plane: float = 1800.0,
) -> tuple[float, float, float, float, float]:
    """Compute exact IP energy (inertial + elastic + plane penalty) and global gradient norm."""
    masses = solver._masses
    diff = x - x_tilde
    e_inertia = 0.5 / (dt * dt) * float(np.sum(masses * np.sum(diff * diff, axis=1)))

    F = solver._deformation(x)
    e_elastic = float(np.sum(solver.material.energy(F, solver._volumes, solver._material_scale)))

    pen = np.maximum(0.0, plane_y - x[:, 1])
    e_contact = 0.5 * k_plane * float(np.sum(pen * pen))

    # Global gradient g = M/dt^2 (x - x_tilde) + grad E_elastic + grad E_contact
    grad = (masses / (dt * dt))[:, None] * diff
    for batch in solver._batches:
        eg, _, _, _ = solver.material.vertex_terms(
            F[batch.elements], batch.shape_gradients,
            solver._volumes[batch.elements], solver._scales(batch),
        )
        np.add.at(grad, batch.vertices[batch.rows], eg)
    grad[:, 1] -= k_plane * pen
    grad[solver._fixed] = 0.0

    total = e_inertia + e_elastic + e_contact
    return total, e_inertia, e_elastic, e_contact, float(np.linalg.norm(grad))


def run_energy_descent(mu: float = 480.0, lam: float = 1920.0,
                       dt: float = 1.0 / 30.0, max_iters: int = 30) -> dict:
    """Measure monotonic IP descent on a high-energy impact frame (320-tet sphere)."""
    mesh = sphere_mesh(np.array([0.0, 1.05, 0.0]), radius=0.88, subdivisions=2)
    rest = mesh["vertices"].copy()
    # Set up an energetic ground-impact state (downward velocity = -6.0 m/s)
    v0 = np.tile(np.array([0.0, -6.0, 0.0]), (len(rest), 1))
    k_plane = 1800.0
    plane_y = 0.0
    contact = make_contact_batch(plane_y=plane_y, k_plane=k_plane)

    # Zero damping so the variational Incremental Potential is exact and conservative
    solver = VBD_Solver.from_mesh_data(
        mesh, mu=mu, lambda_=lam, damping=0.0, min_j=1e-6, backend="cpu",
    )

    x_prev = rest.copy()
    x_tilde = x_prev + dt * v0 + (dt * dt) * GRAVITY

    # Run reference to 200 iterations to find near-exact minimum E*
    x_ref = x_tilde.copy()
    x_ref_init, _ = solver.step(x_prev, v0, dt, iterations=200, gravity=GRAVITY, contact_batch=contact)
    e_star, _, _, _, g_star = incremental_potential(solver, x_ref_init, x_tilde, dt, plane_y, k_plane)

    # Record iteration-by-iteration energy starting from iteration 0 (x_tilde)
    # Using exact VBD_Solver color sweep loop (identical to solver.step)
    x = x_tilde.copy()
    F = solver._deformation(x)
    previous_F = solver._deformation(x_prev)
    if solver.min_j is not None:
        lower = np.minimum(np.linalg.det(previous_F), solver.min_j)
        if np.any(np.linalg.det(F) < lower):
            x, F = x_prev.copy(), previous_F.copy()

    inertia = solver._masses / (dt * dt)
    identity = np.eye(3)

    history = []
    e0, ei0, ee0, ec0, g0 = incremental_potential(solver, x, x_tilde, dt, plane_y, k_plane)
    history.append(dict(
        iteration=0, total_energy=e0, inertial_energy=ei0,
        elastic_energy=ee0, contact_energy=ec0, grad_norm=g0,
        energy_gap=max(e0 - e_star, 1e-16),
    ))

    monotonic = True
    prev_e = e0
    for it in range(1, max_iters + 1):
        snapshot = x.view()
        snapshot.flags.writeable = False
        for batch in solver._batches:
            vertices = batch.vertices
            local_inertia = inertia[vertices]
            gradient = local_inertia[:, None] * (x[vertices] - x_tilde[vertices])
            hessian = local_inertia[:, None, None] * identity
            local_F = F[batch.elements]
            eg, eh, J, dJ = solver.material.vertex_terms(
                local_F, batch.shape_gradients, solver._volumes[batch.elements],
            )
            np.add.at(gradient, batch.rows, eg)
            np.add.at(hessian, batch.rows, eh)
            # Exact plane contact (consistent with contact_batch)
            pen = np.maximum(0.0, plane_y - x[vertices, 1])
            active = pen > 0.0
            gradient[active, 1] -= k_plane * pen[active]
            hessian[active, 1, 1] += k_plane

            delta = solver._solve_local(gradient, hessian)
            delta = solver._limit_inversion(delta, batch, J, dJ)
            x[vertices] += delta
            F[batch.elements] += delta[batch.rows, :, None] * batch.shape_gradients[:, None, :]

        e_tot, e_i, e_e, e_c, g_norm = incremental_potential(solver, x, x_tilde, dt, plane_y, k_plane)
        if e_tot > prev_e + 1e-9:
            monotonic = False
        prev_e = e_tot
        history.append(dict(
            iteration=it,
            total_energy=e_tot,
            inertial_energy=e_i,
            elastic_energy=e_e,
            contact_energy=e_c,
            grad_norm=g_norm,
            energy_gap=max(e_tot - e_star, 1e-16),
            rel_gap=(max(e_tot - e_star, 1e-16) / max(e0 - e_star, 1e-16)),
        ))

    history[0]["rel_gap"] = 1.0
    return dict(
        dt=dt,
        mu=mu,
        lambda_=lam,
        k_plane=k_plane,
        vertices=len(rest),
        tets=len(mesh["tets"]),
        e_star_200=e_star,
        g_star_200=g_star,
        strictly_monotonic=monotonic,
        history=history,
    )


def run_iteration_convergence(mu: float = 480.0, lam: float = 1920.0,
                              dt: float = 1.0 / 60.0, frames: int = 120) -> dict:
    """Compare macroscopic drop behavior across VBD iteration counts k in {1, 2, 5, 10, 20}."""
    mesh = sphere_mesh(np.array([0.0, 2.6, 0.0]), radius=0.88, subdivisions=2)
    rest = mesh["vertices"]
    tets = mesh["tets"]
    dm_inv = mesh["Dm_inv"]
    vols = mesh["W"]
    masses = np.zeros(len(rest))
    np.add.at(masses, tets.ravel(), np.repeat(vols / 4.0, 4))
    total_mass = float(masses.sum())
    contact = make_contact_batch(plane_y=0.0, k_plane=1800.0)
    solver = VBD_Solver.from_mesh_data(
        mesh, mu=mu, lambda_=lam, masses=masses, damping=0.005, min_j=1e-6, backend="cpu",
    )

    runs = {}
    for k in (1, 2, 5, 10, 20):
        x = rest.copy()
        v = np.zeros_like(rest)
        com_y_list = []
        vol_list = []
        min_j_seen = 1.0
        t0 = perf_counter()
        for f in range(frames):
            if f > 0:
                x, v = solver.step(x, v, dt, iterations=k, gravity=GRAVITY, contact_batch=contact)
            com_y = float(np.sum(x[:, 1] * masses) / total_mass)
            pts = x[tets]
            F = (pts[:, 1:] - pts[:, :1]).transpose(0, 2, 1) @ dm_inv
            J = np.linalg.det(F)
            vol_ratio = float(np.sum(J * vols) / np.sum(vols))
            min_j_seen = min(min_j_seen, float(np.min(J)))
            com_y_list.append(round(com_y, 5))
            vol_list.append(round(vol_ratio, 5))
        elapsed_ms = (perf_counter() - t0) * 1000.0 / max(frames - 1, 1)
        trough = int(np.argmin(com_y_list))
        rebound = max(com_y_list[trough:])
        runs[str(k)] = dict(
            iterations=k,
            min_com_y=round(min(com_y_list), 4),
            rebound_peak_y=round(rebound, 4),
            rebound_ratio_pct=round(100.0 * rebound / 2.6, 2),
            min_volume_ratio=round(min(vol_list), 4),
            min_J=round(min_j_seen, 5),
            mean_step_ms=round(elapsed_ms, 3),
            com_y=com_y_list,
            volume_ratio=vol_list,
        )
    return dict(dt=dt, frames=frames, mu=mu, lambda_=lam, runs=runs)


def run_graph_coloring_analysis(export_dir: Path | None = None) -> list[dict]:
    """Compute graph coloring parallelism stats across all 5 representative meshes."""
    meshes = [
        ("sphere_80", "光滑球 (80面)", sphere_mesh(np.zeros(3), 0.88, subdivisions=1)),
        ("sphere_320", "光滑球 (320面)", sphere_mesh(np.zeros(3), 0.88, subdivisions=2)),
        ("sphere_1280", "光滑球 (1280面)", sphere_mesh(np.zeros(3), 0.88, subdivisions=3)),
        ("tentacle_80", "触须球 (80基面/80触须)", tentacle_ball(np.zeros(3), 0.74, subdivisions=1)),
        ("tentacle_320", "主镜头触须球 (320基面/320触须)", tentacle_ball(np.zeros(3), 0.74, subdivisions=2)),
    ]
    rows = []
    for key, label, m in meshes:
        colors = np.asarray(m["colors"], dtype=int)
        tets = np.asarray(m["tets"], dtype=int)
        n_verts = len(m["vertices"])
        n_tets = len(tets)
        n_surf_v = len(m["surface_indices"])
        n_surf_f = len(m["surface_F"])
        num_colors = int(colors.max() + 1)
        counts = [int(np.sum(colors == c)) for c in range(num_colors)]
        # Verify zero color conflicts across every tetrahedron
        tet_colors = np.sort(colors[tets], axis=1)
        conflicts = int(np.sum(np.any(tet_colors[:, 1:] == tet_colors[:, :-1], axis=1)))
        rows.append(dict(
            key=key,
            label=label,
            vertices=n_verts,
            tets=n_tets,
            surface_vertices=n_surf_v,
            surface_triangles=n_surf_f,
            num_colors=num_colors,
            min_batch=min(counts),
            max_batch=max(counts),
            mean_batch=round(n_verts / num_colors, 1),
            batch_sizes=counts,
            conflicts=conflicts,
            hero_216_vertices=n_verts * 216,
            hero_216_tets=n_tets * 216,
            hero_216_mean_parallel_threads=round(n_verts * 216 / num_colors, 1),
        ))

        if export_dir is not None and key in ("sphere_320", "tentacle_320"):
            export_dir.mkdir(parents=True, exist_ok=True)
            surf_idx = np.asarray(m["surface_indices"], dtype=int)
            pts = blender_positions(m["vertices"][surf_idx]).tolist()
            faces = np.asarray(m["surface_F"], dtype=int).tolist()
            surf_colors = colors[surf_idx].tolist()
            payload = dict(
                key=key,
                label=label,
                num_colors=num_colors,
                batch_sizes=counts,
                vertices=pts,
                faces=faces,
                vertex_colors=surf_colors,
            )
            (export_dir / f"{key}_coloring.json").write_text(
                json.dumps(payload), encoding="utf8"
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/report_data"))
    parser.add_argument("--export-render", type=Path, default=Path("build/report_renders/graph_coloring"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[Exp 3A] Measuring monotonic Incremental Potential descent (dt=1/30s & dt=1/60s)...")
    descent_30 = run_energy_descent(dt=1.0 / 30.0, max_iters=30)
    descent_60 = run_energy_descent(dt=1.0 / 60.0, max_iters=30)

    print("[Exp 3B] Measuring macroscopic iteration convergence (k=1,2,5,10,20)...")
    iter_conv = run_iteration_convergence()

    print("[Exp 4] Computing graph coloring statistics & exporting visualization meshes...")
    coloring = run_graph_coloring_analysis(export_dir=args.export_render)

    (args.out_dir / "exp3_energy_convergence.json").write_text(
        json.dumps(dict(descent_dt30=descent_30, descent_dt60=descent_60, iteration_study=iter_conv), indent=2),
        encoding="utf8",
    )
    (args.out_dir / "exp4_graph_coloring.json").write_text(
        json.dumps(coloring, indent=2), encoding="utf8"
    )
    with (args.out_dir / "exp4_graph_coloring.csv").open("w", newline="", encoding="utf8") as f:
        fields = [k for k in coloring[0].keys() if k != "batch_sizes"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in coloring:
            writer.writerow({k: row[k] for k in fields})

    print(f"\n=== Energy Descent (dt=1/30s) strictly_monotonic={descent_30['strictly_monotonic']} ===")
    for h in descent_30["history"]:
        if h["iteration"] in (0, 1, 2, 5, 10, 20, 30):
            print(f"  iter={h['iteration']:2d} | E_IP={h['total_energy']:10.4f} "
                  f"| rel_gap={h['rel_gap']:.3e} | ||g||={h['grad_norm']:.3e}")

    print("\n=== Iteration Study (dt=1/60s, 120 frames) ===")
    for k, info in iter_conv["runs"].items():
        print(f"  k={int(k):2d} | rebound={info['rebound_ratio_pct']:5.2f}% "
              f"| min_vol={info['min_volume_ratio']:.4f} | min_J={info['min_J']:.5f} "
              f"| {info['mean_step_ms']:.3f} ms/step")

    print("\n=== Graph Coloring Summary ===")
    for r in coloring:
        print(f"  {r['key']:14s} | V={r['vertices']:5d} T={r['tets']:5d} "
              f"| K={r['num_colors']:2d} | batch=[{r['min_batch']}..{r['max_batch']}] "
              f"avg={r['mean_batch']:6.1f} | conflicts={r['conflicts']}")


if __name__ == "__main__":
    main()
