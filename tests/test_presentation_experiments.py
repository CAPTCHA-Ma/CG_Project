"""Lightweight CPU smoke tests for presentation experiment scripts."""

from __future__ import annotations

import numpy as np

from scripts.exp_energy_and_coloring import run_energy_descent, run_graph_coloring_analysis
from scripts.exp_scrambled_recovery import procrustes_rmse, run_recovery_case
from scripts.exp_solver_comparison import tet_metrics
from src.solver import StableNeoHookean
from src.viewer.physics import sphere_mesh


def test_procrustes_rmse_ignores_proper_rotation_and_detects_reflection():
    rng = np.random.default_rng(42)
    pts = rng.normal(size=(24, 3))
    # 90-degree proper rotation around Z + translation -> zero RMSE
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rotated = pts @ rot.T + np.array([2.0, -1.5, 0.7])
    assert procrustes_rmse(rotated, pts) < 1e-12

    # Mirror reflection (det = -1) must NOT be treated as recovered
    reflected = pts.copy()
    reflected[:, 0] *= -1.0
    assert procrustes_rmse(reflected, pts) > 0.5


def test_collapsed_plane_recovery_reaches_zero_inversion():
    center = np.array([0.0, 1.5, 0.0])
    mesh = sphere_mesh(center, radius=0.88, subdivisions=1)
    rng = np.random.default_rng(7)
    x_flat = mesh["vertices"].copy()
    x_flat[:, 1] = center[1] + rng.uniform(-1e-4, 1e-4, size=len(x_flat))

    res = run_recovery_case(
        "smoke_flat", mesh, x_flat, radius=0.88,
        frames=15, iterations=8, methods=("vbd",), export_dir=None,
    )
    vbd = res["methods"]["vbd"]
    assert not vbd["exploded"]
    assert vbd["final"]["inverted_pct"] == 0.0
    assert vbd["final"]["rmse_pct_radius"] < 2.0


def test_energy_descent_is_strictly_monotonic():
    res = run_energy_descent(dt=1.0 / 30.0, max_iters=6)
    assert res["strictly_monotonic"] is True
    assert res["history"][1]["rel_gap"] < 0.2


def test_graph_coloring_has_zero_conflicts():
    rows = run_graph_coloring_analysis(export_dir=None)
    assert len(rows) == 5
    assert all(r["conflicts"] == 0 for r in rows)
    hero = next(r for r in rows if r["key"] == "tentacle_320")
    assert hero["vertices"] == 4165
    assert hero["tets"] == 5120
    assert hero["num_colors"] == 9


def test_tet_metrics_reports_rest_state_accurately():
    mesh = sphere_mesh(np.array([0.0, 1.0, 0.0]), radius=0.5, subdivisions=1)
    m = tet_metrics(
        mesh["vertices"], mesh["tets"], mesh["W"],
        StableNeoHookean(120.0, 480.0), mesh["Dm_inv"],
    )
    assert m["finite"] is True
    assert abs(m["volume_ratio"] - 1.0) < 1e-12
    assert abs(m["min_J"] - 1.0) < 1e-12
    assert m["inverted_pct"] == 0.0
