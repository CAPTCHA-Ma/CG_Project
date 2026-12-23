"""Compare proxy contact curves on controlled two-sphere scenes."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.benchmark_viewer import LEVELS
from src.viewer.physics import Solid, StepMetrics, sphere_contacts, sphere_mesh


ZERO = np.zeros(3)
DT = 1 / 60


class ForceSum:
    def __init__(self):
        self.force = np.zeros(3)

    def add_force_hessian(self, vertex, force, hessian):
        self.force += force


def make_pair(level, radii):
    return [
        Solid(sphere_mesh((i * sum(radii), 3, 0), radius, level),
              str(i), (1, 1, 1), "standard", "cpu")
        for i, radius in enumerate(radii)
    ]


def sample_pair(solids, model):
    measurements = StepMetrics()
    contacts = sphere_contacts(solids, 0, ZERO, measurements, proxy_model=model)
    forces = []
    for solid, contact in zip(solids, contacts):
        result = ForceSum()
        if contact is not None:
            contact(solid.x, solid.surface, result, solid.x, DT)
        forces.append(result.force)
    axis = solids[1].center - solids[0].center
    axis /= np.linalg.norm(axis)
    gap = float((solids[1].positions @ axis).min() - (solids[0].positions @ axis).max())
    return {
        "axial_surface_gap": gap,
        "axial_overlap": max(-gap, 0.0),
        "normal_force": float((forces[1] - forces[0]) @ axis / 2),
        "candidate_pairs_directed": measurements.candidate_pairs,
        "active_pairs_directed": measurements.active_pairs,
    }


def impact_curve(level, radii, model, lateral_offset):
    solids = make_pair(level, radii)
    a, b = solids
    b.x += [0.25, 0, lateral_offset]
    a.v[:, 0] = 1.0
    b.v[:, 0] = -1.0
    a.sync()
    b.sync()
    impact = []
    for step in range(60):
        callbacks = sphere_contacts(solids, DT, ZERO, proxy_model=model)
        for solid, contact in zip(solids, callbacks):
            solid.advance(ZERO, None, DT, 2, contact, None)
        impact.append(dict(sample_pair(solids, model), time_s=(step + 1) * DT))
    return impact


def compare(faces, radii, model):
    level = LEVELS[faces]
    solids = make_pair(level, radii)
    compression = []
    for gap in (0.20, 0.10, 0.05, 0.02, 0.0, -0.02, -0.05, -0.10, -0.15):
        b = solids[1]
        b.x[:] = b.rest + [gap, 0, 0]
        b.sync()
        compression.append(dict(sample_pair(solids, model), nominal_gap=gap))

    impact = impact_curve(level, radii, model, 0)
    glancing = impact_curve(level, radii, model, 0.75 * sum(radii))
    return {"faces_per_ball": faces, "radii": radii, "proxy_model": model,
            "max_impact_axial_overlap": max(row["axial_overlap"] for row in impact),
            "max_glancing_axial_overlap": max(row["axial_overlap"] for row in glancing),
            "compression": compression, "impact": impact, "glancing": glancing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = [compare(faces, radii, model)
              for faces in LEVELS for radii in ((0.8, 0.8), (0.88, 0.62))
              for model in ("legacy", "adaptive")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
