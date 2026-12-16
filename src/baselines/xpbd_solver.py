"""Minimal XPBD distance-constraint baseline for comparison with VBD."""

from __future__ import annotations

import numpy as np


class XPBDSolver:
    def __init__(
        self,
        rest_positions,
        tets,
        *,
        compliance=1e-5,
        masses=None,
        density=1.0,
        fixed_vertices=(),
        damping=0.0,
    ):
        rest = np.asarray(rest_positions, dtype=float)
        tets = np.asarray(tets, dtype=np.int64)
        self.vertex_count = len(rest)

        if masses is None:
            edges = rest[tets[:, 1:]] - rest[tets[:, :1]]
            Dm = edges.transpose(0, 2, 1)
            vols = np.abs(np.linalg.det(Dm)) / 6.0
            masses = np.zeros(self.vertex_count)
            np.add.at(masses, tets.ravel(), np.repeat(vols * density / 4.0, 4))

        self.masses = np.asarray(masses, dtype=float)
        self.inv_mass = np.where(self.masses > 0.0, 1.0 / self.masses, 0.0)
        self.fixed = np.zeros(self.vertex_count, dtype=bool)
        if len(fixed_vertices):
            self.fixed[np.asarray(list(fixed_vertices), dtype=int)] = True
        self.inv_mass[self.fixed] = 0.0

        tet_edges = np.array(
            [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=np.int64
        )
        edges = tets[:, tet_edges].reshape(-1, 2)
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        self.edges = edges
        self.rest_lengths = np.linalg.norm(
            rest[edges[:, 0]] - rest[edges[:, 1]], axis=1
        )
        self.compliance = float(compliance)
        self.damping = float(damping)

    def step(
        self,
        positions,
        velocities,
        dt,
        *,
        iterations=2,
        substeps=1,
        gravity=(0.0, -9.81, 0.0),
        external_forces=None,
        collision=None,
        contact_batch=None,
    ):
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and strictly positive")
        if iterations < 1 or substeps < 1:
            raise ValueError("iterations and substeps must be positive integers")

        x = np.asarray(positions, dtype=float).copy()
        v = np.asarray(velocities, dtype=float).copy()
        sub_dt = dt / int(substeps)
        gravity = np.asarray(gravity, dtype=float)

        for _ in range(int(substeps)):
            v[self.fixed] = 0.0
            v += sub_dt * gravity

            if external_forces is not None:
                v += sub_dt * (
                    np.asarray(external_forces, dtype=float) * self.inv_mass[:, None]
                )

            x_prev = x.copy()
            x += sub_dt * v
            x[self.fixed] = x_prev[self.fixed]

            alpha_tilde = (
                self.compliance / (sub_dt * sub_dt) if sub_dt > 0.0 else 0.0
            )

            for _ in range(int(iterations)):
                p0 = x[self.edges[:, 0]]
                p1 = x[self.edges[:, 1]]
                d = p1 - p0
                length = np.linalg.norm(d, axis=1)
                valid = length > 1e-12
                if not np.any(valid):
                    continue

                C = length - self.rest_lengths
                w0 = self.inv_mass[self.edges[:, 0]]
                w1 = self.inv_mass[self.edges[:, 1]]
                wsum = w0 + w1 + alpha_tilde

                lam = np.zeros_like(C)
                lam[valid] = -C[valid] / wsum[valid]

                direction = np.zeros_like(d)
                direction[valid] = d[valid] / length[valid, None]

                corr0 = -(w0 * lam)[:, None] * direction
                corr1 = +(w1 * lam)[:, None] * direction

                np.add.at(x, self.edges[:, 0], corr0)
                np.add.at(x, self.edges[:, 1], corr1)
                x[self.fixed] = x_prev[self.fixed]

            v = (x - x_prev) / sub_dt
            v[self.fixed] = 0.0
            if self.damping > 0.0:
                v *= max(0.0, 1.0 - self.damping * sub_dt)

        return x, v