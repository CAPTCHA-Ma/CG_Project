"""Explicit Euler baseline for comparison with VBD."""

from __future__ import annotations

import numpy as np

from src.solver import VBD_Solver
from src.solver.vbd_solver import ContactAccumulator


class ExplicitSolver:
    def __init__(
        self,
        rest_positions,
        tets,
        *,
        mu,
        lambda_,
        dm_inv=None,
        volumes=None,
        masses=None,
        density=1.0,
        fixed_vertices=(),
        damping=0.0,
    ):
        self._ref = VBD_Solver(
            rest_positions,
            tets,
            mu=mu,
            lambda_=lambda_,
            dm_inv=dm_inv,
            volumes=volumes,
            masses=masses,
            density=density,
            fixed_vertices=fixed_vertices,
            damping=damping,
            backend="cpu",
        )
        self.vertex_count = self._ref.vertex_count
        self._masses = self._ref._masses
        self._fixed = self._ref._fixed

    def _internal_gradient(self, positions):
        x = np.asarray(positions, dtype=float)
        grad = np.zeros_like(x)
        F = self._ref._deformation(x)
        for batch in self._ref._batches:
            elastic_g, _, _, _ = self._ref.material.vertex_terms(
                F[batch.elements],
                batch.shape_gradients,
                self._ref._volumes[batch.elements],
            )
            np.add.at(grad, batch.vertices[batch.rows], elastic_g)
        return grad

    def step(
        self,
        positions,
        velocities,
        dt,
        *,
        gravity=(0.0, -9.81, 0.0),
        external_forces=None,
        collision=None,
        contact_batch=None,
    ):
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and strictly positive")

        previous = np.asarray(positions, dtype=float)
        x = previous.copy()
        v = np.asarray(velocities, dtype=float).copy()

        contact_previous = x - dt * v

        gradient = self._internal_gradient(x)
        hessian = np.zeros((self.vertex_count, 3, 3), dtype=float)

        if contact_batch is not None:
            vertices = np.arange(self.vertex_count)
            readonly = vertices.view()
            readonly.flags.writeable = False
            accumulator = ContactAccumulator(vertices, gradient, hessian)
            contact_batch(x, readonly, accumulator, contact_previous, dt)

        if collision is not None:
            for i in range(self.vertex_count):
                g, H = collision(i, x, contact_previous, dt)
                gradient[i] += np.asarray(g, dtype=float)
                hessian[i] += np.asarray(H, dtype=float)

        acceleration = np.broadcast_to(
            np.asarray(gravity, dtype=float), x.shape
        ).copy()

        if external_forces is not None:
            acceleration += np.asarray(external_forces, dtype=float) / self._masses[:, None]

        acceleration -= gradient / self._masses[:, None]

        v_new = v + dt * acceleration
        x_new = x + dt * v_new

        if np.any(self._fixed):
            x_new[self._fixed] = previous[self._fixed]
            v_new[self._fixed] = 0.0

        return x_new, v_new