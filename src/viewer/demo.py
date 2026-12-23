"""Standalone surface-particle demo with shape matching. No VBD dependency."""

from itertools import combinations

import numpy as np

from .core import Body, Grab


def unit_sphere(levels=3):
    phi = (1 + np.sqrt(5)) / 2
    points = [
        (-1, phi, 0),
        (1, phi, 0),
        (-1, -phi, 0),
        (1, -phi, 0),
        (0, -1, phi),
        (0, 1, phi),
        (0, -1, -phi),
        (0, 1, -phi),
        (phi, 0, -1),
        (phi, 0, 1),
        (-phi, 0, -1),
        (-phi, 0, 1),
    ]
    faces = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    points = list(np.asarray(points) / np.sqrt(1 + phi**2))
    for _ in range(levels):
        mids = {}

        def middle(i, j):
            key = min(i, j), max(i, j)
            if key not in mids:
                mids[key] = len(points)
                p = points[i] + points[j]
                points.append(p / np.linalg.norm(p))
            return mids[key]

        refined = []
        for i, j, k in faces:
            a, b, c = middle(i, j), middle(j, k), middle(k, i)
            refined.extend(((i, a, c), (j, b, a), (k, c, b), (a, b, c)))
        faces = refined
    return np.array(points), np.asarray(faces, dtype=np.int32)


class Demo:
    dt = 1 / 120

    def __init__(self):
        sphere, faces = unit_sphere()
        self.bodies = []
        self.rest = []
        self.starts = []
        self.radii = []
        for i, (center, radius, color, stiffness) in enumerate(
            [
                ((-1.23, 1.24, 0.08), 0.88, (0.20, 0.40, 0.91), "standard"),
                ((0.32, 2.40, -0.57), 0.69, (0.99, 0.42, 0.23), "soft"),
                ((1.44, 0.85, 0.23), 0.62, (0.57, 0.39, 0.90), "firm"),
            ]
        ):
            self.radii.append(radius)
            self.starts.append(np.array(center))
            self.rest.append(radius * sphere)
            self.bodies.append(
                Body(
                    f"Sphere {i + 1:02}",
                    radius * sphere + center,
                    faces,
                    np.zeros_like(sphere),
                    color,
                    round(2 * radius**3, 3),
                    stiffness,
                )
            )

    def reset(self):
        for body, origin, rest in zip(self.bodies, self.starts, self.rest):
            body.positions[:] = rest + origin
            body.velocities.fill(0)

    def step(self, gravity: np.ndarray, grab: Grab | None):
        previous = [b.positions.copy() for b in self.bodies]
        for body, rest, radius in zip(self.bodies, self.rest, self.radii):
            x, v = body.positions, body.velocities
            v += gravity * self.dt
            if grab and grab.body is body:
                i = grab.vertex
                # Spread the spring over a patch so a single triangle cannot spike.
                d2 = np.sum((rest - rest[i]) ** 2, axis=1)
                weights = 0.16 + np.exp(-d2 / (0.50 * radius**2))
                force = 550 * (grab.target - x[i]) - 52 * v[i]
                force *= min(1.0, 240 / max(np.linalg.norm(force), 1e-8))
                v += self.dt * weights[:, None] * force / body.mass
            x += self.dt * v
            # Best-fit proper rotation of the rest shape, then partial projection.
            center = x.mean(axis=0)
            u, _, vt = np.linalg.svd(rest.T @ (x - center))
            if np.linalg.det(u @ vt) < 0:
                u[:, -1] *= -1
            recover = {"soft": 0.09, "standard": 0.18, "firm": 0.38}[body.stiffness]
            x += recover * (center + rest @ (u @ vt) - x)

        # Coarse sphere contacts are sufficient for this independent viewer demo.
        for i, j in combinations(range(len(self.bodies)), 2):
            a, b = self.bodies[i], self.bodies[j]
            delta = a.center - b.center
            distance = np.linalg.norm(delta)
            overlap = self.radii[i] + self.radii[j] - distance
            if overlap > 0:
                normal = delta / distance if distance > 1e-8 else np.array([1.0, 0.0, 0.0])
                shift = 0.35 * overlap * normal / (a.mass + b.mass)
                a.positions += shift * b.mass
                b.positions -= shift * a.mass

        for body, old in zip(self.bodies, previous):
            x, v = body.positions, body.velocities
            touching = x[:, 1] < 0
            x[touching, 1] = 0
            v[:] = (x - old) / self.dt
            v[touching] *= (0.86, 0.0, 0.86)
            if touching.any():
                v[:, ::2] *= 0.98
            v[:] = 0.94 * v + 0.059 * v.mean(axis=0)
