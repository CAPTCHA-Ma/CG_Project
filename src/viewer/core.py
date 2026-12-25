"""Renderer-independent simulation contract, selection and fixed-step playback."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

SPHERE_LEVELS = {80: 1, 320: 2, 1280: 3}
SUBSTEPS = (1, 2, 4)


@dataclass(eq=False)
class Body:
    name: str
    positions: np.ndarray
    faces: np.ndarray
    velocities: np.ndarray
    color: tuple[float, float, float]
    mass: float
    stiffness: str = "standard"
    finish: str = "matte"
    visible: bool = True
    dynamic: bool = True
    tet_count: int | None = None
    vertex_masses: np.ndarray | None = None

    @property
    def center(self):
        return np.average(self.positions, axis=0, weights=self.vertex_masses)

    @property
    def velocity(self):
        return np.average(self.velocities, axis=0, weights=self.vertex_masses)


@dataclass
class Grab:
    body: Body
    vertex: int
    target: np.ndarray
    # Initialized on the simulation device at the start of each drag.
    center_offset: object | None = None


class Simulation(Protocol):
    """Keep object identities and triangle topology stable across steps and resets."""

    bodies: list[Body]
    dt: float

    def step(self, gravity: np.ndarray, grab: Grab | None) -> None: ...
    def reset(self) -> None: ...


class Controller:
    def __init__(self, simulation: Simulation):
        if not np.isfinite(simulation.dt) or simulation.dt <= 0:
            raise ValueError("simulation.dt must be positive and finite")
        self.simulation = simulation
        self.bodies = simulation.bodies
        self.selected = self.bodies[0] if self.bodies else None
        self.playing = False
        self.gravity = True
        self.wireframe = False
        self.interactive = False
        self.planes = {"XZ"}
        self.grid = False
        self.grab: Grab | None = None
        self.frame = 0
        self.elapsed = 0.0

    def select(self, body: Body | None):
        if body is not self.selected:
            self.grab = None
        self.selected = body

    def toggle_visibility(self, body: Body):
        body.visible = not body.visible
        if body.visible and hasattr(body, "sync"):
            body.sync()
        if not body.visible and body is self.selected:
            self.select(None)

    def begin_grab(self, body: Body, point):
        self.select(body)
        if self.interactive and body.dynamic and body.visible:
            vertex = int(np.argmin(np.linalg.norm(body.positions - point, axis=1)))
            self.grab = Grab(body, vertex, body.positions[vertex].copy())

    def toggle_interaction(self):
        self.interactive = not self.interactive
        self.grab = None

    def reset(self):
        self.simulation.reset()
        self._reset_playback()

    def set_sphere_faces(self, faces):
        if faces == self.simulation.sphere_faces:
            return
        index = self.bodies.index(self.selected) if self.selected is not None else None
        self.simulation.rebuild_spheres(faces)
        self.selected = self.bodies[index] if index is not None else None
        self._reset_playback()

    def _reset_playback(self):
        self.playing = False
        self.frame = 0
        self.elapsed = 0.0
        self.grab = None

    def _step(self):
        self.simulation.step(np.array([0.0, -9.81 if self.gravity else 0.0, 0.0]), self.grab)
        self.frame += 1

    def single_step(self):
        if not self.playing:
            self._step()

    def advance(self, seconds: float):
        if not self.playing:
            self.elapsed = 0.0
            return
        dt = self.simulation.dt
        # Drop excessive catch-up work after e.g. dragging the OS window.
        limit = getattr(self.simulation, "max_steps_per_frame", 8)
        self.elapsed = min(self.elapsed + seconds, limit * dt)
        # Two fractional frames can sum to one step minus a rounding error.
        steps = int(self.elapsed / dt + 1e-10)
        for _ in range(steps):
            self._step()
        self.elapsed = max(0.0, self.elapsed - steps * dt)


class Backend(Protocol):
    def run(self, controller: Controller) -> None: ...
