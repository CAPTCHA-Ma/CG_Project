"""Vertex Block Descent for tetrahedral soft bodies with CPU and CUDA backends."""

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional

import numpy as np


Array = np.ndarray
CollisionCallback = Callable[[int, Array, Array, float], tuple[Array, Array]]
IDENTITY = np.eye(3)


def _finite_array(name: str, value, shape: tuple[int, ...]) -> Array:
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite and have shape {shape}")
    return result


def _cofactor(F: Array) -> Array:
    return np.stack(
        (np.cross(F[..., :, 1], F[..., :, 2]),
         np.cross(F[..., :, 2], F[..., :, 0]),
         np.cross(F[..., :, 0], F[..., :, 1])),
        axis=-1,
    )


def _determinant(F: Array, cofactor: Array) -> Array:
    return np.sum(F[..., :, 0] * cofactor[..., :, 0], axis=-1)


@dataclass(frozen=True)
class StableNeoHookean:
    """Log-free Stable Neo-Hookean model, with zero energy at rest."""

    mu: float
    lambda_: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.mu) or self.mu <= 0:
            raise ValueError("mu must be finite and strictly positive")
        if not np.isfinite(self.lambda_) or self.lambda_ <= 0:
            raise ValueError("lambda_ must be finite and strictly positive")

    def coefficients(self, scale):
        if scale is None:
            return np.asarray(self.mu), np.asarray(self.lambda_)
        return self.mu * scale[..., 0], self.lambda_ * scale[..., 1]

    def energy(self, F: Array, volume: Array, scale=None) -> Array:
        mu, lam = self.coefficients(scale)
        volume_change = np.linalg.det(F) - 1
        stretch = np.sum(F * F, axis=(-2, -1)) - 3
        return volume * (0.5 * mu * stretch - mu * volume_change
                         + 0.5 * lam * volume_change**2)

    def vertex_terms(self, F: Array, shape_gradient: Array, volume: Array, scale=None):
        """Return per-element gradient, diagonal Hessian block, J and dJ/dx_i."""
        mu, lam = self.coefficients(scale)
        cofactor = _cofactor(F)
        J = _determinant(F, cofactor)
        dJ = np.einsum("...ij,...j->...i", cofactor, shape_gradient)
        stretch_derivative = np.einsum("...ij,...j->...i", F, shape_gradient)
        gradient = (mu[..., None] * stretch_derivative
                    + (lam * (J - 1) - mu)[..., None] * dJ)
        # Varying a single vertex changes F by a rank-one matrix, so J is
        # affine in that vertex and its second derivative in this block is zero.
        norm_squared = np.sum(shape_gradient**2, axis=-1)
        hessian = ((mu * norm_squared)[..., None, None] * IDENTITY
                   + lam[..., None, None] * dJ[..., :, None] * dJ[..., None, :])
        volume = np.asarray(volume)
        return (volume[..., None] * gradient,
                volume[..., None, None] * hessian, J, dJ)


@dataclass(frozen=True)
class _ColorBatch:
    vertices: Array
    rows: Array
    elements: Array
    shape_gradients: Array
    color: int


class ContactAccumulator:
    """Add current-batch contact forces and energy Hessians to the local systems."""

    def __init__(self, vertices: Array, gradient: Array, hessian: Array) -> None:
        self._rows = {int(vertex): row for row, vertex in enumerate(vertices)}
        self._gradient = gradient
        self._hessian = hessian

    def add_force_hessian(self, i: int, force: Array, hessian: Array) -> None:
        if i not in self._rows:
            raise ValueError(f"collision vertex {i} is outside the current color batch")
        force = _finite_array("collision force", force, (3,))
        hessian = _finite_array("collision Hessian", hessian, (3, 3))
        row = self._rows[i]
        self._gradient[row] -= force
        self._hessian[row] += hessian


ContactBatchCallback = Callable[[Array, Array, ContactAccumulator, Array, float], None]


def _add_cpu_contacts(vertices, x, previous, dt, gradient, hessian, collision, contact_batch):
    if contact_batch is not None:
        readonly_vertices = vertices.view()
        readonly_vertices.flags.writeable = False
        accumulator = ContactAccumulator(vertices, gradient, hessian)
        contact_batch(x, readonly_vertices, accumulator, previous, dt)
    if collision is not None:
        for row, vertex in enumerate(vertices):
            g, H = collision(int(vertex), x, previous, dt)
            gradient[row] += _finite_array("collision gradient", g, (3,))
            hessian[row] += _finite_array("collision Hessian", H, (3, 3))


def _greedy_groups(tets: Array, vertex_count: int) -> list[Array]:
    neighbors = [set() for _ in range(vertex_count)]
    for tet in tets:
        for vertex in tet:
            neighbors[vertex].update(tet)

    colors = np.full(vertex_count, -1, dtype=int)
    for vertex, adjacent in enumerate(neighbors):
        used = {colors[neighbor] for neighbor in adjacent}
        colors[vertex] = next(color for color in range(len(used) + 1) if color not in used)
    return [np.flatnonzero(colors == color) for color in range(colors.max() + 1)]


class VBD_Solver:
    """Color-batched VBD with lumped masses and a per-vertex contact callback."""

    @classmethod
    def from_mesh_data(cls, mesh: Mapping[str, Array], *, mu: float, lambda_: float,
                       **options) -> "VBD_Solver":
        """Build from the geometry pipeline's result or an open np.load archive."""
        vertices = mesh["vertices"]
        colors = np.asarray(mesh["colors"])
        if colors.shape != (len(vertices),) or colors.dtype.kind not in "iu":
            raise ValueError("colors must contain one integer per physical vertex")
        labels = np.unique(colors)
        if not np.array_equal(labels, np.arange(len(labels))):
            raise ValueError("colors must be consecutive starting at zero")
        if "num_colors" in mesh:
            count = np.asarray(mesh["num_colors"])
            if count.ndim != 0 or count.dtype.kind not in "iu" or count.item() != len(labels):
                raise ValueError("num_colors must be an integer matching the number of distinct colors")
        # The geometry pipeline saves batches as a pickled object array. Its
        # numeric colors encode the same ordering and work with allow_pickle=False.
        groups = [np.flatnonzero(colors == label) for label in labels]
        return cls(vertices, mesh["tets"], dm_inv=mesh["Dm_inv"], volumes=mesh["W"],
                   color_groups=groups, mu=mu, lambda_=lambda_, **options)

    def __init__(
        self,
        rest_positions: Array,
        tets: Array,
        *,
        mu: float,
        lambda_: float,
        material_scale: Optional[Array] = None,
        dm_inv: Optional[Array] = None,
        volumes: Optional[Array] = None,
        color_groups: Optional[Iterable[Array]] = None,
        masses: Optional[Array] = None,
        density: float = 1.0,
        fixed_vertices: Iterable[int] = (),
        damping: float = 0.0,
        min_j: Optional[float] = 1e-6,
        spd_relative_floor: float = 1e-8,
        backend: str = "cpu",
        cuda_dtype: str = "float32",
    ) -> None:
        if backend not in ("cpu", "cuda"):
            raise ValueError("backend must be 'cpu' or 'cuda'")
        rest = np.asarray(rest_positions, dtype=float)
        elements = np.asarray(tets)
        if rest.ndim != 2 or rest.shape[1] != 3 or not len(rest) or not np.isfinite(rest).all():
            raise ValueError("rest_positions must be a nonempty finite (N, 3) array")
        if elements.ndim != 2 or elements.shape[1] != 4 or not len(elements):
            raise ValueError("tets must have shape (M, 4) with at least one tetrahedron")
        if elements.dtype.kind not in "iu" or np.any(elements < 0) or np.any(elements >= len(rest)):
            raise ValueError("tets must contain zero-based vertex indices")

        self.material = StableNeoHookean(mu, lambda_)
        # Per-tet multipliers for (mu, lambda), independent of volume and mass.
        self._material_scale = None
        if material_scale is not None:
            scale = _finite_array("material_scale", material_scale, (len(elements), 2))
            if np.any(scale <= 0):
                raise ValueError("material_scale must be positive")
            self._material_scale = scale.copy(order="C")
        self.vertex_count = len(rest)
        self._tets = elements.astype(np.intp, copy=True)
        edges = rest[self._tets[:, 1:]] - rest[self._tets[:, :1]]
        Dm = edges.transpose(0, 2, 1)
        det = np.linalg.det(Dm)
        rest_volumes = np.abs(det) / 6
        if np.any(rest_volumes <= 0) or not np.isfinite(rest_volumes).all():
            raise ValueError("rest tetrahedra must have finite, nonzero volume")
        if dm_inv is None:
            dm_inv = np.linalg.inv(Dm)
        else:
            dm_inv = _finite_array("dm_inv", dm_inv, Dm.shape)
            if not np.allclose(Dm @ dm_inv, IDENTITY, atol=1e-6, rtol=1e-6):
                raise ValueError("dm_inv must invert the supplied rest tetrahedra")
        if volumes is not None:
            volumes = _finite_array("volumes", volumes, rest_volumes.shape)
            if np.any(volumes <= 0) or not np.allclose(volumes, rest_volumes, atol=0, rtol=1e-5):
                raise ValueError("volumes must match abs(det(Dm)) / 6")
            rest_volumes = volumes
        self._volumes = rest_volumes.copy()
        self._shape_gradients = np.concatenate(
            (-dm_inv.sum(axis=1, keepdims=True), dm_inv), axis=1
        )

        if masses is None:
            if not np.isfinite(density) or density <= 0:
                raise ValueError("density must be finite and strictly positive")
            masses = np.zeros(self.vertex_count)
            np.add.at(masses, self._tets.ravel(), np.repeat(self._volumes * density / 4, 4))
        self._masses = _finite_array("masses", masses, (self.vertex_count,)).copy()
        if np.any(self._masses <= 0):
            raise ValueError("all vertices must have strictly positive mass")
        if not np.isfinite(damping) or damping < 0:
            raise ValueError("damping must be finite and nonnegative")
        if min_j is not None and not (0 < min_j < 1):
            raise ValueError("min_j must be None or in (0, 1)")
        if not (0 < spd_relative_floor <= 1):
            raise ValueError("spd_relative_floor must be in (0, 1]")
        self.damping = damping
        self.min_j = min_j
        self.spd_relative_floor = spd_relative_floor

        self._fixed = np.zeros(self.vertex_count, dtype=bool)
        fixed = np.asarray(list(fixed_vertices))
        if fixed.size:
            self._fixed[self._indices(fixed, "fixed_vertices")] = True
        groups = _greedy_groups(self._tets, self.vertex_count) if color_groups is None else color_groups
        self._batches = self._build_batches(groups)
        self.backend = backend
        self._cuda = None
        if backend == "cuda":
            from .vbd_cuda import CudaSolver

            self._cuda = CudaSolver(self, cuda_dtype)

    def _indices(self, values: Array, name: str) -> Array:
        values = np.asarray(values)
        if values.ndim != 1 or values.dtype.kind not in "iu":
            raise ValueError(f"{name} must be a 1D array of vertex indices")
        if np.any(values < 0) or np.any(values >= self.vertex_count):
            raise ValueError(f"{name} contains an out-of-range vertex index")
        return values.astype(np.intp, copy=True)

    def _build_batches(self, groups: Iterable[Array]) -> list[_ColorBatch]:
        groups = [self._indices(group, "color group") for group in groups]
        if not groups or not np.array_equal(np.sort(np.concatenate(groups)), np.arange(self.vertex_count)):
            raise ValueError("color groups must cover every vertex exactly once")

        colors = np.empty(self.vertex_count, dtype=np.intp)
        for color, group in enumerate(groups):
            colors[group] = color
        tet_colors = np.sort(colors[self._tets], axis=1)
        if np.any(tet_colors[:, 1:] == tet_colors[:, :-1]):
            raise ValueError("vertices of a tetrahedron must have different colors")

        batches = []
        for color, group in enumerate(groups):
            vertices = group[~self._fixed[group]]
            if not len(vertices):
                continue
            local_rows = np.full(self.vertex_count, -1, dtype=np.intp)
            local_rows[vertices] = np.arange(len(vertices))
            elements, corners = np.where((colors[self._tets] == color) & ~self._fixed[self._tets])
            rows = local_rows[self._tets[elements, corners]]
            batches.append(_ColorBatch(vertices, rows, elements, self._shape_gradients[elements, corners], color))
        return batches

    def _deformation(self, positions: Array) -> Array:
        points = positions[self._tets]
        # Subtract the first corner before multiplying to cancel translations.
        return (points[:, 1:] - points[:, :1]).transpose(0, 2, 1) @ self._shape_gradients[:, 1:]

    def elastic_energy(self, positions: Array) -> float:
        if self._cuda is not None and isinstance(positions, self._cuda.cp.ndarray):
            positions = self._cuda.cp.asnumpy(positions)
        positions = _finite_array("positions", positions, (self.vertex_count, 3))
        return float(np.sum(self.material.energy(self._deformation(positions), self._volumes,
                                                 self._material_scale)))

    def _scales(self, batch):
        return None if self._material_scale is None else self._material_scale[batch.elements]

    def _damping_blocks(self, F: Array, dt: float) -> Array:
        blocks = np.zeros((self.vertex_count, 3, 3))
        if self.damping:
            for batch in self._batches:
                _, hessian, _, _ = self.material.vertex_terms(
                    F[batch.elements], batch.shape_gradients, self._volumes[batch.elements],
                    self._scales(batch)
                )
                np.add.at(blocks, batch.vertices[batch.rows], (self.damping / dt) * hessian)
        return blocks

    def _solve_local(self, gradient: Array, hessian: Array) -> Array:
        symmetric = 0.5 * (hessian + hessian.swapaxes(-1, -2))
        eigenvalues, axes = np.linalg.eigh(symmetric)
        # Use the magnitude of the strongest curvature as the regularization scale.
        scale = np.max(np.abs(eigenvalues), axis=1)
        floor = np.maximum(self.spd_relative_floor * scale, np.finfo(float).tiny)
        eigenvalues = np.maximum(eigenvalues, floor[:, None])
        local_gradient = np.einsum("nji,nj->ni", axes, gradient)
        return np.einsum("nij,nj->ni", axes, -local_gradient / eigenvalues)

    def _limit_inversion(self, delta: Array, batch: _ColorBatch, J: Array, dJ: Array) -> Array:
        if self.min_j is None:
            return delta
        change = np.einsum("ij,ij->i", dJ, delta[batch.rows])
        # Every tetrahedron has at most one vertex in the batch, so this
        # determinant prediction is exact along each proposed displacement.
        bound = np.minimum(J, self.min_j)
        limited = change < bound - J
        fractions = 0.9 * (J[limited] - bound[limited]) / -change[limited]
        scale = np.ones(len(batch.vertices))
        np.minimum.at(scale, batch.rows[limited], fractions)
        return delta * scale[:, None]

    @staticmethod
    def _validate_step(dt, iterations):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and strictly positive")
        if not isinstance(iterations, (int, np.integer)) or iterations < 1:
            raise ValueError("iterations must be a positive integer")

    def step(
        self,
        positions: Array,
        velocities: Array,
        dt: float,
        *,
        iterations: int = 10,
        gravity=(0.0, -9.81, 0.0),
        external_forces: Optional[Array] = None,
        collision: Optional[CollisionCallback] = None,
        contact_batch: Optional[ContactBatchCallback] = None,
        device_contact: Optional[Callable] = None,
    ) -> tuple[Array, Array]:
        """Advance one step and return (positions, velocities) as new arrays.

        collision(i, x, x_previous, dt) supplies (energy_gradient, Hessian).
        contact_batch(x, vertices, accumulator, x_previous, dt) adds forces
        and energy Hessians through accumulator.add_force_hessian().
        With backend="cuda", step returns CuPy arrays. The optional
        device_contact(x, vertices, x_previous, dt) returns device arrays of
        contact forces and energy Hessians for an entire batch.
        The shared position snapshots are read-only during each color pass.
        """
        self._validate_step(dt, iterations)
        if self._cuda is not None:
            return self._cuda.step(self, positions, velocities, dt, iterations, gravity,
                                   external_forces, collision, contact_batch, device_contact)
        if device_contact is not None:
            raise ValueError("device_contact requires backend='cuda'")
        shape = (self.vertex_count, 3)
        previous = _finite_array("positions", positions, shape).copy()
        previous.flags.writeable = False
        velocity = _finite_array("velocities", velocities, shape)
        acceleration = _finite_array("gravity", gravity, (3,))
        if external_forces is not None:
            acceleration = acceleration + _finite_array("external_forces", external_forces, shape) / self._masses[:, None]
        predicted = previous + dt * velocity + dt**2 * acceleration
        inertia = self._masses / dt**2

        previous_F = self._deformation(previous)
        x = predicted.copy()
        x[self._fixed] = previous[self._fixed]
        F = self._deformation(x)
        if self.min_j is not None:
            lower_bound = np.minimum(np.linalg.det(previous_F), self.min_j)
            if np.any(np.linalg.det(F) < lower_bound):
                x, F = previous.copy(), previous_F.copy()
        snapshot = x.view()
        snapshot.flags.writeable = False
        prepare = getattr(contact_batch, "prepare_step", None)
        if prepare is not None:
            prepare(snapshot, previous)
        damping = self._damping_blocks(previous_F, dt)
        if self.damping:
            previous_cofactor = _cofactor(previous_F)

        for _ in range(iterations):
            for batch in self._batches:
                vertices = batch.vertices
                local_inertia = inertia[vertices]
                local_damping = damping[vertices]
                gradient = local_inertia[:, None] * (x[vertices] - predicted[vertices])
                hessian = local_inertia[:, None, None] * IDENTITY + local_damping
                local_F = F[batch.elements]
                scale = self._scales(batch)
                elastic_g, elastic_h, J, dJ = self.material.vertex_terms(
                    local_F, batch.shape_gradients, self._volumes[batch.elements], scale
                )
                if self.damping:
                    # Rayleigh stiffness damping uses the element deformation increment.
                    # Its PSD approximation preserves rigid translations and matches
                    # the diagonal stiffness blocks used in the local Hessian.
                    cofactor = previous_cofactor[batch.elements]
                    delta_F = local_F - previous_F[batch.elements]
                    delta_J = np.sum(cofactor * delta_F, axis=(1, 2))
                    mu, lam = self.material.coefficients(scale)
                    damping_stress = (mu[..., None, None] * delta_F
                                      + (lam * delta_J)[:, None, None] * cofactor)
                    damping_g = np.einsum("nij,nj->ni", damping_stress, batch.shape_gradients)
                    elastic_g += (self.damping / dt) * self._volumes[batch.elements, None] * damping_g
                np.add.at(gradient, batch.rows, elastic_g)
                np.add.at(hessian, batch.rows, elastic_h)
                _add_cpu_contacts(vertices, snapshot, previous, dt, gradient, hessian,
                                  collision, contact_batch)

                delta = self._solve_local(gradient, hessian)
                delta = self._limit_inversion(delta, batch, J, dJ)
                x[vertices] += delta
                F[batch.elements] += delta[batch.rows, :, None] * batch.shape_gradients[:, None, :]

        new_velocity = (x - previous) / dt
        if not (np.isfinite(x).all() and np.isfinite(new_velocity).all()):
            raise FloatingPointError("VBD step produced a non-finite state")
        return x, new_velocity
