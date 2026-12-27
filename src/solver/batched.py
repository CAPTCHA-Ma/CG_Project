"""Pack disjoint tetrahedral meshes without changing their local color order."""

import numpy as np

from .vbd_solver import VBD_Solver, _ColorBatch


class BatchLayout:
    """Immutable topology. Index ranges follow the caller's body order."""

    def __init__(self, solvers):
        self.solvers = tuple(solvers)
        if not self.solvers:
            raise ValueError("expected at least one solver")
        first = self.solvers[0]
        self.min_j = first.min_j
        self.damping = first.damping
        self.spd_relative_floor = first.spd_relative_floor
        if any((s.min_j, s.damping, s.spd_relative_floor) !=
               (self.min_j, self.damping, self.spd_relative_floor) for s in self.solvers):
            raise ValueError("batched solvers must share damping, min_j and SPD floor")
        sizes = [s.vertex_count for s in self.solvers]
        counts = [len(s._tets) for s in self.solvers]
        self.starts = np.cumsum([0] + sizes).tolist()
        self.tet_starts = np.cumsum([0] + counts).tolist()
        self.vertex_count = self.starts[-1]
        if max(self.vertex_count * 3, self.tet_starts[-1] * 12) > np.iinfo(np.int32).max:
            raise OverflowError("merged mesh exceeds CUDA int32 indexing")
        ids = np.arange(len(sizes), dtype=np.int32)
        self.vertex_owner = np.repeat(ids, sizes)
        self.tet_owner = np.repeat(ids, counts)
        self._tets = np.concatenate([s._tets + base for s, base in zip(self.solvers, self.starts)])
        self._fixed = np.concatenate([s._fixed for s in self.solvers])
        self._masses = np.concatenate([s._masses for s in self.solvers])
        self._volumes = np.concatenate([s._volumes for s in self.solvers])
        self._material_scale = None
        if any(s._material_scale is not None for s in self.solvers):
            self._material_scale = np.concatenate([
                s._material_scale if s._material_scale is not None else np.ones((len(s._tets), 2))
                for s in self.solvers])
        self._shape_gradients = np.concatenate([s._shape_gradients for s in self.solvers])
        self._batches = list(self._merge_colors())

    def _merge_colors(self):
        # A fully fixed color may be absent on just one mesh.
        by_color = {}
        for i, solver in enumerate(self.solvers):
            for b in solver._batches:
                by_color.setdefault(b.color, []).append((i, b))
        for color, group in sorted(by_color.items()):
            vertices, rows, elements, gradients = [], [], [], []
            offset = 0
            for i, b in group:
                vertices.append(b.vertices + self.starts[i])
                rows.append(b.rows + offset)
                elements.append(b.elements + self.tet_starts[i])
                gradients.append(b.shape_gradients)
                offset += len(b.vertices)
            yield _ColorBatch(np.concatenate(vertices), np.concatenate(rows),
                              np.concatenate(elements), np.concatenate(gradients), color)


class BatchedCudaSolver(BatchLayout):
    """One CUDA sweep for all bodies, with global device contact indices."""

    def __init__(self, solvers):
        from .vbd_cuda import CudaSolver

        super().__init__(solvers)
        first = self.solvers[0]._cuda
        if first is None or any(s._cuda is None or s._cuda.real != first.real or
                                s._cuda.device.id != first.device.id for s in self.solvers):
            raise ValueError("batched solvers need one CUDA device and precision")
        with first.device:
            self._cuda = CudaSolver(self, np.dtype(first.real).name, batched=True)

    def step(self, positions, velocities, dt, *, iterations=10, gravity=(0., -9.81, 0.),
             external_forces=None, device_contact=None):
        VBD_Solver._validate_step(dt, iterations)
        return self._cuda.step(self, positions, velocities, dt, iterations, gravity,
                               external_forces, None, None, device_contact)
