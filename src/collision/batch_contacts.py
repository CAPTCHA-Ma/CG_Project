"""Viewer-specific CUDA ground and sphere contact reduction on a frozen proxy snapshot."""

from pathlib import Path

import cupy as cp
import numpy as np

from .spatial_hash_gpu import DeviceGrid, device_csr


class BatchContacts:
    """Output is scratch space valid until the next color on this stream."""

    def __init__(self, data, shift, capacity, *, stiffness, friction, eps, ground):
        if not data.geometric_weights:
            raise ValueError("batched viewer uses geometric proxy weights")
        if (shift.dtype != cp.float64 or shift.shape != (len(shift), 3)
                or not shift.flags.c_contiguous or data.vertex_indices.max(initial=-1) >= len(shift)):
            raise ValueError("expected contiguous float64 offsets for every global vertex")
        self.grid = DeviceGrid(data)
        self.weights = cp.asarray(data.weights)
        self.shift = shift
        self.params = (np.float64(stiffness), np.float64(friction), np.float64(max(eps, 1e-12)),
                       *map(np.float32, ground))
        self.force = cp.empty((capacity, 3), dtype=cp.float32)
        self.hessian = cp.empty((capacity, 3, 3), dtype=cp.float32)
        self.hits = cp.empty(capacity, dtype=cp.int64)
        code = Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
        self.kernel = cp.RawKernel(code, "contacts")
        self.active_counts = None

    def prepare(self, points, previous):
        if (points.shape != self.shift.shape or previous.shape != self.shift.shape
                or points.dtype != cp.float64 or previous.dtype != cp.float64
                or not previous.flags.c_contiguous):
            raise ValueError("expected float64 proxy snapshots matching global vertices")
        self.previous = previous
        self.predicted = points[self.grid.vertices]
        pairs = self.grid.pairs(self.predicted)
        self.pair_count = len(pairs)
        self.count_reads = self.grid.readbacks
        self.csr = device_csr(pairs, self.grid.vertices, len(points), measure_degree=False)

    def __call__(self, x, batch, previous, dt):
        n = len(batch)
        if (x.dtype != cp.float32 or previous.dtype != cp.float32 or batch.dtype != cp.int32
                or x.shape != self.shift.shape or previous.shape != x.shape or batch.ndim != 1
                or not all(a.flags.c_contiguous for a in (x, previous, batch))):
            raise TypeError("viewer contact kernel requires float32 state and int32 indices")
        if n > len(self.force):
            raise ValueError("contact batch exceeds scratch capacity")
        if n:
            self.kernel(((n + 127) // 128,), (128,), (
                np.int32(n), batch, x, previous, self.shift, self.previous, self.predicted,
                self.csr["indptr"], self.csr["self_proxy"], self.csr["other_proxy"],
                self.grid.vertices, self.grid.radii, self.weights, np.float64(dt),
                *self.params, self.force, self.hessian,
                self.hits if self.active_counts is not None else np.uint64(0)))
            if self.active_counts is not None and self.pair_count:
                self.active_counts.append(self.hits[:n].sum())
        return self.force[:n], self.hessian[:n]
