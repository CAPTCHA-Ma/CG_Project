"""Sorted GPU hash buckets. Only allocation sizes cross the device boundary."""

import numpy as np
import cupy as cp


_SEARCH = cp.RawKernel(r"""
extern "C" __global__ void search(
    int n, const double* x, const double* radii, const long long* owners,
    const int* vertices, const long long* cells, const int* order,
    const int* bounds, int mask, double width, double max_r, double margin,
    int capacity, unsigned long long* count, int2* pairs)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int reach = max(1, (int)ceil((radii[i] + max_r + margin) / width));
    for (int a = -reach; a <= reach; ++a)
    for (int b = -reach; b <= reach; ++b)
    for (int c = -reach; c <= reach; ++c) {
        long long u = cells[3*i]+a, v = cells[3*i+1]+b, w = cells[3*i+2]+c;
        unsigned key = ((unsigned)u*73856093u ^ (unsigned)v*19349663u ^
                        (unsigned)w*83492791u) & mask;
        for (int k = bounds[key]; k < bounds[key+1]; ++k) {
            int j = order[k];
            if (j <= i || owners[i] == owners[j] || vertices[i] == vertices[j]) continue;
            // Hash collisions must neither duplicate nor omit a pair.
            if (cells[3*j] != u || cells[3*j+1] != v || cells[3*j+2] != w) continue;
            double dx = x[3*i]-x[3*j], dy = x[3*i+1]-x[3*j+1], dz = x[3*i+2]-x[3*j+2];
            if (sqrt(dx*dx + dy*dy + dz*dz) <= radii[i]+radii[j]+margin) {
                auto slot = atomicAdd(count, 1ULL);
                if (slot < capacity) pairs[slot] = make_int2(i, j);
            }
        }
    }
}
""", "search")


class DeviceGrid:
    """Reuse static proxy metadata and grow the output on overflow."""

    def __init__(self, data, cell_size=None, margin=0.):
        radii = data.effective_radii()
        self.max_r = float(radii.max(initial=0))
        self.width = max(2*self.max_r + margin, 1e-6) if cell_size is None else float(cell_size)
        if not np.isfinite(self.width) or self.width <= 0 or not np.isfinite(margin) or margin < 0:
            raise ValueError("expected positive cell size and nonnegative finite margin")
        self.margin = float(margin)
        self.vertices = cp.asarray(data.vertex_indices, dtype=cp.int32)
        self.owners = cp.asarray(data.object_ids)
        self.radii = cp.asarray(radii)
        self.buffer = cp.empty((max(1, data.n_proxies), 2), dtype=cp.int32)
        self.count = cp.empty(1, dtype=cp.uint64)

    def pairs(self, positions):
        """Input is in proxy order. Output is a view valid until the next search."""
        n = len(self.vertices)
        if positions.shape != (n, 3):
            raise ValueError("expected one 3D position per proxy")
        self.readbacks = 0
        if n < 2:
            return self.buffer[:0]
        x = cp.ascontiguousarray(positions, dtype=cp.float64)
        cells = cp.floor(x / self.width).astype(cp.int64)
        mask = (1 << n.bit_length()) - 1
        u, v, w = cells.T
        keys = ((u*73856093 ^ v*19349663 ^ w*83492791) & mask).astype(cp.int32)
        order = cp.argsort(keys).astype(cp.int32)
        bounds = cp.searchsorted(keys[order], cp.arange(mask+2, dtype=cp.int32)).astype(cp.int32)
        while True:
            self.count.fill(0)
            _SEARCH(((n+127)//128,), (128,), (
                np.int32(n), x, self.radii, self.owners, self.vertices, cells, order,
                bounds, np.int32(mask), self.width, self.max_r, self.margin,
                np.int32(len(self.buffer)), self.count, self.buffer))
            size = int(self.count.get()[0])
            self.readbacks += 1
            if size > np.iinfo(np.int32).max // 2:
                raise OverflowError("bidirectional contacts exceed int32 CSR capacity")
            if size <= len(self.buffer):
                return self.buffer[:size]
            self.buffer = cp.empty((max(size, 2*len(self.buffer)), 2), dtype=cp.int32)


def device_csr(pairs, vertices, n_vertices, *, measure_degree=True):
    """Expand unordered pairs into two directed rows, grouped by physical vertex."""
    both = cp.concatenate((pairs, pairs[:, ::-1]))
    rows = vertices[both[:, 0]]
    order = cp.argsort(rows)
    indptr = cp.searchsorted(rows[order], cp.arange(n_vertices+1, dtype=cp.int32)).astype(cp.int32)
    return dict(indptr=indptr, self_proxy=both[order, 0], other_proxy=both[order, 1],
                max_deg=int(cp.diff(indptr).max().get()) if measure_degree and len(pairs) else 0)
