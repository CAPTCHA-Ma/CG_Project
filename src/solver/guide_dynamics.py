"""One-way guide dynamics on a uniform batch of animated Z-up triangle meshes."""

import numpy as np

from src.collision.sdf_gpu import trilinear_sdf_batch
from src.collision.sphere_contacts import SphereProxyData


def attachments(points, faces, count):
    """Intersect Fibonacci directions with the rest surface, retaining barycentric roots."""
    if count == len(points):
        # One guide per mesh vertex makes face interpolation exact at the roots.
        return np.repeat(np.arange(count)[:, None], 3, axis=1), np.full((count, 3), 1/3, "f")
    centered = np.asarray(points, dtype=float) - np.mean(points, axis=0)
    i = np.arange(count)
    z = 1 - (2*i + 1)/count
    angle = i*np.pi*(3 - np.sqrt(5))
    r = np.sqrt(1-z*z)
    directions = np.stack([r*np.cos(angle), r*np.sin(angle), z], axis=1)
    weights = directions @ np.linalg.inv(centered[faces])
    hit = weights.min(axis=2).argmax(axis=0)
    w = weights[hit, i]
    if np.any(w < -1e-5):
        raise ValueError("Expected closed star-shaped rest surface")
    return faces[hit], (w/w.sum(axis=1, keepdims=True)).astype("f")


def unit(xp, x):
    return x / xp.maximum(xp.linalg.norm(x, axis=-1, keepdims=True), 1e-7)


def project(xp, x, point, normal):
    """Project free nodes outside local contact planes."""
    depth = xp.maximum(((point-x)*normal).sum(axis=-1, keepdims=True), 0)
    x += depth * normal


def feasible_plane(xp, rest, point, normal):
    # The MDD roots are kinematic: a local plane cannot push them back.
    # Reject back-facing contacts and relax infeasible planes at buried roots.
    root = rest[:, :1]
    normal = normal * (((rest[:, -1:] - root)*normal).sum(axis=2, keepdims=True) < 0)
    gap = ((root-point)*normal).sum(axis=2, keepdims=True)
    return point - xp.maximum(.008-gap, 0)*normal, normal


def finish_lengths(xp, x, rest):
    # One forward pass gives pinned, inextensible segments after contact.
    for j in range(1, x.shape[1]):
        delta = x[:, j]-x[:, j-1]
        initial = rest[:, j]-rest[:, j-1]
        length = xp.linalg.norm(initial, axis=1, keepdims=True)
        direction = xp.where(xp.linalg.norm(delta, axis=1, keepdims=True) < 1e-7,
                             initial, delta)
        x[:, j] = x[:, j-1] + length*unit(xp, direction)


def integrate(xp, x, previous, rest, planes, iterations):
    # Verlet in the translating root frame. The spring also restores orientation.
    shift = rest[:, :1] - x[:, :1]
    velocity = (x-previous) - (x[:, :1]-previous[:, :1])
    predicted = x + shift + .68*velocity
    predicted += .16*(rest-predicted)
    predicted[:, 0] = rest[:, 0]
    lengths = xp.linalg.norm(rest[:, 1:]-rest[:, :-1], axis=2, keepdims=True)
    for _ in range(iterations):
        # Local bending energy and alternating disjoint length constraints.
        predicted[:, 1:-1] += .18*(predicted[:, :-2]+predicted[:, 2:]-2*predicted[:, 1:-1])
        for parity in (0, 1):
            a = predicted[:, parity:-1:2]
            b = predicted[:, parity+1::2]
            delta = b-a
            fix = .5*(delta - lengths[:, parity::2]*unit(xp, delta))
            if parity == 0:
                fix[:, 0] *= 2
            a += fix
            b -= fix
            predicted[:, 0] = rest[:, 0]
        for point, normal in planes:
            project(xp, predicted[:, 1:], point, normal)
    return predicted


class Guides:
    """Fixed roots, damped 5–8 point chains, and a cross-body node hash."""

    def __init__(self, points, faces, count, nodes, archive, iterations=4):
        import cupy as cp
        if count < 1 or not 5 <= nodes <= 8 or iterations < 1:
            raise ValueError("Invalid guide dimensions")
        self.g, self.nodes, self.iterations = count, nodes, iterations
        self.faces = cp.asarray(faces, dtype=cp.int32)
        indices, weights = attachments(points, faces, count)
        self.indices = cp.asarray(indices)
        self.weights = cp.asarray(weights)[None, :, :, None]
        self.t = cp.linspace(0, 1, nodes, dtype=cp.float32)[None, :, None]
        # Simulation (X,Y,Z) -> cache (X,-Z,Y). Reverse the grid's old Z axis.
        data = archive["sdf_data"]
        o = archive["sdf_origin"]
        cell = float(archive["sdf_cell"])
        self.sdf = (cp.asarray([o[0], -o[2]-(data.shape[2]-1)*cell, o[1]], dtype="f"),
                    cell, cp.asarray(data.transpose(0, 2, 1)[:, ::-1].copy(), dtype="f"))
        self.grid = self.x = self.previous = None

    def rest_shape(self, surface):
        import cupy as cp
        a, b, c = surface[:, self.faces].transpose(2, 0, 1, 3)
        normals = cp.zeros_like(surface)
        area = cp.cross(b-a, c-a)
        for j in range(3):
            cp.add.at(normals, (slice(None), self.faces[:, j]), area)
        normals = unit(cp, normals)
        n = unit(cp, (normals[:, self.indices]*self.weights).sum(axis=2)).reshape(-1, 1, 3)
        p = (surface[:, self.indices]*self.weights).sum(axis=2).reshape(-1, 1, 3)
        tangent = unit(cp, cp.cross(n, cp.asarray([.37, .67, .64], dtype="f")))
        rest = p + (.215*self.t-.155)*n + .035*self.t**2*tangent
        return rest, normals

    def contacts(self, surface, normals, rest):
        import cupy as cp
        # A local tangent plane at the nearest vertex of the nearest other
        # body approximates its inset core. Disable it outside the contact band.
        tip = rest[:, -1]
        centers = surface.mean(axis=1)
        rows = cp.arange(len(tip))
        d2 = ((tip[:, None]-centers)**2).sum(axis=2)
        d2[rows, rows//self.g] = cp.inf
        other = d2.argmin(axis=1)
        closest = ((surface[other]-tip[:, None])**2).sum(axis=2).argmin(axis=1)
        p, n = surface[other, closest], normals[other, closest]
        active = (cp.linalg.norm(tip-p, axis=1) < .38) & (other != rows//self.g)
        n *= active[:, None]
        ball = ((p-.13*n)[:, None], n[:, None])
        d, grad = trilinear_sdf_batch(cp, tip, *self.sdf)
        grad = unit(cp, grad)*(d < .28)[:, None]
        wall = ((tip+(.022-d[:, None])*grad)[:, None], grad[:, None])
        return tuple(feasible_plane(cp, rest, *plane) for plane in (ball, wall))

    def step(self, surface, collide=True):
        import cupy as cp
        from src.collision.spatial_hash_gpu import DeviceGrid
        rest, normals = self.rest_shape(surface)
        n = 0 if self.x is None else len(self.x)
        if n > len(rest):
            raise ValueError("Only sequential release is supported")
        if n != len(rest):
            self.x = rest.copy() if not n else cp.concatenate([self.x, rest[n:]])
            self.previous = rest.copy() if not n else cp.concatenate([self.previous, rest[n:]])
            ids = np.arange(len(rest)*(self.nodes-1))
            data = SphereProxyData(ids, ids//(self.g*(self.nodes-1)), ids,
                                   np.full(len(ids), .023), np.zeros(len(ids)), np.ones(len(ids)))
            self.grid = DeviceGrid(data)
        planes = self.contacts(surface, normals, rest) if collide else ()
        x = integrate(cp, self.x, self.previous, rest, planes, self.iterations)
        pairs = 0
        if collide:
            free = cp.ascontiguousarray(x[:, 1:]).reshape(-1, 3)
            hits = self.grid.pairs(free)
            pairs = len(hits)
            if pairs:
                a, b = hits.T
                diff = free[a]-free[b]
                delta = .5*(.046*unit(cp, diff)-diff)
                correction = cp.zeros_like(free)
                cp.add.at(correction, a, delta)
                cp.add.at(correction, b, -delta)
                degree = cp.bincount(hits.ravel(), minlength=len(free))
                free += correction/cp.maximum(degree[:, None], 1)
                x[:, 1:] = free.reshape(x[:, 1:].shape)
                for point, normal in planes:
                    project(cp, x[:, 1:], point, normal)
        finish_lengths(cp, x, rest)
        self.previous, self.x = self.x, x
        return x, rest, pairs
