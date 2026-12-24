"""Shared predicted sphere snapshot for independently solved CUDA bodies."""

import cupy as cp
import numpy as np

from src.collision.sphere_contacts import SphereProxyData, make_sphere_device_contact
from .physics import PROXY_INSET, PROXY_RADIUS


class DeviceScene:
    def __init__(self, solids, model, friction, eps):
        self.solids = tuple(solids)
        self.settings = (model, friction, eps)
        self.starts = np.cumsum([0] + [len(s.x) for s in solids[:-1]]).tolist()
        self.legacy = model == "legacy"
        self.geometry = []
        vertices, owners, local, radii, weights = [], [], [], [], []
        for i, (base, s) in enumerate(zip(self.starts, solids)):
            p = s.proxies
            r = np.full(len(s.surface), PROXY_RADIUS*s.radius) if self.legacy else p.radius
            valid = np.flatnonzero((r > 0) & (p.weight > 0))
            vertices.append(base + s.host_surface[valid])
            owners.append(np.full(len(valid), i))
            local.append(valid)
            radii.append(r[valid])
            weights.append(np.ones(len(valid)) if self.legacy else p.weight[valid])
            self.geometry.append((cp.asarray(p.faces), cp.asarray(p.inset[:, None]),
                                  cp.asarray(p.rest_normals)))
        data = SphereProxyData(np.concatenate(vertices), np.concatenate(owners),
                               np.concatenate(local), np.concatenate(radii),
                               np.zeros(sum(map(len, radii))), np.concatenate(weights),
                               geometric_weights=True)
        self.contact = make_sphere_device_contact(data, k_normal=650., friction_mu=friction, eps_u=eps)

    def offset(self, points, geometry):
        if self.legacy:
            return PROXY_INSET * (points.mean(axis=0) - points)
        faces, inset, fallback = geometry
        a, b, c = points[faces].transpose(1, 0, 2)
        cross = cp.cross(b-a, c-a)
        normals = cp.zeros_like(points)
        cp.add.at(normals, faces.ravel(), cp.repeat(cross, 3, axis=0))
        length = cp.linalg.norm(normals, axis=1, keepdims=True)
        return -inset * cp.where(length > 0, normals / cp.where(length > 0, length, 1), fallback)

    def prepare(self, dt, gravity, grab, forces, counts, metrics):
        offsets, old, predicted = [], [], []
        for solid, geometry in zip(self.solids, self.geometry):
            x = solid.x.astype(cp.float64, copy=False)
            points = x + dt*solid.v.astype(cp.float64, copy=False) + dt**2*gravity.astype(cp.float64)
            if grab and grab.body is solid:
                points += dt**2 * forces / solid.masses[:, None]
            shift = cp.zeros_like(x)
            shift[solid.surface] = self.offset(points[solid.surface], geometry)
            offsets.append(shift)
            old.append(x + shift)
            predicted.append(points + shift)
        previous, points = cp.vstack(old), cp.vstack(predicted)
        contact = self.contact
        contact.active_counts = counts
        contact.prepare_step(points, previous)
        if metrics is not None:
            metrics.candidate_pairs += 2 * contact.pair_count
            metrics.read(8, contact.count_reads)
            if contact.pair_count:
                metrics.read(4)  # maximum CSR row length
        if not contact.pair_count:
            return [None] * len(self.solids)

        def bind(base, shift):
            def callback(x, batch, unused_previous, dt):
                indices = batch + base
                points[indices] = x[batch] + shift[batch]
                return contact(points, indices, previous, dt)
            return callback

        return [bind(base, shift) for base, shift in zip(self.starts, offsets)]
