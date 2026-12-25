"""Shared predicted sphere snapshot for independent or batched CUDA bodies."""

from time import perf_counter_ns

import cupy as cp
import numpy as np

from src.collision.sphere_contacts import SphereProxyData, make_sphere_device_contact
from src.solver.batched import BatchedCudaSolver
from .physics import (GROUND_EPS, GROUND_K, GROUND_MU, MATERIALS, PROXY_INSET,
                      PROXY_RADIUS, device_contacts)


class DeviceScene:
    def __init__(self, solids, model, friction, eps, mode="reference"):
        self.solids = tuple(solids)
        self.settings = (model, friction, eps, mode)
        self.batch = None
        if mode != "reference":
            self.batch = BatchedCudaSolver(s.solver for s in solids)
            self.shift = cp.zeros((self.batch.vertex_count, 3), dtype=cp.float64)
            self.starts = self.batch.starts[:-1]
            self.previous = cp.empty_like(self.shift)
            self.predicted = cp.empty_like(self.shift)
        else:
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
        self.fused = mode == "fused"
        if self.fused:
            from src.collision.batch_contacts import BatchContacts

            capacity = max((len(b.vertices) for b in self.batch._batches), default=0)
            self.contact = BatchContacts(data, self.shift, capacity, stiffness=650.,
                                         friction=friction, eps=eps,
                                         ground=(GROUND_K, GROUND_MU, GROUND_EPS))
        else:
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
        acceleration = gravity.astype(cp.float64, copy=False)
        for solid, geometry, base in zip(self.solids, self.geometry, self.starts):
            x = solid.x.astype(cp.float64, copy=False)
            points = x + dt*solid.v.astype(cp.float64, copy=False) + dt**2*acceleration
            if grab and grab.body is solid:
                points += dt**2 * forces / solid.masses[:, None]
            if solid.fixed_mask is not None:
                points = cp.where(solid.fixed_mask, x, points)
            if self.batch:
                body = slice(base, base + len(x))
                shift = self.shift[body]
            else:
                shift = cp.zeros_like(x)
            shift[solid.surface] = self.offset(points[solid.surface], geometry)
            if self.batch:
                cp.add(x, shift, out=self.previous[body])
                cp.add(points, shift, out=self.predicted[body])
            else:
                offsets.append(shift)
                old.append(x + shift)
                predicted.append(points + shift)
        if self.batch:
            previous, points = self.previous, self.predicted
        else:
            previous, points = cp.vstack(old), cp.vstack(predicted)
        contact = self.contact
        contact.active_counts = counts
        if self.fused:
            contact.prepare(points, previous)
        else:
            contact.prepare_step(points, previous)
        if metrics is not None:
            metrics.candidate_pairs += 2 * contact.pair_count
            metrics.read(8, contact.count_reads)
            if contact.pair_count and not self.fused:
                metrics.read(4)  # maximum CSR row length
        if self.fused:
            return [contact]
        if not contact.pair_count:
            return [None] * (1 if self.batch else len(self.solids))

        def bind(base, shift):
            def callback(x, batch, unused_previous, dt):
                indices = batch + base if base else batch
                points[indices] = x[batch] + shift[batch]
                return contact(points, indices, previous, dt)
            return callback

        if self.batch:
            return [bind(0, self.shift)]
        return [bind(base, shift) for base, shift in zip(self.starts, offsets)]

    def advance(self, scene, gravity, grab, forces, sphere, metrics, events,
                dt, iterations, sync_display):
        """Solve a single global system and restore per-body views, including hidden solids."""
        if metrics is not None:
            start = perf_counter_ns()
        external = None
        if grab is not None:
            external = cp.zeros((self.batch.vertex_count, 3), dtype=forces.dtype)
            base = self.starts[self.solids.index(grab.body)]
            external[base:base + len(forces)] = forces
        for solid in self.solids:
            solid.solver.material = MATERIALS[solid.stiffness]
        ground_counts = [] if metrics is not None else None
        contact = device_contacts(None if self.fused else scene.device_ground, sphere,
                                  scene.device_obstacle, ground_counts, events)
        x, v = self.batch.step(cp.vstack([s.x for s in self.solids]),
                               cp.vstack([s.v for s in self.solids]), dt,
                               iterations=iterations, gravity=gravity,
                               external_forces=external, device_contact=contact)
        if metrics is not None:
            metrics.solver_ns += perf_counter_ns() - start
            metrics.read(1)
            if ground_counts:
                total = cp.stack(ground_counts).sum().get()
                metrics.read(total.nbytes)
                metrics.ground_contacts += int(total)
        for solid, base in zip(self.solids, self.starts):
            end = base + len(solid.x)
            solid.finish_step(x[base:end], v[base:end], metrics, sync_display)
