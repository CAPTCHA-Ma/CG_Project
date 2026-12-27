"""Launch CUDA kernels in color order while keeping the simulation state on device."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .vbd_solver import _add_cpu_contacts


@dataclass(frozen=True)
class _DeviceBatch:
    host_vertices: np.ndarray
    vertices: object
    offsets: object
    elements: object
    gradients: object


class CudaSolver:
    def __init__(self, solver, precision, *, batched=False):
        if precision not in ("float32", "float64"):
            raise ValueError("cuda_dtype must be 'float32' or 'float64'")
        try:
            import cupy as cp
        except ImportError as exc:
            raise RuntimeError("CUDA requires: python -m pip install -r requirements-cuda.txt") from exc
        try:
            if cp.cuda.runtime.getDeviceCount() == 0:
                raise RuntimeError("backend='cuda' requires a visible NVIDIA GPU")
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise RuntimeError("CUDA initialization failed; check the NVIDIA driver and runtime") from exc

        self.cp = cp
        self.device = cp.cuda.Device()
        self.real = np.dtype(precision).type
        self.batched = batched
        if batched:
            self._vertex_owner = cp.asarray(solver.vertex_owner)
            self._tet_owner = cp.asarray(solver.tet_owner)
            self._materials = None
            self._work = cp.empty((3, len(solver._tets), 3, 3), dtype=self.real)
            self._restore = cp.empty(len(solver.solvers), dtype=cp.int32)
        code = Path(__file__).with_name("vbd_kernels.cu").read_text(encoding="utf-8")
        options = ["--std=c++11", f"-DVBD_MIN_NORMAL={np.finfo(self.real).tiny:.17e}"]
        if precision == "float64":
            options.append("-DVBD_DOUBLE")
        self._module = cp.RawModule(code=code, options=tuple(options))
        self._initialize = self._module.get_function("initialize_tets")
        self._relax = self._module.get_function("relax_color")

        self._tets = cp.asarray(solver._tets, dtype=cp.int32)
        self._dm_inv = cp.asarray(solver._shape_gradients[:, 1:], dtype=self.real, order="C")
        self._volumes = cp.asarray(solver._volumes, dtype=self.real)
        self._material_scale = (np.uint64(0) if solver._material_scale is None else
                                cp.asarray(solver._material_scale, dtype=self.real, order="C"))
        self._masses = cp.asarray(solver._masses, dtype=self.real)
        self._fixed = cp.asarray(solver._fixed[:, None])
        self._batches = [self._upload_batch(batch) for batch in solver._batches]
        self._empty = cp.empty(1, dtype=self.real)

    def _upload_batch(self, batch):
        cp = self.cp
        # A thread owns one vertex and reads its compact incident-element list.
        order = np.argsort(batch.rows, kind="stable")
        counts = np.bincount(batch.rows, minlength=len(batch.vertices))
        offsets = np.concatenate(([0], counts.cumsum()))
        return _DeviceBatch(batch.vertices, cp.asarray(batch.vertices, dtype=cp.int32),
                            cp.asarray(offsets, dtype=cp.int32),
                            cp.asarray(batch.elements[order], dtype=cp.int32),
                            cp.asarray(batch.shape_gradients[order], dtype=self.real))

    def _array(self, name, values, shape):
        cp = self.cp
        if isinstance(values, cp.ndarray) and values.device.id != self.device.id:
            raise ValueError(f"{name} must be on GPU {self.device.id}")
        result = cp.asarray(values, dtype=self.real, order="C")
        if result.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        return result

    @staticmethod
    def _launch(kernel, size, *args):
        threads = 128
        kernel(((size + threads - 1) // threads,), (threads,), (np.int32(size), *args))

    def step(self, solver, positions, velocities, dt, iterations, gravity,
             external_forces, collision, contact_batch, device_contact):
        with self.device:
            return self._step(solver, positions, velocities, dt, iterations, gravity,
                              external_forces, collision, contact_batch, device_contact)

    def _step(self, solver, positions, velocities, dt, iterations, gravity,
              external_forces, collision, contact_batch, device_contact):
        cp, real = self.cp, self.real
        shape = (solver.vertex_count, 3)
        previous = self._array("positions", positions, shape)
        speed = self._array("velocities", velocities, shape)
        acceleration = self._array("gravity", gravity, (3,))
        if external_forces is not None:
            acceleration = acceleration + self._array("external_forces", external_forces, shape) / self._masses[:, None]
        predicted = previous + real(dt) * speed + real(dt**2) * acceleration
        x = cp.where(self._fixed, previous, predicted)
        tet_count = len(self._tets)
        if self.batched:
            previous_f, previous_cof, f = self._work
            restore = self._restore
            restore.fill(0)
        else:
            previous_f = cp.empty((tet_count, 3, 3), dtype=real)
            previous_cof = cp.empty_like(previous_f)
            f = cp.empty_like(previous_f)
            restore = cp.zeros(1, dtype=cp.int32)
        min_j = real(solver.min_j or 0)
        self._launch(self._initialize, tet_count, self._tets, self._dm_inv, previous,
                     x, min_j, previous_f, previous_cof, f, restore,
                     self._tet_owner if self.batched else np.uint64(0))
        if min_j > 0:
            # The validity decision stays on the GPU, including the restore.
            if self.batched:
                mask = restore.astype(cp.bool_)
                cp.copyto(x, previous, where=mask[self._vertex_owner, None])
                cp.copyto(f, previous_f, where=mask[self._tet_owner, None, None])
            else:
                x = cp.where(restore, previous, x)
                f = cp.where(restore, previous_f, f)

        # A caller may reuse the same positions buffer across physical steps.
        prepare = getattr(device_contact, "prepare_step", None)
        if prepare is not None:
            prepare(x, previous)

        host_contacts = collision is not None or contact_batch is not None
        if host_contacts:
            previous_host = cp.asnumpy(previous)
            previous_host.flags.writeable = False
        has_contact = np.int32(host_contacts or device_contact is not None)
        if self.batched:
            materials = tuple(s.material for s in solver.solvers)
            if materials != self._materials:
                self._params = cp.asarray([(m.mu, m.lambda_) for m in materials], dtype=real)
                self._materials = materials
            params = (self._vertex_owner, self._params)
            material = materials[0]
        else:
            params = (np.uint64(0), np.uint64(0))
            material = solver.material
        scalars = (real(1 / dt**2), real(material.mu), real(material.lambda_),
                   real(solver.damping / dt), min_j, real(solver.spd_relative_floor))
        for _ in range(iterations):
            for batch in self._batches:
                count = len(batch.host_vertices)
                force = self._empty
                hessian = self._empty
                if host_contacts:
                    snapshot = cp.asnumpy(x)
                    snapshot.flags.writeable = False
                    host_gradient = np.zeros((count, 3))
                    host_hessian = np.zeros((count, 3, 3))
                    _add_cpu_contacts(batch.host_vertices, snapshot, previous_host, dt, host_gradient,
                                      host_hessian, collision, contact_batch)
                    force = cp.asarray(-host_gradient, dtype=real)
                    hessian = cp.asarray(host_hessian, dtype=real)
                if device_contact is not None:
                    contact_force, contact_hessian = device_contact(x, batch.vertices, previous, dt)
                    if not (isinstance(contact_force, cp.ndarray) and isinstance(contact_hessian, cp.ndarray)):
                        raise TypeError("device_contact must return two CuPy arrays")
                    contact_force = self._array("device contact force", contact_force, (count, 3))
                    contact_hessian = self._array("device contact Hessian", contact_hessian, (count, 3, 3))
                    force = force + contact_force if host_contacts else contact_force
                    hessian = hessian + contact_hessian if host_contacts else contact_hessian
                self._launch(self._relax, count, batch.vertices, batch.offsets, batch.elements,
                             batch.gradients, self._volumes, self._masses, predicted, previous_f,
                             previous_cof, force, hessian, has_contact, *scalars, x, f, *params,
                             self._material_scale)

        velocity = (x - previous) / real(dt)
        valid_inputs = (cp.isfinite(predicted).all() & cp.isfinite(speed).all())
        valid_outputs = (cp.isfinite(x).all() & cp.isfinite(velocity).all())
        if not bool(valid_inputs & valid_outputs):
            raise FloatingPointError("CUDA VBD step received or produced a non-finite state")
        return x, velocity
