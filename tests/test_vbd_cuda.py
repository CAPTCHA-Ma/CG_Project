import unittest

import numpy as np

from src.solver import VBD_Solver

try:
    import cupy as cp
except ImportError:
    cp = None


def _cuda_available():
    if cp is None:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except cp.cuda.runtime.CUDARuntimeError:
        return False


REST = np.array([[0., 0., 0.], [1.2, 0.1, 0.], [0.2, 1., 0.1], [0., 0.3, 0.8],
                 [0.1, 0.2, -1.]])
TETS = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
CONFIG = dict(mu=100., lambda_=600., density=10., damping=0.01,
              fixed_vertices=[0], color_groups=[[0], [1], [2], [3, 4]])


@unittest.skipUnless(_cuda_available(), "CuPy with an NVIDIA CUDA device is required")
class CudaSolverTests(unittest.TestCase):
    def test_cuda_matches_cpu_for_colored_elastic_steps(self):
        cpu = VBD_Solver(REST, TETS, **CONFIG)
        start = REST.copy()
        start[1, 0] += 0.08
        start[3, 2] += 0.25
        velocity = np.zeros_like(start)
        force = np.zeros_like(start)
        force[4] = [-0.7, 0.4, 0.8]
        for precision, position_tol, velocity_tol in (("float32", 5e-6, 5e-5),
                                                       ("float64", 1e-12, 1e-11)):
            with self.subTest(precision=precision):
                gpu = VBD_Solver(REST, TETS, backend="cuda", cuda_dtype=precision, **CONFIG)
                cpu_x, cpu_v = start, velocity
                gpu_x, gpu_v = cp.asarray(start), cp.asarray(velocity)
                device_force = cp.asarray(force, dtype=precision)
                for _ in range(12):
                    cpu_x, cpu_v = cpu.step(cpu_x, cpu_v, 0.01, iterations=5, external_forces=force)
                    gpu_x, gpu_v = gpu.step(gpu_x, gpu_v, 0.01, iterations=5, external_forces=device_force)
                self.assertIsInstance(gpu_x, cp.ndarray)
                self.assertEqual(gpu_x.dtype, np.dtype(precision))
                np.testing.assert_allclose(cp.asnumpy(gpu_x), cpu_x, atol=position_tol, rtol=0)
                np.testing.assert_allclose(cp.asnumpy(gpu_v), cpu_v, atol=velocity_tol, rtol=0)
                np.testing.assert_array_equal(cp.asnumpy(gpu_x)[0], REST[0])
                self.assertAlmostEqual(gpu.elastic_energy(gpu_x), cpu.elastic_energy(cpu_x),
                                       delta=100 * position_tol)

    def test_gpu_inversion_limiter_and_initialization(self):
        rest = np.vstack((np.zeros(3), np.eye(3)))
        v = np.zeros_like(rest)
        v[3, 2] = -30.
        kwargs = dict(mu=1., lambda_=2., fixed_vertices=[0, 1, 2], backend="cuda")
        guarded = VBD_Solver(rest, TETS[:1], min_j=0.01, **kwargs)
        unguarded = VBD_Solver(rest, TETS[:1], min_j=None, **kwargs)
        opts = dict(iterations=2, gravity=(0., 0., 0.))
        safe, _ = guarded.step(rest, v, 0.1, **opts)
        unsafe, _ = unguarded.step(rest, v, 0.1, **opts)
        self.assertGreaterEqual(float(safe[3, 2]), 0.01)
        self.assertLess(float(unsafe[3, 2]), 0.)

    def test_device_and_existing_cpu_contacts_match(self):
        opts = dict(CONFIG, fixed_vertices=())
        cpu = VBD_Solver(REST, TETS, **opts)
        gpu = VBD_Solver(REST, TETS, backend="cuda", cuda_dtype="float64", **opts)
        position = REST - [0., 0.06, 0.]
        speed = np.zeros_like(position)

        def host_contact(x, vertices, accumulator, previous, dt):
            for i in vertices:
                if x[i, 1] < 0:
                    accumulator.add_force_hessian(i, [0., -4000 * x[i, 1], 0.],
                                                  np.diag([0., 4000., 0.]))

        def cuda_contact(x, vertices, previous, dt):
            y = x[vertices, 1]
            force = cp.zeros((len(vertices), 3), dtype=x.dtype)
            hessian = cp.zeros((len(vertices), 3, 3), dtype=x.dtype)
            force[:, 1] = cp.maximum(-4000 * y, 0)
            hessian[:, 1, 1] = 4000 * (y < 0)
            return force, hessian

        cpu_x, cpu_v = cpu.step(position, speed, 0.01, contact_batch=host_contact)
        for callback in ({"contact_batch": host_contact}, {"device_contact": cuda_contact}):
            cuda_x, cuda_v = gpu.step(position, speed, 0.01, **callback)
            np.testing.assert_allclose(cp.asnumpy(cuda_x), cpu_x, rtol=0, atol=1e-12)
            np.testing.assert_allclose(cp.asnumpy(cuda_v), cpu_v, rtol=0, atol=1e-11)
        self.assertGreater(cpu_x[0, 1], position[0, 1])

    def test_indefinite_contact_gets_spd_repair(self):
        rest = np.vstack((np.zeros(3), np.eye(3)))
        opts = dict(mu=1., lambda_=2., fixed_vertices=[0, 1, 2],
                    spd_relative_floor=0.1, min_j=None)
        cpu = VBD_Solver(rest, TETS[:1], **opts)
        gpu = VBD_Solver(rest, TETS[:1], backend="cuda", cuda_dtype="float64", **opts)
        force = np.array([0.05, 0.03, 0.1])
        hessian = np.array([[0., 2., 0.4], [2., 0., 1.], [0.6, 1., -10.]])

        def contact(i, x, previous, dt):
            return -force, hessian

        step_args = dict(iterations=1, gravity=(0., 0., 0.), collision=contact)
        cpu_x, _ = cpu.step(rest, np.zeros_like(rest), 1., **step_args)
        gpu_x, _ = gpu.step(rest, np.zeros_like(rest), 1., **step_args)
        np.testing.assert_allclose(cp.asnumpy(gpu_x), cpu_x, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
