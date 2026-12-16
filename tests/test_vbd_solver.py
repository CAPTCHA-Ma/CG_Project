import io
import unittest

import numpy as np

from src.solver import StableNeoHookean, VBD_Solver


REST = np.array([[0., 0., 0.], [1.2, 0.1, 0.], [0.2, 1., 0.1], [0., 0.3, 0.8]])
TETS = np.array([[0, 1, 2, 3]])
NO_GRAVITY = (0., 0., 0.)


class MaterialTests(unittest.TestCase):
    def test_gradient_and_vertex_hessian_by_central_differences(self):
        Dm = (REST[1:] - REST[0]).T
        inverse = np.linalg.inv(Dm)
        volume = abs(np.linalg.det(Dm)) / 6
        shape_gradients = np.vstack((-inverse.sum(axis=0), inverse))
        material = StableNeoHookean(2.5, 19.)
        epsilon = 1e-5
        states = {
            "rest": np.eye(3),
            "stretched and sheared": np.array([[1.3, 0.4, 0.], [0., 0.8, 0.2], [0., 0., 1.1]]),
            "compressed": np.diag([0.2, 0.8, 0.6]),
            "flattened": np.diag([0., 1., 0.6]),
            "inverted": np.diag([-0.3, 1., 0.8]),
        }
        for state, F in states.items():
            for vertex, shape_gradient in enumerate(shape_gradients):
                with self.subTest(state=state, vertex=vertex):
                    gradient, hessian, _, _ = material.vertex_terms(F, shape_gradient, volume)
                    diff_g = np.zeros(3)
                    diff_h = np.zeros((3, 3))
                    for axis, direction in enumerate(np.eye(3)):
                        perturbation = epsilon * np.outer(direction, shape_gradient)
                        plus, minus = F + perturbation, F - perturbation
                        diff_g[axis] = (material.energy(plus, volume) - material.energy(minus, volume)) / (2 * epsilon)
                        plus_g = material.vertex_terms(plus, shape_gradient, volume)[0]
                        minus_g = material.vertex_terms(minus, shape_gradient, volume)[0]
                        diff_h[:, axis] = (plus_g - minus_g) / (2 * epsilon)
                    np.testing.assert_allclose(gradient, diff_g, rtol=2e-8, atol=2e-9)
                    np.testing.assert_allclose(hessian, diff_h, rtol=2e-8, atol=2e-9)

    def test_rigid_transform_has_zero_energy_and_gradient(self):
        solver = VBD_Solver(REST, TETS, mu=2., lambda_=10.)
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        x = REST @ rotation.T + [2., -1., 3.]
        self.assertAlmostEqual(solver.elastic_energy(x), 0.)
        result, velocity = solver.step(x, np.zeros_like(x), 0.01, gravity=NO_GRAVITY)
        np.testing.assert_allclose(result, x, atol=1e-12)
        np.testing.assert_allclose(velocity, 0., atol=1e-12)


class MeshDataTests(unittest.TestCase):
    def setUp(self):
        rest = np.vstack((REST, [0.1, 0.2, -1.]))
        tets = np.array([[0, 1, 2, 3], [0, 1, 4, 2]])
        dm = (rest[tets[:, 1:]] - rest[tets[:, :1]]).transpose(0, 2, 1)
        colors = np.array([3, 1, 2, 0, 0], dtype=np.int32)
        self.mesh = dict(vertices=rest, tets=tets, Dm_inv=np.linalg.inv(dm),
                         W=np.linalg.det(dm) / 6, colors=colors, num_colors=4)

    def test_geometry_archive_preserves_batch_order_without_unpickling(self):
        batches = np.empty(4, dtype=object)
        for label in range(4):
            batches[label] = np.flatnonzero(self.mesh["colors"] == label)
        archive = io.BytesIO()
        np.savez_compressed(archive, batches=batches, **self.mesh)
        archive.seek(0)
        with np.load(archive, allow_pickle=False) as mesh:
            solver = VBD_Solver.from_mesh_data(mesh, mu=100, lambda_=500, fixed_vertices=[0])
        visited = []

        def record(x, vertices, accumulator, previous, dt):
            visited.append(vertices.tolist())

        rest = self.mesh["vertices"]
        x, v = solver.step(rest, np.zeros_like(rest), 0.01, iterations=1, contact_batch=record)
        self.assertEqual(visited, [[3, 4], [1], [2]])
        np.testing.assert_array_equal(x[0], rest[0])
        self.assertTrue(np.isfinite(v).all())

    def test_mesh_data_rejects_inconsistent_precomputed_fields(self):
        invalid_fields = {
            "W": self.mesh["W"] * 2,
            "Dm_inv": self.mesh["Dm_inv"].transpose(0, 2, 1),
            "colors": np.array([0, 1, 2, 3, 1]),
            "num_colors": 5,
        }
        for key, invalid in invalid_fields.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                VBD_Solver.from_mesh_data({**self.mesh, key: invalid}, mu=100, lambda_=500)

    def test_mesh_data_rejects_fractional_color_count(self):
        self.mesh["num_colors"] = 4.5
        with self.assertRaisesRegex(ValueError, "num_colors"):
            VBD_Solver.from_mesh_data(self.mesh, mu=100, lambda_=500)


class SolverTests(unittest.TestCase):
    def test_free_fall_matches_inertial_prediction(self):
        dt = 0.02
        gravity = np.array([0., -9.81, 0.])
        solver = VBD_Solver(REST, TETS, mu=2e4, lambda_=1e5, damping=0.015)
        x, v = REST.copy(), np.zeros_like(REST)
        for _ in range(6):
            x, v = solver.step(x, v, dt, gravity=gravity, iterations=1)
        np.testing.assert_allclose(x, REST + 21 * dt**2 * gravity, atol=1e-12)
        np.testing.assert_allclose(v, np.broadcast_to(6 * dt * gravity, v.shape), atol=1e-12)

    def test_deformed_mesh_rebounds_with_pins_and_damping(self):
        rest = np.vstack((REST, [0.1, 0.2, -1.]))
        tets = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
        Dm = (rest[tets[:, 1:]] - rest[tets[:, :1]]).transpose(0, 2, 1)
        mesh = dict(dm_inv=np.linalg.inv(Dm), volumes=abs(np.linalg.det(Dm)) / 6,
                    color_groups=[[0], [1], [2], [3, 4]])
        config = dict(mu=100., lambda_=600., fixed_vertices=[0, 1, 2])
        solver = VBD_Solver(rest, tets, damping=0.015, **config, **mesh)
        undamped = VBD_Solver(rest, tets, **config, **mesh)
        x = rest.copy()
        x[3, 2] += 0.35
        x[4, 2] -= 0.18
        original_energy = solver.elastic_energy(x)
        start = x.copy()
        v = np.zeros_like(x)
        undamped_x, _ = undamped.step(x, v, 0.01, gravity=NO_GRAVITY)
        x, v = solver.step(x, v, 0.01, gravity=NO_GRAVITY)
        self.assertLess(x[3, 2], start[3, 2])
        self.assertGreater(x[3, 2], undamped_x[3, 2])
        for _ in range(59):
            x, v = solver.step(x, v, 0.01, iterations=2, gravity=NO_GRAVITY)
        np.testing.assert_array_equal(x[:3], rest[:3])
        np.testing.assert_array_equal(v[:3], np.zeros((3, 3)))
        self.assertLess(solver.elastic_energy(x), 0.01 * original_energy)

    def test_negative_volume_step_is_limited(self):
        rest = np.vstack((np.zeros(3), np.eye(3)))
        v = np.zeros_like(rest)
        v[3, 2] = -30.
        config = dict(mu=1., lambda_=2., fixed_vertices=[0, 1, 2])
        guarded = VBD_Solver(rest, TETS, min_j=0.01, **config)
        unguarded = VBD_Solver(rest, TETS, min_j=None, **config)
        safe, _ = guarded.step(rest, v, 0.1, iterations=2, gravity=NO_GRAVITY)
        unsafe, _ = unguarded.step(rest, v, 0.1, iterations=2, gravity=NO_GRAVITY)
        self.assertGreaterEqual(safe[3, 2], 0.01)
        self.assertLess(unsafe[3, 2], 0.)

    def test_contact_callback_fixed_vertices_and_spd_repair(self):
        rest = np.vstack((np.zeros(3), np.eye(3)))
        solver = VBD_Solver(rest, TETS, mu=2., lambda_=5., masses=np.ones(4),
                            fixed_vertices=[0, 1, 2], spd_relative_floor=0.1)
        visited = []

        def contact(i, current, previous, dt):
            visited.append(i)
            self.assertFalse(current.flags.writeable)
            self.assertFalse(previous.flags.writeable)
            self.assertEqual(dt, 1.)
            np.testing.assert_array_equal(current, rest)
            np.testing.assert_array_equal(previous, rest)
            # Cancels part of the Hessian and makes the remaining z curvature negative.
            return np.array([0., 0., -0.1]), np.diag([0., 0., -10.])

        x, v = solver.step(rest, np.zeros_like(rest), 1., iterations=1,
                           gravity=NO_GRAVITY, collision=contact)
        self.assertEqual(visited, [3])
        self.assertGreater(x[3, 2], rest[3, 2])
        np.testing.assert_array_equal(x[:3], rest[:3])
        np.testing.assert_allclose(v, x - rest)

    def test_same_color_contact_reads_see_a_single_snapshot(self):
        rest = np.vstack((REST, REST + [2., 0., 0.]))
        tets = np.vstack((TETS, TETS + 4))
        solver = VBD_Solver(rest, tets, mu=1., lambda_=5., fixed_vertices=[0, 1, 2, 4, 5, 6],
                            color_groups=[[0, 4], [1, 5], [2, 6], [3, 7]])
        snapshots = []

        def contact(i, x, previous, dt):
            snapshots.append((i, x.copy()))
            return np.array([0., -1., 0.]), np.zeros((3, 3))

        x, _ = solver.step(rest, np.zeros_like(rest), 0.1, iterations=1,
                           gravity=NO_GRAVITY, collision=contact)
        self.assertEqual([i for i, _ in snapshots], [3, 7])
        for _, snapshot in snapshots:
            np.testing.assert_array_equal(snapshot, rest)
        self.assertGreater(x[3, 1], rest[3, 1])
        self.assertGreater(x[7, 1], rest[7, 1])

    def test_batch_accumulates_role3_forces_with_the_gradient_sign(self):
        solver = VBD_Solver(REST, TETS, mu=2., lambda_=5., fixed_vertices=[0, 1, 2])
        force = np.array([0., 0.5, 0.])
        contact_hessian = np.diag([0., 20., 0.])

        def apply_batch(x, vertices, sink, previous, dt):
            self.assertFalse(x.flags.writeable)
            self.assertFalse(vertices.flags.writeable)
            np.testing.assert_array_equal(vertices, [3])
            sink.add_force_hessian(3, force, contact_hessian)
            sink.add_force_hessian(3, 2 * force, 0.5 * contact_hessian)

        def combined_gradient(i, x, previous, dt):
            return -3 * force, 1.5 * contact_hessian

        kwargs = dict(iterations=1, gravity=NO_GRAVITY)
        velocity = np.zeros_like(REST)
        by_batch = solver.step(REST, velocity, 0.1, contact_batch=apply_batch, **kwargs)
        by_vertex = solver.step(REST, velocity, 0.1, collision=combined_gradient, **kwargs)
        np.testing.assert_allclose(by_batch, by_vertex)
        self.assertGreater(by_batch[0][3, 1], REST[3, 1])

    def test_rejects_conflicting_color_data(self):
        with self.assertRaisesRegex(ValueError, "different colors"):
            VBD_Solver(REST, TETS, mu=1., lambda_=2., color_groups=[[0, 1], [2], [3]])


if __name__ == "__main__":
    unittest.main()
