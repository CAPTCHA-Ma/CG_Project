import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.viewer.core import Controller
from src.viewer.physics import StepMetrics, VBDSimulation, sphere_mesh


class PhysicsViewerTests(unittest.TestCase):
    def test_benchmark_metrics_leave_trajectory_unchanged(self):
        measured = VBDSimulation()
        reference = VBDSimulation()
        gravity = np.array([0.0, -9.81, 0.0])
        samples = []
        for _ in range(55):
            metrics = StepMetrics()
            measured.step(gravity, None, metrics=metrics)
            reference.step(gravity, None)
            samples.append(metrics)
        self.assertEqual(samples[0].active_pairs, 0)
        self.assertTrue(any(sample.ground_contacts for sample in samples))
        self.assertTrue(any(sample.candidate_pairs and sample.active_pairs for sample in samples))
        self.assertTrue(all(0 <= sample.contact_ns <= sample.solver_ns for sample in samples))
        for actual, expected in zip(measured.bodies, reference.bodies):
            np.testing.assert_array_equal(actual.x, expected.x)
            np.testing.assert_array_equal(actual.v, expected.v)

    def test_archive_mapping_gravity_and_reset(self):
        mesh = sphere_mesh((0, 0, 0), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mesh_data.npz"
            np.savez(path, **mesh)
            c = Controller(VBDSimulation(path))
        b = c.selected
        self.assertEqual(b.tet_count, len(mesh["tets"]))
        self.assertNotIn(0, b.surface)  # The center is an interior physical vertex.
        self.assertGreater(b.positions[:, 1].min(), 0)
        np.testing.assert_array_equal(b.surface[b.faces], mesh["surface_faces"])
        start = b.x.copy()
        c.single_step()
        np.testing.assert_allclose(b.velocity, [0, -9.81 / 60, 0], atol=1e-10)
        np.testing.assert_array_equal(b.positions, b.x[b.surface])
        c.reset()
        self.assertIs(c.selected, b)
        np.testing.assert_array_equal(b.x, start)
        np.testing.assert_array_equal(b.v, 0)

    def test_grab_maps_to_physical_vertex_and_releases(self):
        c = Controller(VBDSimulation())
        c.gravity = False
        c.toggle_interaction()
        b = c.selected
        motion = []
        for stiffness in ("soft", "standard", "firm"):
            c.reset()
            b.stiffness = stiffness
            start = b.positions[0].copy()
            c.begin_grab(b, start)
            c.grab.target[1] += 0.4
            with patch.object(b.solver, "step", wraps=b.solver.step) as step:
                c.single_step()
                forces = step.call_args.kwargs["external_forces"]
                self.assertEqual(np.argmax(forces[:, 1] / b.masses), b.surface[0])
                motion.append(b.positions[0, 1] - start[1])
                c.grab = None
                c.single_step()
                self.assertIsNone(step.call_args.kwargs["external_forces"])
            np.testing.assert_allclose(c.bodies[1].velocity, 0, atol=1e-10)
        self.assertGreater(motion[0], motion[1])
        self.assertGreater(motion[1], motion[2])
        self.assertGreater(motion[2], 0)

    def test_drop_ground_and_inter_body_response(self):
        c = Controller(VBDSimulation())
        c.toggle_visibility(c.bodies[1])
        for _ in range(55):
            c.single_step()
        # The off-center impact pushes the first two spheres apart.
        self.assertLess(c.bodies[0].center[0], -1.25)
        self.assertGreater(c.bodies[1].center[0], 0.0)
        for b in c.bodies:
            self.assertTrue(np.isfinite(b.x).all())
            self.assertGreater(b.positions[:, 1].min(), -0.06)

    def test_static_sdf_repels_and_remains_fixed(self):
        mesh = sphere_mesh((0, 0, 0), 1)
        coords = np.linspace(-1.5, 1.5, 25)
        xyz = np.stack(np.meshgrid(coords, coords, coords, indexing="ij"), axis=-1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "obstacle.npz"
            np.savez(path, **mesh, sdf_origin=np.full(3, -1.5), sdf_cell=0.125,
                     sdf_data=np.linalg.norm(xyz, axis=-1) - 1)
            c = Controller(VBDSimulation(obstacle=path))
        fixed = c.bodies[-1]
        self.assertFalse(fixed.dynamic)
        c.gravity = False
        c.single_step()
        self.assertGreater(c.selected.velocity[1], 0.01)
        np.testing.assert_array_equal(fixed.positions, mesh["surface_V"])
