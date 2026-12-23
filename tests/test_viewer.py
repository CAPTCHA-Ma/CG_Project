import unittest

import numpy as np

from src.viewer.camera import Camera
from src.viewer.core import Controller
from src.viewer.demo import Demo, unit_sphere
from src.viewer.grid import grid_lines


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.c = Controller(Demo())
        self.body = self.c.bodies[0]

    def test_pause_step_play_reset(self):
        c, b = self.c, self.body
        start = b.positions.copy()
        c.advance(1)
        self.assertEqual(c.frame, 0)
        c.single_step()
        self.assertEqual(c.frame, 1)
        self.assertLess(b.center[1], start.mean(axis=0)[1])
        c.playing = True
        c.single_step()
        c.advance(2.5 * c.simulation.dt)
        self.assertEqual(c.frame, 3)
        c.advance(0.5 * c.simulation.dt)
        self.assertEqual(c.frame, 4)
        c.advance(30)
        self.assertEqual(c.frame, 12)
        c.reset()
        self.assertFalse(c.playing)
        self.assertEqual(c.frame, 0)
        np.testing.assert_array_equal(start, b.positions)
        np.testing.assert_array_equal(b.velocities, 0.0)

    def test_no_gravity_and_hidden_objects_still_simulate(self):
        c, b = self.c, self.body
        c.gravity = False
        start = b.positions.copy()
        c.single_step()
        np.testing.assert_allclose(b.positions, start, atol=1e-12)
        c.toggle_visibility(b)
        self.assertIsNone(c.selected)
        c.gravity = True
        c.single_step()
        self.assertLess(b.velocity[1], 0.0)

    def test_grab_moves_body_and_releases_on_mode_change(self):
        c, b = self.c, self.body
        point = b.positions[4]
        c.begin_grab(b, point)
        self.assertIsNone(c.grab)
        c.toggle_interaction()
        c.begin_grab(b, point)
        self.assertEqual(c.grab.vertex, 4)
        c.grab.target += [1.0, 0.0, 0.0]
        before = b.center
        for _ in range(15):
            c.single_step()
        self.assertGreater(b.center[0], before[0] + 0.1)
        c.toggle_interaction()
        self.assertIsNone(c.grab)

    def test_stiffness_changes_recovery(self):
        c, b = self.c, self.body
        c.gravity = False
        errors = []
        for stiffness in ("soft", "standard", "firm"):
            c.reset()
            b.stiffness = stiffness
            b.positions[0, 0] += 0.1
            c.single_step()
            errors.append(np.linalg.norm(b.positions[0] - c.simulation.rest[0][0] - b.center))
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])

    def test_contact_and_framing(self):
        cam = Camera()
        cam.frame(self.c.bodies, 282)
        for _ in range(360):
            self.c.single_step()
        for body in self.c.bodies:
            self.assertTrue(np.isfinite(body.positions).all())
            self.assertGreaterEqual(body.positions[:, 1].min(), 0.0)
            xy = np.array([cam.project(p) for p in body.positions])
            self.assertTrue((xy > [282, 70]).all() and (xy < cam.size).all())

    def test_projection_round_trip(self):
        cam = Camera()
        cam.orbit(-90, 32)
        cam.zoom(2)
        cam.pan(61, 88)
        p = self.body.positions[100]
        np.testing.assert_allclose(cam.on_drag_plane(cam.project(p), p), p, atol=1e-12)

    def test_mesh_and_grid(self):
        points, faces = unit_sphere()
        a, b, c = points[faces].transpose(1, 0, 2)
        self.assertTrue((np.sum(a * np.cross(b - a, c - a), axis=1) > 0).all())
        grid = grid_lines()
        for name, index in (("XZ", 1), ("XY", 2), ("YZ", 0)):
            self.assertTrue((grid[name][:, index] == 0).all())
            self.assertEqual(len(grid[name]) % 2, 0)
        self.assertGreater(len(grid["axes"]), len(grid["XZ"]))


if __name__ == "__main__":
    unittest.main()
