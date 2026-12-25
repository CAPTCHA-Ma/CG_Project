"""Optional native integration test. Requires a display and OpenGL."""

import os
import unittest

from src.viewer.core import Controller
from src.viewer.demo import Demo


@unittest.skipUnless(os.environ.get("VIEWER_TEST_WINDOW") == "1", "requires a desktop")
class WindowTests(unittest.TestCase):
    def test_sphere_resolution_switch(self):
        from unittest.mock import patch
        import polyscope.imgui as ui
        from src.viewer.physics import VBDSimulation
        from src.viewer.polyscope_backend import PolyscopeBackend

        combo = ui.Combo
        slider, checkbox = ui.SliderInt, ui.Checkbox
        changes = {3: 1, 7: 0}
        seen = []
        iterations = []
        substeps = []

        def adjust(label, value, *args):
            result = slider(label, value, *args)
            if label == "##iterations" and len(seen) == 5:
                return True, 9
            return result

        def automatic(label, value):
            result = checkbox(label, value)
            if label == "自动" and len(seen) == 9:
                return True, True
            return result

        def choose(label, current, items):
            result = combo(label, current, items)
            if label == "##substeps" and len(seen) in (4, 8):
                return True, 2 if len(seen) == 4 else 0
            if label == "##sphere_faces":
                seen.append(current)
                if len(seen) in changes:
                    return True, changes[len(seen)]
            return result

        class Probe(PolyscopeBackend):
            def tick(self):
                super().tick()
                iterations.append(self.c.simulation.iterations)
                substeps.append(self.c.simulation.substeps)
                if len(seen) in changes:
                    self.c.single_step()
                    self.sync()
                    for i, body in enumerate(self.c.bodies):
                        assert self.objects[f"body-{i}"] is body
                        assert self.meshes[i].n_faces() == len(body.faces)

        with (patch.object(ui, "Combo", choose), patch.object(ui, "SliderInt", adjust),
              patch.object(ui, "Checkbox", automatic)):
            Probe().run(Controller(VBDSimulation(iterations=None, substeps=None)), 11)
        self.assertEqual(seen[3:8], [1, 1, 1, 1, 0])
        self.assertEqual(iterations[:9], [2, 2, 5, 5, 9, 9, 9, 9, 2])
        self.assertEqual(substeps[3:8], [2, 2, 2, 2, None])

    def test_list_scroll_does_not_zoom(self):
        from dataclasses import replace
        import polyscope.imgui as ui
        from src.viewer.polyscope_backend import PolyscopeBackend

        class ListProbe(PolyscopeBackend):
            tick_id = 0

            def tick(self):
                super().tick()
                self.tick_id += 1
                io = ui.GetIO()
                if self.tick_id == 3:
                    self.distance = self.camera.distance
                    io.AddMousePosEvent(98, 93)
                if self.tick_id == 6:
                    io.AddMouseWheelEvent(0, -14)
                if self.tick_id in (14, 15):
                    io.AddMouseButtonEvent(0, self.tick_id == 14)

        scene = Demo()
        scene.bodies.extend(
            replace(scene.bodies[-1], visible=False, name=f"Sphere {i:02}") for i in range(4, 31)
        )
        c = Controller(scene)
        backend = ListProbe()
        backend.run(c, 19)
        self.assertGreater(c.bodies.index(c.selected), 10)
        self.assertEqual(backend.distance, backend.camera.distance)

    def test_native_input(self):
        import polyscope.imgui as ui
        from src.viewer.physics import VBDSimulation
        from src.viewer.polyscope_backend import PolyscopeBackend

        class Probe(PolyscopeBackend):
            tick_id = 0
            grabbed = False

            def tick(self):
                super().tick()
                self.tick_id += 1
                n = self.tick_id
                io = ui.GetIO()
                for start, key in [
                    (2, ui.ImGuiKey_RightArrow),
                    (4, ui.ImGuiKey_H),
                    (6, ui.ImGuiKey_W),
                    (8, ui.ImGuiKey_M),
                    (10, ui.ImGuiKey_G),
                    (12, ui.ImGuiKey_Space),
                ]:
                    if n in (start, start + 1):
                        io.AddKeyEvent(key, n == start)
                if n == 4:
                    self.stepped = self.c.frame
                if n == 14:
                    self.start = self.camera.project(self.c.bodies[1].center)
                    io.AddMousePosEvent(*self.start)
                if n == 15:
                    io.AddMouseButtonEvent(0, True)
                if 16 <= n <= 30:
                    io.AddMousePosEvent(*(self.start + [6 * (n - 15), 0]))
                    self.grabbed |= self.c.grab is not None
                if n == 31:
                    io.AddMouseButtonEvent(0, False)

        c = Controller(VBDSimulation())
        x = c.bodies[1].center[0]
        backend = Probe()
        backend.run(c, 36)
        self.assertEqual(backend.stepped, 1)
        self.assertTrue(c.grid and c.wireframe and c.interactive and c.playing)
        self.assertFalse(c.gravity)
        self.assertTrue(backend.grabbed)
        self.assertIs(c.selected, c.bodies[1])
        self.assertIsNone(c.grab)
        self.assertGreater(c.selected.center[0], x)
