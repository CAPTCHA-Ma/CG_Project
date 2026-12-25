"""Polyscope resources, native input and overlays. Imported only by the desktop entry point."""

import numpy as np
import polyscope as ps
import polyscope.imgui as ui

from .camera import Camera
from .core import Controller
from .grid import grid_lines
from .panel import Panel, fonts, rgb, style, WHITE, BLUE


MATERIALS = {"matte": "clay", "gloss": "candy", "wax": "wax"}


class PolyscopeBackend:
    def run(self, controller: Controller, frames=None):
        self.c = controller
        self.camera = Camera()
        self.panel = Panel(controller, self.camera)
        self.gesture = None
        self.last_frame = None
        self.last_camera = None
        ps.set_program_name("VBD  |  Scene Viewer")
        ps.set_use_prefs_file(False)
        ps.set_prepare_imgui_fonts_callback(fonts)
        ps.set_configure_imgui_style_callback(style)
        ps.set_build_default_gui_panels(False)
        ps.set_open_imgui_window_for_user_callback(False)
        ps.set_do_default_mouse_interaction(False)
        ps.set_navigation_style("none")
        ps.set_up_dir("y_up")
        ps.set_max_fps(60)
        ps.set_SSAA_factor(2)
        ps.init()
        try:
            ps.set_window_size(*self.camera.size)
            ps.set_background_color((1.0, 1.0, 1.0))
            ps.set_ground_plane_mode("shadow_only")
            ps.set_ground_plane_height(0.0)
            ps.set_shadow_darkness(0.26)
            ps.set_shadow_blur_iters(6)
            ps.set_vertical_fov_degrees(self.camera.fov)
            self.register_bodies()
            self.register_guides()
            self.panel.focus()
            self.sync()
            ps.set_user_callback(self.tick)
            ps.show(frames)
        finally:
            ps.shutdown()

    def register_bodies(self):
        self.objects = {}
        self.meshes = []
        self.settings = {}
        for i, b in enumerate(self.c.bodies):
            key = f"body-{i}"
            self.objects[key] = b
            self.meshes.append(
                ps.register_surface_mesh(
                    key,
                    b.positions,
                    b.faces,
                    color=b.color,
                    smooth_shade=True,
                    edge_color=(0.11, 0.17, 0.31),
                    enabled=b.visible,
                )
            )

    def register_guides(self):
        # Reference geometry must not change the scene's length scale or framing.
        ps.set_automatically_compute_scene_extents(False)
        self.guides = {}
        for name, points in grid_lines().items():
            axes = name == "axes"
            guide = ps.register_curve_network(
                "guide-" + name,
                points,
                "segments",
                material="flat",
                enabled=False,
                color=(0.22, 0.46, 0.88) if axes else (0.73, 0.82, 0.97),
            )
            guide.set_radius(0.006 if axes else 0.0045, relative=False)
            self.guides[name] = guide

    def sync(self):
        c, cam = self.c, self.camera
        view = (*cam.eye, *cam.target)
        if view != self.last_camera:
            ps.look_at(cam.eye, cam.target)
            self.last_camera = view
        for i, (b, mesh) in enumerate(zip(c.bodies, self.meshes)):
            if self.last_frame != c.frame:
                mesh.update_vertex_positions(b.positions)
            config = b.visible, b.finish, c.wireframe
            if self.settings.get(i) != config:
                mesh.set_enabled(b.visible)
                mesh.set_material(MATERIALS[b.finish])
                mesh.set_edge_width(0.8 if c.wireframe else 0.0)
                self.settings[i] = config
        self.last_frame = c.frame
        for name, mesh in self.guides.items():
            enabled = c.grid and (name == "axes" or name in c.planes)
            if self.settings.get(name) != enabled:
                mesh.set_enabled(enabled)
                self.settings[name] = enabled

    def tick(self):
        io = ui.GetIO()
        if min(io.DisplaySize) <= 0:
            return
        self.camera.size = io.DisplaySize
        before = getattr(self.c.simulation, "sphere_faces", None)
        self.panel.draw()
        if before != getattr(self.c.simulation, "sphere_faces", None):
            self.gesture = None
            for key in self.objects:
                ps.remove_surface_mesh(key)
            self.register_bodies()
        if not io.WantTextInput and not ui.IsPopupOpen("", ui.ImGuiPopupFlags_AnyPopup):
            self.keys()
        self.mouse(io)
        self.c.advance(io.DeltaTime)
        self.sync()
        self.overlay()

    def keys(self):
        c = self.c

        def pressed(key):
            return ui.IsKeyPressed(key, False)

        if pressed(ui.ImGuiKey_Space):
            c.playing = not c.playing
        if pressed(ui.ImGuiKey_RightArrow):
            c.single_step()
        if pressed(ui.ImGuiKey_R):
            c.reset()
            self.panel.focus()
        if pressed(ui.ImGuiKey_M):
            c.toggle_interaction()
        if pressed(ui.ImGuiKey_G):
            c.gravity = not c.gravity
        if pressed(ui.ImGuiKey_W):
            c.wireframe = not c.wireframe
        if pressed(ui.ImGuiKey_H):
            c.grid = not c.grid
        if pressed(ui.ImGuiKey_F):
            self.panel.focus(c.selected)

    def mouse(self, io):
        c, cam = self.c, self.camera
        if ui.IsMouseReleased(0) and self.gesture == "background" and not io.WantCaptureMouse:
            c.select(None)
        if io.AppFocusLost or not ui.IsMouseDown(0):
            c.grab = None
        if io.AppFocusLost or not (ui.IsMouseDown(0) or ui.IsMouseDown(1)):
            self.gesture = None
        if io.AppFocusLost:
            return
        if not io.WantCaptureMouse:
            if io.MouseWheel:
                cam.zoom(io.MouseWheel)
            if ui.IsMouseClicked(1):
                self.gesture = "pan"
            if ui.IsMouseClicked(0):
                hit = ps.pick(screen_coords=io.MousePos)
                body = self.objects.get(hit.structure_name) if hit.is_hit else None
                self.gesture = "orbit"
                if body:
                    c.select(body)
                    self.panel.reveal = body
                    if ui.IsMouseDoubleClicked(0):
                        self.panel.focus(body)
                    else:
                        c.begin_grab(body, hit.position)
                        if c.grab:
                            self.gesture = "drag"
                            self.anchor = c.grab.target.copy()
                            self.offset = self.anchor - cam.on_drag_plane(io.MousePos, self.anchor)
                elif not ui.IsMouseDragging(0):
                    self.gesture = "background"
        if self.gesture == "pan" and ui.IsMouseDown(1):
            cam.pan(*io.MouseDelta)
        if self.gesture in ("orbit", "background") and ui.IsMouseDragging(0):
            cam.orbit(*io.MouseDelta)
            self.gesture = "orbit"
        if c.grab and ui.IsMouseDown(0):
            c.grab.target = cam.on_drag_plane(io.MousePos, self.anchor) + self.offset

    def overlay(self):
        c, cam = self.c, self.camera
        draw = ui.GetBackgroundDrawList()
        if c.selected and c.selected.visible:
            center = c.selected.center
            origin = cam.project(center)
            if origin is not None:
                # Project world directions at constant screen size, above the surface.
                length = 62 * ((cam.eye - center) @ cam.back) / cam.focal
                colors = ("E04751", "2563EB", "8247D8")
                for axis, name, color in zip(np.eye(3), "XYZ", colors):
                    end = cam.project(center + axis * length)
                    if end is None or np.linalg.norm(end - origin) < 6:
                        continue
                    direction = (end - origin) / np.linalg.norm(end - origin)
                    side = np.array([-direction[1], direction[0]])
                    base = end - 8 * direction
                    draw.AddLine(tuple(origin), tuple(base), WHITE, 4)
                    draw.AddLine(tuple(origin), tuple(base), rgb(color), 2.3)
                    draw.AddTriangleFilled(
                        tuple(end), tuple(base + 4 * side), tuple(base - 4 * side), rgb(color)
                    )
                    tag = end + direction * 11
                    draw.AddCircleFilled(tuple(tag), 9, WHITE)
                    draw.AddText(tuple(tag - [5, 9]), rgb(color), name)
                draw.AddCircleFilled(tuple(origin), 4, WHITE)
                draw.AddCircleFilled(tuple(origin), 2.5, BLUE)
        if c.grab:
            start = cam.project(c.grab.body.positions[c.grab.vertex])
            target = cam.project(c.grab.target)
            if start is not None and target is not None:
                draw.AddLine(tuple(start), tuple(target), BLUE, 2)
                draw.AddCircleFilled(tuple(start), 4, BLUE)
                draw.AddCircle(tuple(target), 5, BLUE, 16, 2)
