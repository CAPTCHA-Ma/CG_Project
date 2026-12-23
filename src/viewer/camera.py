"""Y-up perspective camera shared by viewport navigation and selection overlays."""

import numpy as np


class Camera:
    fov = 35.0

    def __init__(self):
        self.yaw = 0.34
        self.pitch = 0.32
        self.target = np.zeros(3)
        self.distance = 8.0
        self.size = (1280, 720)

    def frame(self, bodies, sidebar=0):
        if not bodies:
            return
        lo = np.min([b.positions.min(axis=0) for b in bodies], axis=0)
        hi = np.max([b.positions.max(axis=0) for b in bodies], axis=0)
        if len(bodies) > 1:
            lo[1] = min(0.0, lo[1])
        width, height = self.size
        aspect = max(0.2, (width - sidebar) / height)
        extent = max(hi[1] - lo[1], (hi[0] - lo[0]) / aspect, hi[2] - lo[2], 0.01)
        self.distance = extent * 1.68 / (2 * np.tan(np.radians(self.fov / 2)))
        self.target = (lo + hi) / 2 - self.right * sidebar * 0.5 * self.distance / self.focal

    @property
    def focal(self):
        return 0.5 * self.size[1] / np.tan(np.radians(self.fov / 2))

    @property
    def right(self):
        return np.array([np.cos(self.yaw), 0.0, -np.sin(self.yaw)])

    @property
    def back(self):
        c = np.cos(self.pitch)
        return np.array([c * np.sin(self.yaw), np.sin(self.pitch), c * np.cos(self.yaw)])

    @property
    def up(self):
        return np.cross(self.back, self.right)

    @property
    def eye(self):
        return self.target + self.distance * self.back

    def project(self, point):
        offset = point - self.eye
        depth = -offset @ self.back
        if depth <= 1e-6:
            return None
        xy = np.array([offset @ self.right, -offset @ self.up])
        return np.array(self.size) / 2 + self.focal * xy / depth

    def pan(self, dx, dy):
        self.target += (dy * self.up - dx * self.right) * self.distance / self.focal

    def orbit(self, dx, dy):
        self.yaw -= dx * 0.007
        self.pitch = np.clip(self.pitch + dy * 0.007, -1.54, 1.54)

    def zoom(self, clicks):
        self.distance = np.clip(self.distance * np.exp(-0.13 * clicks), 0.04, 500.0)

    def on_drag_plane(self, xy, point):
        """Unproject the cursor onto the view-parallel plane through the picked point."""
        dx, dy = np.asarray(xy) - np.array(self.size) / 2
        depth = (self.eye - point) @ self.back
        return self.eye + depth * ((dx * self.right - dy * self.up) / self.focal - self.back)
