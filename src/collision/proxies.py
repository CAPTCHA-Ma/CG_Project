"""Static sampling parameters for deforming surface proxies."""

from dataclasses import dataclass

import numpy as np


@dataclass
class SurfaceProxies:
    faces: np.ndarray
    radius: np.ndarray
    inset: np.ndarray
    weight: np.ndarray
    rest_normals: np.ndarray

    def offsets(self, points):
        normals = vertex_normals(points, self.faces)
        missing = ~normals.any(axis=1)
        normals[missing] = self.rest_normals[missing]
        return -self.inset[:, None] * normals


def vertex_normals(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    normals = np.zeros_like(points, dtype=float)
    np.add.at(normals, faces.ravel(), np.repeat(cross, 3, axis=0))
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, length, out=normals, where=length > 0)


def make_surface_proxies(points, faces):
    """Use unique edges and one third of each incident triangle's area."""
    _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(unique)]
    a, b, c = points[faces].transpose(1, 0, 2)
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    valid = areas > np.finfo(float).eps * np.ptp(points, axis=0).max() ** 2
    faces, areas = faces[valid], areas[valid]
    vertex_area = np.bincount(faces.ravel(), weights=np.repeat(areas / 3, 3),
                              minlength=len(points))
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    start, end = np.unique(np.sort(edges, axis=1), axis=0).T
    length = np.linalg.norm(points[start] - points[end], axis=1)
    endpoints = np.r_[start, end]
    degree = np.bincount(endpoints, minlength=len(points))
    total_length = np.bincount(endpoints, weights=np.tile(length, 2), minlength=len(points))
    spacing = np.divide(total_length, degree, out=np.zeros(len(points)), where=degree > 0)
    # Preserve the mean weight of the original 42-vertex sphere near one.
    reference_area = areas.sum() / 42
    # Temper area scaling to retain normal support as the contact shell shrinks.
    weight = (vertex_area / reference_area) ** 0.75 if reference_area > 0 else vertex_area
    return SurfaceProxies(faces, 0.65 * spacing, 0.53 * spacing, weight,
                          vertex_normals(points, faces))
