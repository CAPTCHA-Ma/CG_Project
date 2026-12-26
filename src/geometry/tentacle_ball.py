"""A single conforming tet mesh with a tapered feeler on each icosphere face."""

from functools import lru_cache

import numpy as np

from .graph_coloring import greedy_coloring
from .rest_state import compute_rest_state
from .test_meshes import make_icosphere
from .tetrahedralize import extract_boundary_surface


def _prisms(bottom, top):
    # Shared side quads must use the same diagonal on adjacent prisms.
    a, b, c = bottom.T
    d, e, f = top.T
    return np.vstack([np.column_stack(t) for t in ((a,b,c,f), (a,b,e,f), (a,d,e,f))])


@lru_cache(maxsize=4)
def _template(radius, subdivisions):
    if subdivisions not in (1, 2) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a positive radius and 80 or 320 base faces")
    v, faces = make_icosphere(1., subdivisions)
    v = v.astype(float)
    inner = v * (.46 * radius)
    shell = v * (.79 * radius)
    layers = [np.zeros((1, 3)), inner, shell]
    base = np.sort(faces, axis=1) + 1
    elements = [np.column_stack((np.zeros(len(base), dtype=int), base)),
                _prisms(base, base+len(v))]
    core_count = sum(map(len, elements))
    bottom = faces + 1 + len(v)
    foot = shell[faces]
    center = foot.mean(axis=1, keepdims=True)
    normal = center / np.linalg.norm(center, axis=2, keepdims=True)
    # Each extrusion consumes its entire parent triangle. No isolated
    # strands, pinned nodes, shared-edge cracks or hidden surface caps.
    for depth, width in ((.18, .54), (.48, .48), (.77, .40), (1., .29)):
        axis = center + depth*(radius*normal-center)
        ring = axis + width*(foot-center)
        start = sum(map(len, layers))
        top = start + np.arange(faces.size).reshape(faces.shape)
        elements.append(_prisms(bottom, top))
        layers.append(ring.reshape(-1, 3))
        bottom = top
    vertices = np.vstack(layers)
    inv, volumes, tets = compute_rest_state(vertices, np.vstack(elements))
    colors, _ = greedy_coloring(tets, len(vertices))
    return dict(vertices=vertices, tets=tets, Dm_inv=inv, W=volumes, colors=colors, min_j=.10,
                core_count=core_count,
                **extract_boundary_surface(vertices, tets))


def tentacle_ball(center, radius, subdivisions=2, *, material_scale=None):
    mesh = _template(radius, subdivisions)
    vertices = mesh["vertices"] + np.asarray(center, dtype=float)
    if material_scale is not None:
        core, tips = material_scale
        scale = np.empty((len(mesh["tets"]), 2))
        scale[:mesh["core_count"]] = core
        scale[mesh["core_count"]:] = tips
        mesh = {**mesh, "material_scale": scale}
    return {**mesh, "vertices": vertices, "surface_V": vertices[mesh["surface_indices"]]}
