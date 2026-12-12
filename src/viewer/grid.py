"""World-space line segments. One major grid cell spans five ticks."""

import numpy as np


def grid_lines(spacing=0.5, cells=10):
    basis = np.eye(3)
    limit = cells * spacing
    axes = []
    for axis, side in zip(basis, basis[[2, 0, 0]]):
        axes.extend((-limit * axis, limit * axis))
        for i in range(-cells * 5, cells * 5 + 1):
            p = axis * i * spacing / 5
            tick = spacing * (0.11 if i % 5 == 0 else 0.055) * side
            axes.extend((p - tick, p + tick))

    result = {"axes": np.array(axes)}
    for name, x, y in (("XZ", 0, 2), ("XY", 0, 1), ("YZ", 1, 2)):
        lines = []
        for a, b in ((basis[x], basis[y]), (basis[y], basis[x])):
            for i in range(-cells, cells + 1):
                if i:
                    p = i * spacing * a
                    lines.extend((p - limit * b, p + limit * b))
        result[name] = np.array(lines)
    return result
