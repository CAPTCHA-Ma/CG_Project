"""Small line icons drawn with the same ImGui draw list as the controls."""

import polyscope.imgui as ui


def icon(name, center, color):
    draw = ui.GetWindowDrawList()
    x, y = center

    def p(a, b):
        return x + a, y + b

    def line(*points):
        for a, b in zip(points, points[1:]):
            draw.AddLine(p(*a), p(*b), color, 1.65)

    if name == "play":
        draw.AddTriangleFilled(p(-5, -8), p(8, 0), p(-5, 8), color)
    elif name == "pause":
        for a in (-5, 2):
            draw.AddRectFilled(p(a, -7), p(a + 4, 7), color, 1)
    elif name == "step":
        draw.AddTriangleFilled(p(-7, -7), p(4, 0), p(-7, 7), color)
        line((6, -7), (6, 7))
    elif name == "reset":
        draw.PathArcTo(center, 7, -2.64, 2.72, 28)
        draw.PathStroke(color, 0, 1.65)
        line((-7, -8), (-7, -3), (-2, -3))
    elif name == "mouse":
        draw.AddRect(p(-6, -9), p(6, 9), color, 6, 0, 1.65)
        line((0, -5), (0, -1))
    elif name == "finish":
        draw.AddCircle(center, 8, color, 32, 1.65)
        draw.PathArcTo(center, 5, -2.9, -1.65, 10)
        draw.PathStroke(color, 0, 1.65)
        draw.PathArcTo(center, 7, -0.78, 2.36, 16)
        draw.PathFillConvex(color)
    elif name == "gravity":
        line((0, -9), (0, 4))
        line((-5, -1), (0, 4), (5, -1))
        line((-8, 8), (8, 8))
    elif name == "grid":
        for k in (-7, 0, 7):
            line((k, -7), (k, 7))
            line((-7, k), (7, k))
    elif name == "wire":
        line((-8, 6), (-2, -8), (8, 6), (-8, 6), (0, 0), (8, 6))
        line((-2, -8), (0, 0))
    elif name == "sidebar":
        draw.AddRect(p(-8, -7), p(8, 7), color, 2, 0, 1.5)
        line((-2, -7), (-2, 7))
    elif name in ("visible", "hidden"):
        for sign in (-1, 1):
            draw.AddBezierCubic(p(-8, 0), p(-4, sign * 7), p(4, sign * 7), p(8, 0), color, 1.4)
        draw.AddCircleFilled(center, 2.3, color)
        if name == "hidden":
            line((-7, -7), (7, 7))
