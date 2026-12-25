"""Polyscope ImGui presentation. All persistent simulation state lives in Controller."""

import os
from pathlib import Path

import polyscope.imgui as ui

from .icons import icon
from .core import SPHERE_LEVELS, SUBSTEPS


def rgb(hex_color):
    return ui.IM_COL32(*bytes.fromhex(hex_color), 255)


INK, MUTED, BLUE = rgb("222C3D"), rgb("68758A"), rgb("245FE5")
BORDER, HOVER, TINT, WHITE = map(rgb, ("DFE5EF", "F3F6FB", "EAF1FF", "FFFFFF"))
FLAGS = (
    ui.ImGuiWindowFlags_NoDecoration
    | ui.ImGuiWindowFlags_NoMove
    | ui.ImGuiWindowFlags_NoSavedSettings
    | ui.ImGuiWindowFlags_NoFocusOnAppearing
)
STIFFNESS = {"soft": "柔软", "standard": "标准", "firm": "坚硬"}
FINISH = {"matte": "哑光", "gloss": "亮面", "wax": "蜡质"}


def fonts(atlas):
    candidates = [
        os.getenv("VIEWER_FONT", ""),
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if Path(path).is_file():
            regular = atlas.AddFontFromFileTTF(path, 18)
            return regular, regular
    raise RuntimeError("Set VIEWER_FONT to a Chinese TrueType font (.ttf or .ttc)")


def style():
    ui.StyleColorsLight()
    s = ui.GetStyle()
    s.FontSizeBase = 18
    s.WindowPadding = (10, 10)
    s.FramePadding = (8, 5)
    s.ItemSpacing = (6, 5)
    s.ScrollbarSize = 7
    s.WindowRounding = 13
    s.FrameRounding = 7
    s.PopupRounding = 10
    s.WindowBorderSize = 1
    s.PopupBorderSize = 1
    s.WindowMinSize = (1, 1)


def label(pos, text, color=INK, size=18, align=0):
    ui.PushFont(None, size)
    width, height = ui.CalcTextSize(text)
    x, y = pos
    ui.GetWindowDrawList().AddText((round(x - width * align), round(y - height / 2)), color, text)
    ui.PopFont()


def button(name, tip, active=False, width=36, primary=False, disabled=False):
    x, y = ui.GetCursorScreenPos()
    ui.BeginDisabled(disabled)
    clicked = ui.InvisibleButton("##" + name, (width, 36))
    hovered = ui.IsItemHovered()
    ui.EndDisabled()
    draw = ui.GetWindowDrawList()
    if primary or active or hovered:
        fill = BLUE if primary else TINT if active else HOVER
        if hovered and (active or primary):
            fill = rgb("194CC4") if primary else rgb("DBE8FF")
        draw.AddRectFilled((x, y), (x + width, y + 36), fill, 8)
    color = rgb("BCC5D4") if disabled else WHITE if primary else BLUE if active else INK
    icon(name, (x + width / 2, y + 18), color)
    if ui.BeginItemTooltip():
        ui.TextUnformatted(tip)
        ui.EndTooltip()
    return clicked


class Panel:
    width = 266

    def __init__(self, controller, camera):
        self.c = controller
        self.camera = camera
        self.open = True
        self.reveal = None

    def focus(self, body=None):
        bodies = [body] if body else [b for b in self.c.bodies if b.visible]
        self.camera.frame(bodies, self.width + 16 if self.open else 0)

    def draw(self):
        colors = {
            "Text": INK,
            "TextDisabled": MUTED,
            "WindowBg": WHITE,
            "PopupBg": WHITE,
            "Border": BORDER,
            "Separator": BORDER,
            "Header": TINT,
            "HeaderHovered": HOVER,
            "HeaderActive": TINT,
            "CheckMark": BLUE,
            "FrameBg": HOVER,
            "FrameBgHovered": TINT,
            "FrameBgActive": TINT,
            "ScrollbarGrab": rgb("CCD5E3"),
            "ScrollbarBg": WHITE,
        }
        for name, color in colors.items():
            ui.PushStyleColor(getattr(ui, "ImGuiCol_" + name), color)
        w, h = self.camera.size
        self.sidebar(h, 78 if w < 670 else 16)
        self.toolbar(w)
        ui.PopStyleColor(len(colors))
        engine = getattr(self.c.simulation, "label", "Demo")
        status = (f"{engine}    {'运行中' if self.c.playing else '已暂停'}    "
                  f"{self.c.frame} 步    {ui.GetIO().Framerate:.0f} FPS")
        ui.PushFont(None, 16)
        ui.GetBackgroundDrawList().AddText((w - ui.CalcTextSize(status)[0] - 22, h - 34), MUTED, status)
        ui.PopFont()

    def sidebar(self, height, top):
        c = self.c
        body = c.selected
        details = 0
        if body:
            details = 252 if body.dynamic else 197
            if body.tet_count is not None:
                details += 26
        faces = getattr(c.simulation, "sphere_faces", None)
        resolution = faces in SPHERE_LEVELS
        has_iterations = hasattr(c.simulation, "iteration_override")
        controls = (58 if resolution else 0) + (112 if has_iterations else 0)
        panel_h = min(height - top - 16, 70 + len(c.bodies) * 38 + details + controls)
        ui.SetNextWindowPos((16, top))
        ui.SetNextWindowSize((self.width, max(98, panel_h)) if self.open else (52, 52))
        ui.Begin("##scene", flags=FLAGS if not self.open else FLAGS & ~ui.ImGuiWindowFlags_NoScrollbar)
        ui.SetCursorPos((8, 8))
        if button("sidebar", "收起场景" if self.open else "展开场景"):
            self.open = not self.open
            ui.End()
            return
        if not self.open:
            ui.End()
            return
        draw = ui.GetWindowDrawList()
        x, y = ui.GetWindowPos()
        y -= ui.GetScrollY()
        right = x + self.width - 18
        label((x + 53, y + 26), "场景物体", size=20)
        label((right, y + 26), str(len(c.bodies)), MUTED, 17, 1)
        draw.AddLine((x + 14, y + 52), (right + 4, y + 52), BORDER)
        ui.SetCursorPos((10, 60))
        list_h = max(76 if len(c.bodies) > 1 else 38, panel_h - details - controls - 70)
        ui.BeginChild("##objects", (0, list_h))
        # Keep the scrollbar's full range but only lay out visible rows.
        first = max(0, int(ui.GetScrollY() / 38) - 1)
        last = min(len(c.bodies), first + int(list_h / 38) + 3)
        if self.reveal is not None:
            index = c.bodies.index(self.reveal)
            if index * 38 < ui.GetScrollY() or index * 38 + 33 > ui.GetScrollY() + list_h:
                ui.SetScrollY(max(0.0, index * 38 - list_h / 2))
            self.reveal = None
        if first:
            ui.SetCursorPosY(first * 38)
        for i in range(first, last):
            item = c.bodies[i]
            ui.PushID(i)
            px, py = ui.GetCursorScreenPos()
            width = ui.GetContentRegionAvail()[0]
            ui.InvisibleButton("##select", (width - 36, 33))
            if ui.IsItemClicked():
                c.select(item)
                if ui.IsMouseDoubleClicked(0):
                    if not item.visible:
                        c.toggle_visibility(item)
                    self.focus(item)
            selected = item is c.selected
            row = ui.GetWindowDrawList()
            if selected or ui.IsItemHovered():
                row.AddRectFilled((px, py), (px + width, py + 33), TINT if selected else HOVER, 7)
            color = ui.IM_COL32(*(int(255 * v) for v in item.color), 255)
            row.AddCircleFilled((px + 16, py + 16), 5, color if item.visible else BORDER)
            ui.PushClipRect((px + 28, py), (px + width - 36, py + 33), True)
            label((px + 32, py + 16), item.name, BLUE if selected else INK if item.visible else MUTED)
            ui.PopClipRect()
            ui.SameLine(0, 0)
            if ui.InvisibleButton("##visible", (36, 33)):
                c.toggle_visibility(item)
            icon(
                "visible" if item.visible else "hidden",
                (px + width - 17, py + 16),
                BLUE if ui.IsItemHovered() else MUTED,
            )
            ui.PopID()
        if last < len(c.bodies):
            ui.SetCursorPosY(len(c.bodies) * 38 - 6)
            ui.Dummy((1, 1))
        ui.EndChild()
        if resolution:
            options = list(SPHERE_LEVELS)
            label((x + 18, y + 81 + list_h), "每球面数", size=17)
            ui.SetCursorPos((112, 66 + list_h))
            ui.SetNextItemWidth(132)
            changed, index = ui.Combo("##sphere_faces", options.index(faces),
                                      [f"{n:,} 面" for n in options])
            label((x + 18, y + 110 + list_h), "切换后暂停并重置所有球体", MUTED, 15)
            if changed:
                c.set_sphere_faces(options[index])
                self.reveal = None
                body = c.selected
            list_h += 58
        if has_iterations:
            sim = c.simulation
            label((x + 18, y + 81 + list_h), "物理子步", size=17)
            ui.SetCursorPos((112, 66 + list_h))
            ui.SetNextItemWidth(132)
            modes = (None, *SUBSTEPS)
            changed, index = ui.Combo("##substeps", modes.index(sim.substeps),
                                      [f"自动 · {sim.last_substeps} 步", *[f"{n} 步" for n in SUBSTEPS]])
            if changed:
                sim.substeps = modes[index]
            if ui.BeginItemTooltip():
                ui.TextUnformatted("自动模式根据相对速度细分时间步，减少高速穿透")
                ui.EndTooltip()
            list_h += 40
            label((x + 18, y + 81 + list_h), "VBD 迭代", size=17)
            if resolution:
                ui.SetCursorPos((176, 67 + list_h))
                changed, auto = ui.Checkbox("自动", sim.iteration_override is None)
                if changed:
                    sim.iterations = None if auto else sim.iterations
            ui.SetCursorPos((18, 100 + list_h))
            ui.SetNextItemWidth(226)
            changed, value = ui.SliderInt("##iterations", sim.iterations, 1, 64, "%d 轮")
            if changed:
                sim.iterations = min(64, max(1, value))
            if ui.BeginItemTooltip():
                ui.TextUnformatted("手动值为每个子步的轮数，自动模式会按子步数分配")
                ui.EndTooltip()
            list_h += 72
        if body:
            ui.SetCursorPos((10, 60 + list_h + 10))
            ui.Dummy((1, details - 10))
            self.details(body, x + 18, y + 70 + list_h, right)
        ui.End()

    def details(self, body, left, top, right):
        draw = ui.GetWindowDrawList()
        draw.AddLine((left - 4, top), (right + 4, top), BORDER)
        label((left, top + 24), "物体属性", size=19)
        label((right, top + 24), "动态" if body.dynamic else "静态", MUTED, 16, 1)
        for j, axis in enumerate("XYZ"):
            label((right - (2 - j) * 49, top + 52), axis, MUTED, 15, 1)
        vectors = [("质心 / m", body.center)]
        if body.dynamic:
            vectors.append(("速度 (m/s)", body.velocity))
        for i, (name, vector) in enumerate(vectors):
            cy = top + 76 + i * 29
            label((left, cy), name, MUTED, 15)
            for j, value in enumerate(vector):
                label(
                    (right - (2 - j) * 49, cy),
                    f"{value:.2f}" if abs(value) >= 0.005 else "0.00",
                    INK,
                    16,
                    1,
                )
        rows = [
            ("质量", f"{body.mass:.4g} kg" if body.dynamic else "固定"),
            ("顶点 / 三角面", f"{len(body.positions):,} / {len(body.faces):,}"),
        ]
        if body.tet_count is not None:
            rows.append(("四面体", f"{body.tet_count:,}"))
        if body.dynamic:
            rows.append(("硬度", STIFFNESS[body.stiffness]))
        rows.append(("表面", FINISH[body.finish]))
        for i, (name, value) in enumerate(rows):
            cy = top + 76 + 29 * len(vectors) + i * 26
            label((left, cy), name, MUTED, 16)
            label((right, cy), value, INK, 16, 1)

    def toolbar(self, width):
        c = self.c
        ui.SetNextWindowPos((width - 16, 16), pivot=(1, 0))
        ui.SetNextWindowSize((358, 52))
        ui.Begin("##tools", flags=FLAGS)
        ui.SetCursorPos((8, 8))
        if button(
            "pause" if c.playing else "play", "暂停  Space" if c.playing else "播放  Space", primary=True
        ):
            c.playing = not c.playing
        ui.SameLine(0, 4)
        if button("step", "单步  →", disabled=c.playing):
            c.single_step()
        ui.SameLine(0, 4)
        if button("reset", "重置场景  R"):
            c.reset()
            self.focus()
        for offset in (133, 229):
            x, y = ui.GetWindowPos()
            ui.GetWindowDrawList().AddLine((x + offset, y + 15), (x + offset, y + 37), BORDER)
        ui.SetCursorPos((142, 8))
        if button("mouse", "拖拽施力  M  ·  播放或单步时生效", c.interactive):
            c.toggle_interaction()
        ui.SameLine(0, 4)
        if button("finish", "切换所选物体的材质", disabled=c.selected is None):
            ui.OpenPopup("material")
        ui.SetNextWindowPos((width - 154, 74))
        ui.SetNextWindowSize((138, 0))
        if ui.BeginPopup("material"):
            if c.selected:
                self.material(c.selected)
            ui.EndPopup()
        ui.SetCursorPos((238, 8))
        if button("gravity", "重力  G", c.gravity):
            c.gravity = not c.gravity
        ui.SameLine(0, 2)
        if button("wire", "表面线框  W", c.wireframe):
            c.wireframe = not c.wireframe
        ui.SameLine(0, 2)
        if button("grid", "空间网格  H  ·  右键选择坐标面", c.grid):
            c.grid = not c.grid
        if ui.IsItemClicked(1):
            ui.OpenPopup("planes")
        ui.SetNextWindowPos((width - 154, 74))
        ui.SetNextWindowSize((138, 0))
        if ui.BeginPopup("planes"):
            ui.TextDisabled("网格平面")
            for plane in ("XZ", "XY", "YZ"):
                changed, enabled = ui.Checkbox(plane + " 平面", plane in c.planes)
                if changed:
                    (c.planes.add if enabled else c.planes.discard)(plane)
                    c.grid = True
            ui.EndPopup()
        ui.End()

    @staticmethod
    def material(body):
        if body.dynamic:
            ui.TextDisabled("弹性硬度")
            for key, text in STIFFNESS.items():
                if ui.RadioButton(text, body.stiffness == key):
                    body.stiffness = key
            ui.Separator()
        ui.TextDisabled("表面材质")
        for key, text in FINISH.items():
            if ui.RadioButton(text, body.finish == key):
                body.finish = key
