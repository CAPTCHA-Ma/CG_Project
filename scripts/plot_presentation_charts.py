"""Generate vector SVG figures for VBD comparison experiments."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path


FONT_FAMILY = "'Microsoft YaHei', 'PingFang SC', 'Segoe UI', Arial, sans-serif"
MONO_FONT = "'Cascadia Mono', 'Consolas', monospace"

BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"
TEXT_MAIN = "#0F172A"
TEXT_SUB = "#475569"
TEXT_MUTED = "#64748B"

C_RED = "#DC2626"
C_AMBER = "#D97706"
C_BLUE = "#2563EB"
C_CYAN = "#0891B2"
C_GREEN = "#059669"
C_PURPLE = "#7C3AED"
C_PINK = "#DB2777"
C_SLATE = "#475569"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


class SVG:
    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">',
            f'<rect width="{width}" height="{height}" fill="{BG}" rx="8"/>',
        ]

    def text(self, x: float, y: float, s: str, size: float = 13, color: str = TEXT_MAIN,
             weight: str = "normal", anchor: str = "start", mono: bool = False, rotate: float = 0):
        ff = MONO_FONT if mono else FONT_FAMILY
        tf = f' transform="rotate({rotate},{x:.1f},{y:.1f})"' if rotate else ""
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{ff}" font-size="{size}" '
            f'fill="{color}" font-weight="{weight}" text-anchor="{anchor}"{tf}>{esc(s)}</text>'
        )

    def rect(self, x: float, y: float, w: float, h: float, fill: str = "none",
             stroke: str = "none", sw: float = 1, rx: float = 0, opacity: float = 1.0):
        op = f' opacity="{opacity:.2f}"' if opacity < 1.0 else ""
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{rx}"{op}/>'
        )

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = GRID,
             sw: float = 1, dash: str = ""):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{da}/>'
        )

    def polyline(self, pts: list[tuple[float, float]], stroke: str, sw: float = 2.4,
                 dash: str = "", fill: str = "none"):
        if len(pts) < 2:
            return
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<polyline points="{pstr}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{da}/>'
        )

    def circle(self, cx: float, cy: float, r: float, fill: str, stroke: str = BG, sw: float = 1.2):
        self.parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def save(self, path: Path):
        self.parts.append("</svg>")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts), encoding="utf8")


def draw_header(svg: SVG, title: str, subtitle: str):
    svg.text(32, 34, title, size=18, weight="bold", color=TEXT_MAIN)
    svg.text(32, 55, subtitle, size=12, color=TEXT_SUB)


def plot_fig1_stability_heatmap(data_dir: Path, out_dir: Path):
    rows = list(csv.DictReader((data_dir / "exp1_stability_grid.csv").open(encoding="utf8")))
    dts = ["1/20", "1/30", "1/60", "1/120", "1/240", "1/480"]
    stiffs = [
        ("soft", "35 / 140"),
        ("standard", "120 / 480"),
        ("firm", "480 / 1920"),
        ("stiff", "2k / 8k"),
        ("very_stiff", "10k / 40k"),
    ]
    methods = [
        ("explicit", "Explicit Euler"),
        ("xpbd_zero", "XPBD (c = 0, 5 iters)"),
        ("vbd_iter5", "VBD (5 iters)"),
    ]
    lookup = {(r["method"], r["stiffness_label"], r["dt_label"]): r for r in rows}

    svg = SVG(1200, 445)
    draw_header(
        svg,
        "时间步长与刚度稳定性边界对比",
        "80 四面体软球自由落体（0.65 s），行标签为 μ / λ，单元格标注最小体积比 V/V₀ 或发散步数",
    )

    cell_w, cell_h = 54, 48
    panel_w = 345
    top_y = 112

    for p_idx, (mkey, mtitle) in enumerate(methods):
        px = 115 + p_idx * (panel_w + 30)
        svg.text(px + (len(dts) * cell_w) / 2, 86, mtitle, size=14, weight="bold",
                 color=TEXT_MAIN, anchor="middle")

        for c_idx, dt_lbl in enumerate(dts):
            cx = px + c_idx * cell_w
            svg.text(cx + cell_w / 2, top_y - 6, dt_lbl, size=11, color=TEXT_SUB, anchor="middle", mono=True)

        for r_idx, (skey, slbl) in enumerate(stiffs):
            ry = top_y + r_idx * cell_h
            if p_idx == 0:
                svg.text(px - 10, ry + 28, slbl, size=11, color=TEXT_MAIN, anchor="end", mono=True)

            for c_idx, dt_lbl in enumerate(dts):
                cx = px + c_idx * cell_w
                r = lookup[(mkey, skey, dt_lbl)]
                st = r["status"]
                if st == "exploded":
                    fill, tc = "#FEE2E2", "#991B1B"
                    txt1, txt2 = "发散", f"s={r['blowup_step']}"
                elif st == "degraded":
                    fill, tc = "#FEF3C7", "#92400E"
                    v = float(r["min_volume_ratio"])
                    txt1, txt2 = "退化", f"{v:.2f}"
                else:
                    fill, tc = "#DCFCE7", "#065F46"
                    v = float(r["min_volume_ratio"])
                    txt1, txt2 = "稳定", f"{v:.2f}"
                svg.rect(cx + 2, ry + 2, cell_w - 4, cell_h - 4, fill=fill, stroke=BG, sw=1.5, rx=4)
                svg.text(cx + cell_w / 2, ry + 21, txt1, size=11, weight="bold", color=tc, anchor="middle")
                svg.text(cx + cell_w / 2, ry + 36, txt2, size=10, color=tc, anchor="middle", mono=True)

        svg.text(px + (len(dts) * cell_w) / 2, top_y + len(stiffs) * cell_h + 22,
                 "Δt (s)", size=11.5, color=TEXT_SUB, anchor="middle")

    svg.text(32, top_y + len(stiffs) * cell_h / 2, "μ / λ", size=12, color=TEXT_SUB, anchor="middle", rotate=-90)

    ly = 412
    for idx, (fill, tc, lbl) in enumerate([
        ("#DCFCE7", "#065F46", "稳定（min J > 0 且 V/V₀ ≥ 0.65）"),
        ("#FEF3C7", "#92400E", "退化（min J ≤ 0 或 V/V₀ < 0.65）"),
        ("#FEE2E2", "#991B1B", "发散（非有限值或 |x| > 50）"),
    ]):
        lx = 115 + idx * 335
        svg.rect(lx, ly - 11, 16, 13, fill=fill, stroke=tc, sw=1, rx=3)
        svg.text(lx + 22, ly, lbl, size=11.5, color=TEXT_SUB)

    svg.save(out_dir / "fig1_stability_heatmap.svg")


def plot_fig2_drop_comparison(data_dir: Path, out_dir: Path):
    data = json.loads((data_dir / "exp1_solver_comparison.json").read_text(encoding="utf8"))["drop_dt30"]
    series = data["series"]
    dt = data["dt"]
    max_t = (data["frames"] - 1) * dt

    curves = [
        ("explicit", "Explicit Euler", C_RED, "5,3"),
        ("xpbd_c0", "XPBD (c = 0, 5 iters)", C_BLUE, "6,3"),
        ("vbd_iter2", "VBD (2 iters)", C_CYAN, "3,2"),
        ("vbd_iter5", "VBD (5 iters)", C_GREEN, ""),
    ]

    svg = SVG(1200, 470)
    draw_header(
        svg,
        "大时间步长自由落体对比（Δt = 1/30 s）",
        "320 四面体软球，μ = 480，λ = 1920，初始高度 2.6 m，地面刚度 k = 1800",
    )

    ax, ay, aw, ah = 80, 102, 490, 280
    svg.rect(ax, ay, aw, ah, fill=PANEL_BG, stroke=BORDER, sw=1)
    svg.text(ax + aw / 2, ay - 10, "(a) 质心高度", size=13.5, weight="bold", anchor="middle")

    y_min, y_max = 0.0, 2.8
    for yv in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        py = ay + ah - (yv - y_min) / (y_max - y_min) * ah
        svg.line(ax, py, ax + aw, py, GRID)
        svg.text(ax - 8, py + 4, f"{yv:.1f}", size=10.5, color=TEXT_MUTED, anchor="end", mono=True)
    for tv in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        if tv <= max_t + 1e-6:
            px = ax + (tv / max_t) * aw
            svg.line(px, ay, px, ay + ah, GRID)
            svg.text(px, ay + ah + 17, f"{tv:.1f}", size=10.5, color=TEXT_MUTED, anchor="middle", mono=True)
    svg.text(ax - 44, ay + ah / 2, "质心高度 Y (m)", size=12, color=TEXT_SUB, anchor="middle", rotate=-90)
    svg.text(ax + aw / 2, ay + ah + 36, "时间 t (s)", size=12, color=TEXT_SUB, anchor="middle")

    for key, _, col, dash in curves:
        pts = []
        for r in series[key]:
            if r["finite"] and r["com_y"] is not None:
                px = ax + (r["time_s"] / max_t) * aw
                py = ay + ah - (max(y_min, min(y_max, r["com_y"])) - y_min) / (y_max - y_min) * ah
                pts.append((px, py))
        svg.polyline(pts, col, sw=2.5 if key == "vbd_iter5" else 2.0, dash=dash)
        if key == "explicit" and pts:
            ex, ey = pts[-1]
            svg.circle(ex, ey, 4.5, C_RED)
            svg.text(ex + 8, ey + 4, "发散 (t = 0.27 s)", size=10.5, color=C_RED)

    bx, by, bw, bh = 665, 102, 490, 280
    svg.rect(bx, by, bw, bh, fill=PANEL_BG, stroke=BORDER, sw=1)
    svg.text(bx + bw / 2, by - 10, "(b) 总体积比 V / V₀", size=13.5, weight="bold", anchor="middle")

    v_min, v_max = 0.50, 1.08
    for vv in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        py = by + bh - (vv - v_min) / (v_max - v_min) * bh
        svg.line(bx, py, bx + bw, py, GRID if vv != 1.0 else "#94A3B8", dash="" if vv != 1.0 else "4,3")
        svg.text(bx - 8, py + 4, f"{vv:.1f}", size=10.5, color=TEXT_MUTED, anchor="end", mono=True)
    for tv in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        if tv <= max_t + 1e-6:
            px = bx + (tv / max_t) * bw
            svg.line(px, by, px, by + bh, GRID)
            svg.text(px, by + bh + 17, f"{tv:.1f}", size=10.5, color=TEXT_MUTED, anchor="middle", mono=True)
    svg.text(bx - 44, by + bh / 2, "体积比 V / V₀", size=12, color=TEXT_SUB, anchor="middle", rotate=-90)
    svg.text(bx + bw / 2, by + bh + 36, "时间 t (s)", size=12, color=TEXT_SUB, anchor="middle")

    for key, _, col, dash in curves:
        pts = []
        for r in series[key]:
            if r["finite"] and r["volume_ratio"] is not None:
                vr = max(v_min, min(v_max, r["volume_ratio"]))
                px = bx + (r["time_s"] / max_t) * bw
                py = by + bh - (vr - v_min) / (v_max - v_min) * bh
                pts.append((px, py))
        svg.polyline(pts, col, sw=2.5 if key == "vbd_iter5" else 2.0, dash=dash)

    ly = 448
    for idx, (_, lbl, col, dash) in enumerate(curves):
        lx = 155 + idx * 245
        svg.line(lx, ly - 4, lx + 26, ly - 4, col, sw=2.6, dash=dash)
        svg.text(lx + 32, ly, lbl, size=11.5, color=TEXT_MAIN)

    svg.save(out_dir / "fig2_drop_comparison.svg")


def plot_fig3_scrambled_recovery(data_dir: Path, out_dir: Path):
    d = json.loads((data_dir / "exp2_scrambled_recovery.json").read_text(encoding="utf8"))

    svg = SVG(1200, 470)
    draw_header(
        svg,
        "极端初态几何恢复过程对比",
        "Δt = 1/60 s，μ = 480，λ = 1920，VBD 关闭翻转下界限制（min_j = None）",
    )

    traces = [
        ("XPBD（随机噪点球）", d["random_noise"]["methods"]["xpbd"]["series"], C_BLUE, "6,3"),
        ("VBD（随机噪点球，320T）", d["random_noise"]["methods"]["vbd"]["series"], C_GREEN, ""),
        ("VBD（二维压扁球，320T）", d["collapsed_plane"]["methods"]["vbd"]["series"], C_CYAN, "3,2"),
        ("VBD（随机噪点触须球，1280T）", d["tentacle_noise"]["methods"]["vbd"]["series"], C_PINK, ""),
    ]

    max_f = 120

    ax, ay, aw, ah = 82, 102, 490, 280
    svg.rect(ax, ay, aw, ah, fill=PANEL_BG, stroke=BORDER, sw=1)
    svg.text(ax + aw / 2, ay - 10, "(a) SO(3) 对齐形状误差（RMSE / R）", size=13.5, weight="bold", anchor="middle")
    for yv in (0, 30, 60, 90, 120, 150):
        py = ay + ah - (yv / 150.0) * ah
        svg.line(ax, py, ax + aw, py, GRID)
        svg.text(ax - 8, py + 4, f"{yv}%", size=10.5, color=TEXT_MUTED, anchor="end", mono=True)
    for fv in (0, 20, 40, 60, 80, 100, 120):
        px = ax + (fv / max_f) * aw
        svg.line(px, ay, px, ay + ah, GRID)
        svg.text(px, ay + ah + 17, str(fv), size=10.5, color=TEXT_MUTED, anchor="middle", mono=True)
    svg.text(ax - 48, ay + ah / 2, "RMSE / R (%)", size=12, color=TEXT_SUB, anchor="middle", rotate=-90)
    svg.text(ax + aw / 2, ay + ah + 36, "帧数", size=12, color=TEXT_SUB, anchor="middle")

    for _, ser, col, dash in traces:
        pts = []
        for r in ser:
            if r["frame"] > max_f or not r["finite"] or r["rmse_pct_radius"] is None:
                continue
            px = ax + (r["frame"] / max_f) * aw
            py = ay + ah - (min(150.0, r["rmse_pct_radius"]) / 150.0) * ah
            pts.append((px, py))
        svg.polyline(pts, col, sw=2.4, dash=dash)

    bx, by, bw, bh = 665, 102, 490, 280
    svg.rect(bx, by, bw, bh, fill=PANEL_BG, stroke=BORDER, sw=1)
    svg.text(bx + bw / 2, by - 10, "(b) 翻转四面体占比（J ≤ 0）", size=13.5, weight="bold", anchor="middle")
    for yv in (0, 10, 20, 30, 40, 50, 60):
        py = by + bh - (yv / 60.0) * bh
        svg.line(bx, py, bx + bw, py, GRID)
        svg.text(bx - 8, py + 4, f"{yv}%", size=10.5, color=TEXT_MUTED, anchor="end", mono=True)
    for fv in (0, 20, 40, 60, 80, 100, 120):
        px = bx + (fv / max_f) * bw
        svg.line(px, by, px, by + bh, GRID)
        svg.text(px, by + bh + 17, str(fv), size=10.5, color=TEXT_MUTED, anchor="middle", mono=True)
    svg.text(bx - 44, by + bh / 2, "翻转单元占比 (%)", size=12, color=TEXT_SUB, anchor="middle", rotate=-90)
    svg.text(bx + bw / 2, by + bh + 36, "帧数", size=12, color=TEXT_SUB, anchor="middle")

    for _, ser, col, dash in traces:
        pts = []
        for r in ser:
            if r["frame"] > max_f:
                continue
            px = bx + (r["frame"] / max_f) * bw
            py = by + bh - (min(60.0, r["inverted_pct"]) / 60.0) * bh
            pts.append((px, py))
        svg.polyline(pts, col, sw=2.4, dash=dash)

    ly = 448
    for idx, (lbl, _, col, dash) in enumerate(traces):
        lx = 75 + idx * 278
        svg.line(lx, ly - 4, lx + 24, ly - 4, col, sw=2.6, dash=dash)
        svg.text(lx + 30, ly, lbl, size=11, color=TEXT_MAIN)

    svg.save(out_dir / "fig3_scrambled_recovery.svg")


def plot_fig4_energy_descent(data_dir: Path, out_dir: Path):
    d = json.loads((data_dir / "exp3_energy_convergence.json").read_text(encoding="utf8"))
    hist30 = d["descent_dt30"]["history"]
    hist60 = d["descent_dt60"]["history"]
    runs = d["iteration_study"]["runs"]

    svg = SVG(1200, 460)
    draw_header(
        svg,
        "VBD 增量势能下降与迭代次数收敛分析",
        "320 四面体软球，μ = 480，λ = 1920；参考极小值 E* 由 200 轮迭代计算",
    )

    ax, ay, aw, ah = 86, 102, 488, 275
    svg.rect(ax, ay, aw, ah, fill=PANEL_BG, stroke=BORDER, sw=1)
    svg.text(ax + aw / 2, ay - 10, "(a) 单步相对能量差 (E - E*) / (E₀ - E*)", size=13.5, weight="bold", anchor="middle")

    log_min, log_max = -3.0, 0.2
    for lv in (-3, -2, -1, 0):
        py = ay + ah - (lv - log_min) / (log_max - log_min) * ah
        svg.line(ax, py, ax + aw, py, GRID)
        svg.text(ax - 8, py + 4, f"10^{lv}", size=10.5, color=TEXT_MUTED, anchor="end", mono=True)
    for iv in (0, 5, 10, 15, 20, 25, 30):
        px = ax + (iv / 30.0) * aw
        svg.line(px, ay, px, ay + ah, GRID)
        svg.text(px, ay + ah + 17, str(iv), size=10.5, color=TEXT_MUTED, anchor="middle", mono=True)
    svg.text(ax - 48, ay + ah / 2, "相对能量差（对数）", size=11.5, color=TEXT_SUB, anchor="middle", rotate=-90)
    svg.text(ax + aw / 2, ay + ah + 36, "迭代次数", size=12, color=TEXT_SUB, anchor="middle")

    for hist, col, dash in [
        (hist30, C_GREEN, ""),
        (hist60, C_BLUE, "5,3"),
    ]:
        pts = []
        for h in hist:
            lg = max(log_min, min(log_max, math.log10(max(h["rel_gap"], 1e-6))))
            px = ax + (h["iteration"] / 30.0) * aw
            py = ay + ah - (lg - log_min) / (log_max - log_min) * ah
            pts.append((px, py))
        svg.polyline(pts, col, sw=2.5, dash=dash)
        for idx in (0, 1, 2, 5, 10, 20, 30):
            svg.circle(pts[idx][0], pts[idx][1], 3.5, col)

    svg.line(ax + 345, ay + 24, ax + 370, ay + 24, C_GREEN, sw=2.5)
    svg.text(ax + 376, ay + 28, "Δt = 1/30 s", size=11, color=TEXT_MAIN)
    svg.line(ax + 345, ay + 44, ax + 370, ay + 44, C_BLUE, sw=2.4, dash="5,3")
    svg.text(ax + 376, ay + 48, "Δt = 1/60 s", size=11, color=TEXT_MAIN)

    bx, by, bw, bh = 665, 102, 488, 275
    svg.rect(bx, by, bw, bh, fill=PANEL_BG, stroke=BORDER, sw=1)
    svg.text(bx + bw / 2, by - 10, "(b) 不同迭代次数下的保形性与耗时（Δt = 1/60 s）", size=13.5, weight="bold", anchor="middle")

    ks = ["1", "2", "5", "10", "20"]
    for yv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        py = by + bh - yv * bh
        svg.line(bx, py, bx + bw, py, GRID)
        svg.text(bx - 8, py + 4, f"{yv:.1f}", size=10.5, color=TEXT_MUTED, anchor="end", mono=True)
    svg.text(bx - 42, by + bh / 2, "最小体积比 / min J", size=11.5, color=TEXT_SUB, anchor="middle", rotate=-90)
    svg.text(bx + bw / 2, by + bh + 36, "迭代次数 k（括号内为 CPU 单步耗时）", size=11.5, color=TEXT_SUB, anchor="middle")

    group_w = bw / len(ks)
    bar_w = 26
    for idx, k in enumerate(ks):
        info = runs[k]
        gx = bx + idx * group_w + group_w / 2
        v_h = info["min_volume_ratio"] * bh
        j_h = info["min_J"] * bh
        svg.rect(gx - bar_w - 3, by + bh - v_h, bar_w, v_h, fill=C_GREEN, rx=3)
        svg.rect(gx + 3, by + bh - j_h, bar_w, j_h, fill=C_CYAN, rx=3)
        svg.text(gx - bar_w / 2 - 3, by + bh - v_h - 6, f"{info['min_volume_ratio']:.2f}", size=9.8, color=C_GREEN, weight="bold", anchor="middle", mono=True)
        svg.text(gx + bar_w / 2 + 3, by + bh - j_h - 6, f"{info['min_J']:.2f}", size=9.8, color=C_CYAN, weight="bold", anchor="middle", mono=True)
        svg.text(gx, by + bh + 17, f"k={k} ({info['mean_step_ms']:.1f}ms)", size=10, color=TEXT_MAIN, anchor="middle", mono=True)

    svg.rect(bx + 18, by + 14, 14, 12, fill=C_GREEN, rx=2)
    svg.text(bx + 38, by + 24, "最小体积比 V/V₀", size=11, color=TEXT_MAIN)
    svg.rect(bx + 150, by + 14, 14, 12, fill=C_CYAN, rx=2)
    svg.text(bx + 170, by + 24, "最小雅可比 min J", size=11, color=TEXT_MAIN)

    svg.save(out_dir / "fig4_energy_descent.svg")


def plot_fig5_graph_coloring(data_dir: Path, out_dir: Path):
    rows = json.loads((data_dir / "exp4_graph_coloring.json").read_text(encoding="utf8"))
    hero = next(r for r in rows if r["key"] == "tentacle_320")

    svg = SVG(1200, 455)
    draw_header(
        svg,
        "图着色批次统计",
        "Welsh-Powell 贪心顶点着色，所有网格冲突四面体数均为 0",
    )

    ax, ay, aw, ah = 86, 102, 490, 275
    svg.rect(ax, ay, aw, ah, fill=PANEL_BG, stroke=BORDER, sw=1)
    svg.text(ax + aw / 2, ay - 10, "(a) 各网格颜色数 K", size=13.5, weight="bold", anchor="middle")

    max_k = 12
    for kv in (0, 3, 6, 9, 12):
        py = ay + ah - (kv / max_k) * ah
        svg.line(ax, py, ax + aw, py, GRID)
        svg.text(ax - 8, py + 4, str(kv), size=10.5, color=TEXT_MUTED, anchor="end", mono=True)
    svg.text(ax - 42, ay + ah / 2, "颜色数 K", size=12, color=TEXT_SUB, anchor="middle", rotate=-90)

    short_labels = ["光滑球\n80T", "光滑球\n320T", "光滑球\n1280T", "触须球\n1280T", "触须球\n5120T"]
    gw = aw / len(rows)
    for idx, (r, slbl) in enumerate(zip(rows, short_labels)):
        gx = ax + idx * gw + gw / 2
        bh_k = (r["num_colors"] / max_k) * ah
        col = C_PINK if r["key"] == "tentacle_320" else (C_PURPLE if "tentacle" in r["key"] else C_BLUE)
        svg.rect(gx - 22, ay + ah - bh_k, 44, bh_k, fill=col, rx=4)
        svg.text(gx, ay + ah - bh_k - 7, f"K={r['num_colors']}", size=11, weight="bold", color=col, anchor="middle", mono=True)
        l1, l2 = slbl.split("\n")
        svg.text(gx, ay + ah + 17, l1, size=10.5, color=TEXT_MAIN, anchor="middle")
        svg.text(gx, ay + ah + 32, l2, size=10, color=TEXT_MUTED, anchor="middle", mono=True)

    bx, by, bw, bh = 665, 102, 495, 275
    svg.rect(bx, by, bw, bh, fill=PANEL_BG, stroke=BORDER, sw=1)
    svg.text(bx + bw / 2, by - 10, "(b) 320 基面触须球单球各颜色组顶点数", size=13.5, weight="bold", anchor="middle")

    sizes = hero["batch_sizes"]
    max_s = 1000
    for sv in (0, 250, 500, 750, 1000):
        py = by + bh - (sv / max_s) * bh
        svg.line(bx, py, bx + bw, py, GRID)
        svg.text(bx - 8, py + 4, str(sv), size=10.5, color=TEXT_MUTED, anchor="end", mono=True)
    svg.text(bx - 48, by + bh / 2, "顶点数", size=12, color=TEXT_SUB, anchor="middle", rotate=-90)
    svg.text(bx + bw / 2, by + bh + 36, "颜色组编号", size=12, color=TEXT_SUB, anchor="middle")

    palette = [C_RED, C_BLUE, C_GREEN, C_AMBER, C_PURPLE, C_CYAN, C_PINK, "#65A30D", "#EA580C"]
    bgw = bw / len(sizes)
    for cid, cnt in enumerate(sizes):
        gx = bx + cid * bgw + bgw / 2
        h = (cnt / max_s) * bh
        col = palette[cid % len(palette)]
        svg.rect(gx - 17, by + bh - h, 34, h, fill=col, rx=3)
        svg.text(gx, by + bh - h - 6, str(cnt), size=10, weight="bold", color=col, anchor="middle", mono=True)
        svg.text(gx, by + bh + 17, f"C{cid}", size=10.5, color=TEXT_MAIN, anchor="middle", mono=True)

    svg.save(out_dir / "fig5_graph_coloring.svg")


def plot_fig6_gpu_scaling(data_dir: Path, repo_root: Path, out_dir: Path):
    batch_csv = repo_root / "docs/role2_batch_results.csv"
    batch_rows = list(csv.DictReader(batch_csv.open(encoding="utf8")))
    lookup = {(int(r["balls"]), int(r["faces"]), r["mode"]): r for r in batch_rows}

    gpu_json_path = data_dir / "exp5_cpu_vs_gpu.json"
    gpu_data = json.loads(gpu_json_path.read_text(encoding="utf8")) if gpu_json_path.is_file() else None

    svg = SVG(1200, 470)
    draw_header(
        svg,
        "GPU 加速比与多软体合批优化对比",
        "左：单网格 CPU (float64) 与 CUDA (float32) 加速比（RTX 4070 SUPER）；右：多球整步耗时（RTX 4060 Laptop，80 面/球）",
    )

    ax, ay, aw, ah = 84, 102, 490, 280
    svg.rect(ax, ay, aw, ah, fill=PANEL_BG, stroke=BORDER, sw=1)
    if gpu_data is not None:
        srows = gpu_data["single_mesh"]
        chosen = [r for r in srows if r["name"] in (
            "sphere_320", "sphere_1280", "tentacle_320", "grid_15", "grid_20", "grid_25"
        )]
        svg.text(ax + aw / 2, ay - 10, "(a) 单网格 CPU / CUDA 加速比（5 iters）", size=13.5, weight="bold", anchor="middle")
        max_sp = 550.0
        for yv in (0, 100, 200, 300, 400, 500):
            py = ay + ah - (yv / max_sp) * ah
            svg.line(ax, py, ax + aw, py, GRID)
            svg.text(ax - 8, py + 4, f"{yv}×", size=10.5, color=TEXT_MUTED, anchor="end", mono=True)
        svg.text(ax - 46, ay + ah / 2, "加速比", size=12, color=TEXT_SUB, anchor="middle", rotate=-90)

        gw = aw / len(chosen)
        for idx, r in enumerate(chosen):
            gx = ax + idx * gw + gw / 2
            bh_sp = (r["speedup_x"] / max_sp) * ah
            col = C_PINK if r["name"] == "tentacle_320" else C_GREEN
            svg.rect(gx - 21, ay + ah - bh_sp, 42, bh_sp, fill=col, rx=3)
            svg.text(gx, ay + ah - bh_sp - 7, f"{r['speedup_x']:.1f}×", size=10.5, weight="bold", color=col, anchor="middle", mono=True)
            lbl_short = r["name"].replace("sphere_", "球").replace("tentacle_", "触须").replace("grid_", "网格")
            svg.text(gx, ay + ah + 16, lbl_short, size=10, color=TEXT_MAIN, anchor="middle")
            t_lbl = f"{r['tets']/1000:.1f}kT" if r["tets"] >= 1000 else f"{r['tets']}T"
            svg.text(gx, ay + ah + 31, t_lbl, size=9.5, color=TEXT_MUTED, anchor="middle", mono=True)

    bx, by, bw, bh = 665, 102, 495, 280
    svg.rect(bx, by, bw, bh, fill=PANEL_BG, stroke=BORDER, sw=1)
    svg.text(bx + bw / 2, by - 10, "(b) 多球场景整步耗时（含碰撞，对数坐标）", size=13.5, weight="bold", anchor="middle")

    balls_list = [3, 10, 20, 50]
    log_min, log_max = 0.3, 3.25
    for val in (3, 10, 30, 100, 300, 1000):
        lv = math.log10(val)
        py = by + bh - (lv - log_min) / (log_max - log_min) * bh
        svg.line(bx, py, bx + bw, py, GRID)
        svg.text(bx - 8, py + 4, f"{val}", size=10.5, color=TEXT_MUTED, anchor="end", mono=True)

    py_60 = by + bh - (math.log10(16.67) - log_min) / (log_max - log_min) * bh
    svg.line(bx, py_60, bx + bw, py_60, C_RED, sw=1.4, dash="5,4")
    svg.text(bx + bw - 6, py_60 - 6, "16.67 ms (60 Hz)", size=10, color=C_RED, anchor="end", mono=True)

    svg.text(bx - 46, by + bh / 2, "耗时 (ms)", size=12, color=TEXT_SUB, anchor="middle", rotate=-90)
    svg.text(bx + bw / 2, by + bh + 36, "球数", size=12, color=TEXT_SUB, anchor="middle")

    gw = bw / len(balls_list)
    modes = [("reference", "Reference", C_SLATE), ("batch", "Batch", C_AMBER), ("fused", "Fused", C_GREEN)]
    bw_bar = 25
    for idx, b in enumerate(balls_list):
        gx = bx + idx * gw + gw / 2
        for m_idx, (mkey, _, col) in enumerate(modes):
            ms = float(lookup[(b, 80, mkey)]["mean_ms"])
            lv = math.log10(max(ms, 10 ** log_min))
            h = (lv - log_min) / (log_max - log_min) * bh
            x0 = gx + (m_idx - 1) * (bw_bar + 4) - bw_bar / 2
            svg.rect(x0, by + bh - h, bw_bar, h, fill=col, rx=3)
            svg.text(x0 + bw_bar / 2, by + bh - h - 5, f"{ms:.1f}" if ms < 100 else f"{ms:.0f}",
                     size=9.2, weight="bold", color=col, anchor="middle", mono=True)
        svg.text(gx, by + bh + 17, f"{b}", size=11, color=TEXT_MAIN, anchor="middle", mono=True)

    ly = 448
    for idx, (_, lbl, col) in enumerate(modes):
        lx = 740 + idx * 130
        svg.rect(lx, ly - 10, 14, 11, fill=col, rx=2)
        svg.text(lx + 20, ly, lbl, size=11.5, color=TEXT_MAIN)

    svg.save(out_dir / "fig6_gpu_scaling.svg")


def plot_fig7_hero_and_stiffness(repo_root: Path, out_dir: Path,
                                 quality_csv: Path | None = None,
                                 comp900_csv: Path | None = None):
    qpath = quality_csv or (repo_root / "outputs/stiffness/full_flex/quality.csv")
    if qpath.is_file():
        qrows = list(csv.DictReader(qpath.open(encoding="utf8")))
        svg = SVG(1200, 455)
        draw_header(
            svg,
            "216 颗触须球长序列仿真监测（1,260 帧）",
            "分区刚度 C 组（球芯 40/600，触须 12/180），共 899,640 顶点、1,105,920 四面体",
        )
        max_f = int(qrows[-1]["frame"])

        ax, ay, aw, ah = 82, 102, 490, 275
        svg.rect(ax, ay, aw, ah, fill=PANEL_BG, stroke=BORDER, sw=1)
        svg.text(ax + aw / 2, ay - 10, "(a) 总体积比 V/V₀ 与全局最小 J", size=13.5, weight="bold", anchor="middle")
        for yv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            py = ay + ah - yv * ah
            svg.line(ax, py, ax + aw, py, GRID)
            svg.text(ax - 8, py + 4, f"{yv:.1f}", size=10.5, color=TEXT_MUTED, anchor="end", mono=True)
        py_lim = ay + ah - 0.10 * ah
        svg.line(ax, py_lim, ax + aw, py_lim, C_RED, sw=1.2, dash="4,3")
        svg.text(ax + aw - 6, py_lim - 6, "min_j = 0.10", size=10, color=C_RED, anchor="end", mono=True)

        for fv in (0, 300, 600, 900, 1260):
            px = ax + (fv / max_f) * aw
            svg.line(px, ay, px, ay + ah, GRID)
            svg.text(px, ay + ah + 17, str(fv), size=10.5, color=TEXT_MUTED, anchor="middle", mono=True)
        svg.text(ax - 44, ay + ah / 2, "V/V₀ 与 min J", size=11.5, color=TEXT_SUB, anchor="middle", rotate=-90)
        svg.text(ax + aw / 2, ay + ah + 36, "帧号", size=12, color=TEXT_SUB, anchor="middle")

        stride = max(1, len(qrows) // 320)
        vol_pts, j_pts = [], []
        for r in qrows[::stride]:
            f = int(r["frame"])
            px = ax + (f / max_f) * aw
            vol_pts.append((px, ay + ah - min(1.05, float(r["volume_ratio"])) * ah))
            j_pts.append((px, ay + ah - min(1.05, float(r["min_J"])) * ah))
        svg.polyline(vol_pts, C_GREEN, sw=2.3)
        svg.polyline(j_pts, C_BLUE, sw=2.0)

        svg.line(ax + 315, ay + 48, ax + 340, ay + 48, C_GREEN, sw=2.5)
        svg.text(ax + 346, ay + 52, "总体积比 V/V₀", size=11, color=TEXT_MAIN)
        svg.line(ax + 315, ay + 68, ax + 340, ay + 68, C_BLUE, sw=2.2)
        svg.text(ax + 346, ay + 72, "全局最小 J", size=11, color=TEXT_MAIN)

        bx, by, bw, bh = 665, 102, 495, 275
        svg.rect(bx, by, bw, bh, fill=PANEL_BG, stroke=BORDER, sw=1)
        svg.text(bx + bw / 2, by - 10, "(b) CuPy 显存池占用与在场球数", size=13.5, weight="bold", anchor="middle")
        max_pool = 2100.0
        for mv in (0, 500, 1000, 1500, 2000):
            py = by + bh - (mv / max_pool) * bh
            svg.line(bx, py, bx + bw, py, GRID)
            svg.text(bx - 8, py + 4, f"{mv}", size=10.5, color=TEXT_MUTED, anchor="end", mono=True)
        for fv in (0, 300, 600, 900, 1260):
            px = bx + (fv / max_f) * bw
            svg.line(px, by, px, by + bh, GRID)
            svg.text(px, by + bh + 17, str(fv), size=10.5, color=TEXT_MUTED, anchor="middle", mono=True)
        svg.text(bx - 48, by + bh / 2, "显存池 (MiB)", size=11.5, color=TEXT_SUB, anchor="middle", rotate=-90)
        svg.text(bx + bw / 2, by + bh + 36, "帧号", size=12, color=TEXT_SUB, anchor="middle")

        pool_pts, act_pts = [], []
        for r in qrows[::stride]:
            f = int(r["frame"])
            px = bx + (f / max_f) * bw
            pool_pts.append((px, by + bh - (float(r["pool_MiB"]) / max_pool) * bh))
            act_pts.append((px, by + bh - (int(r["active"]) / 240.0) * bh))
        svg.polyline(act_pts, C_AMBER, sw=2.0, dash="5,3")
        svg.polyline(pool_pts, C_PURPLE, sw=2.4)

        svg.line(bx + 20, by + 24, bx + 45, by + 24, C_PURPLE, sw=2.5)
        svg.text(bx + 51, by + 28, "CuPy 显存池 (MiB)", size=11, color=TEXT_MAIN)
        svg.line(bx + 20, by + 44, bx + 45, by + 44, C_AMBER, sw=2.1, dash="5,3")
        svg.text(bx + 51, by + 48, "在场球数（归一化至 240）", size=11, color=TEXT_MAIN)

        svg.save(out_dir / "fig7_hero_quality.svg")

    cpath = comp900_csv or (repo_root / "outputs/stiffness/comparison_900.csv")
    if cpath.is_file():
        crows = list(csv.DictReader(cpath.open(encoding="utf8")))
        svg = SVG(1200, 405)
        draw_header(
            svg,
            "216 颗触须球分区刚度消融对比（第 900 帧）",
            "A：均匀 120/480；B：均匀 40/600；C：球芯 40/600、触须 12/180",
        )
        metrics = [
            ("最高球心高度 (m)", "max_center_z", 16.0, "m"),
            ("首批触须弯曲角 P95 (°)", "first_bend_p95_deg", 55.0, "°"),
            ("壶壁最大负距离嵌入 (cm)", "deepest_wall_penetration_m", 18.0, "cm"),
            ("最近邻球心间距中位数 (m)", "median_nearest_m", 1.35, "m"),
        ]
        labels = [("vbd_spread", "A 组", C_SLATE), ("full_uniform", "B 组", C_AMBER), ("full_flex", "C 组", C_PINK)]
        rmap = {r["shot"]: r for r in crows}

        pw = 250
        for p_idx, (mtitle, mcol, ymax, unit) in enumerate(metrics):
            px = 58 + p_idx * (pw + 36)
            py, ph = 104, 240
            svg.rect(px, py, pw, ph, fill=PANEL_BG, stroke=BORDER, sw=1)
            svg.text(px + pw / 2, py - 10, mtitle, size=12.5, weight="bold", color=TEXT_MAIN, anchor="middle")

            gw = pw / 3
            for b_idx, (skey, blbl, col) in enumerate(labels):
                val = float(rmap[skey][mcol])
                if unit == "cm":
                    val *= 100.0
                h = min(1.0, val / ymax) * (ph - 26)
                gx = px + b_idx * gw + gw / 2
                svg.rect(gx - 21, py + ph - h, 42, h, fill=col, rx=3)
                fmt = f"{val:.1f}" if unit != "m" or val > 2 else f"{val:.2f}"
                svg.text(gx, py + ph - h - 7, f"{fmt}{unit}", size=10.5, weight="bold", color=col, anchor="middle", mono=True)
                svg.text(gx, py + ph + 19, blbl, size=11, color=TEXT_MAIN, anchor="middle")

        svg.save(out_dir / "fig8_regional_stiffness.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("docs/report_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/report_data/charts"))
    parser.add_argument("--quality-csv", type=Path, default=None)
    parser.add_argument("--comp900-csv", type=Path, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_stability_heatmap(args.data_dir, args.out_dir)
    plot_fig2_drop_comparison(args.data_dir, args.out_dir)
    plot_fig3_scrambled_recovery(args.data_dir, args.out_dir)
    plot_fig4_energy_descent(args.data_dir, args.out_dir)
    plot_fig5_graph_coloring(args.data_dir, args.out_dir)
    plot_fig6_gpu_scaling(args.data_dir, repo_root, args.out_dir)
    plot_fig7_hero_and_stiffness(repo_root, args.out_dir, args.quality_csv, args.comp900_csv)
    print(f"Generated charts in {args.out_dir.resolve()}:")
    for p in sorted(args.out_dir.glob("*.svg")):
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
