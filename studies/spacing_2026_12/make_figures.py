#!/usr/bin/env python3
"""
Figures for the spacing study (reads results/, writes figures/*.png).

Run from the repository root after spacing_study.py:
    python studies/spacing_2026_12/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, Polygon as MplPolygon  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY))
import spacing_study as S  # noqa: E402

FIG = STUDY / "figures"
RES = STUDY / "results"

# ---- palette (validated reference palette; light mode) ----
SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
CRITICAL = "#dc3c3d"
GOOD = "#0aac23"
SEQ = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]  # ordinal blue ramp, light -> dark

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "legend.labelcolor": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def square(cx, cy, side, rot_deg):
    h = side / 2
    pts = np.array([[h, h], [h, -h], [-h, -h], [-h, h]])
    a = np.radians(rot_deg)
    Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return pts @ Rm.T + [cx, cy]


def fig1_geometry(summ):
    p5 = summ["B_uniform"]["5cm"]["min_pitch_m"]
    W = S.PANEL_W
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    cases = [(axes[0], S.PITCH_X, "Today: pivots 1.70 m apart"),
             (axes[1], p5, f"Clash-free: pivots {p5:.3f} m apart (5 cm clearance)")]
    for ax, p, title in cases:
        ax.set_aspect("equal")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        A = square(0, 0, W, 45)
        B = square(p, 0, W, 45)
        for c, P in [(0, A), (p, B)]:
            ax.add_patch(MplPolygon(P, closed=True, facecolor=BLUE, alpha=0.12, edgecolor=BLUE, lw=2))
            ax.add_patch(Circle((c, 0), W * np.sqrt(2) / 2, fill=False, ec=AXIS, lw=1))
            ax.plot([c], [0], "o", ms=8, color=INK, mec=SURFACE, mew=2, zorder=5)
        if p < 2:
            ov = Polygon(A).intersection(Polygon(B))
            ax.add_patch(MplPolygon(np.array(ov.exterior.coords), closed=True, facecolor=CRITICAL,
                                    edgecolor=CRITICAL, alpha=0.85, zorder=4))
            ax.annotate("Overlap: 26 cm across the edge,\n37 cm along the pivot line",
                        xy=(p / 2, 0.06), xytext=(p / 2, 1.35), ha="center", color=INK, fontsize=9.5,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
        else:
            for c in (0, p):
                ax.add_patch(MplPolygon(square(c, 0, W + 0.05, 45), closed=True, fill=False,
                                        edgecolor=INK2, lw=1, ls=(0, (1, 2))))
            ax.annotate("Corners 5 cm apart; with this distance the panels\ncannot touch at any azimuth",
                        xy=(p / 2, 0.0), xytext=(p / 2, 1.35), ha="center", color=INK, fontsize=9.5,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
        ax.annotate("", xy=(p, -1.25), xytext=(0, -1.25),
                    arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
        ax.text(p / 2, -1.40, f"pivot distance {p:.2f} m", ha="center", va="top", color=INK2)
        ax.set_xlim(-1.3, 3.5)
        ax.set_ylim(-1.75, 1.75)
        ax.set_title(title, pad=4)
    fig.text(0.01, -0.02, "Top view, panel 1.46 x 1.46 m rotated 45 deg to the line between pivots "
             "(happens near noon when the sun is NE / NW and almost overhead). Grey circle = path of the "
             "panel corner.", color=INK2, fontsize=8.5)
    fig.savefig(FIG / "fig1_why_panels_clash.png")
    plt.close(fig)


def fig2_skyview():
    ex = pd.read_csv(RES / "sunpath_examples.csv")
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    ax.set_aspect("equal")
    lim = 16
    for zd in (5, 10, 15):
        ax.add_patch(Circle((0, 0), zd, fill=False, ec=GRID, lw=1))
        ax.text(zd * np.cos(np.radians(-60)), zd * np.sin(np.radians(-60)), f"el {90 - zd:.0f}°",
                color=INK2, fontsize=8, ha="left", va="top")
    # directions in which the panel is 45 deg to the grid (sun local azimuth 45 + k*90)
    for k in range(4):
        az = np.radians(45 + 90 * k + S.PLANT_ROTATION)
        ax.plot([0, lim * np.sin(az)], [0, lim * np.cos(az)], color=INK2, lw=1, zorder=1)
    ax.text(lim * 0.80 * np.sin(np.radians(50.35)), lim * 0.80 * np.cos(np.radians(50.35)) + 0.6,
            "sun azimuth at which the\npanel sits 45° to the grid", color=INK2, fontsize=8, ha="center")
    colors = {"2025-11-21": BLUE, "2025-12-21": ORANGE, "2026-01-21": AQUA, "2026-02-21": YELLOW}
    labels = {"2025-11-21": "21 Nov", "2025-12-21": "21 Dec", "2026-01-21": "21 Jan", "2026-02-21": "21 Feb"}
    first_clash = True
    for d, g in ex.groupby("date"):
        zd = 90 - g["sun_el"].values
        az = np.radians(g["sun_az"].values)
        x, y = zd * np.sin(az), zd * np.cos(az)
        m = zd < lim
        cl = g["clash_5cm"].values.astype(bool) & m
        xc, yc = np.where(cl, x, np.nan), np.where(cl, y, np.nan)
        ax.plot(xc, yc, color=CRITICAL, lw=7, alpha=0.9, zorder=2, solid_capstyle="butt",
                label="clash at 1.70 m (5 cm clearance)" if first_clash else None)
        first_clash = False
        ax.plot(np.where(m, x, np.nan), np.where(m, y, np.nan), color=colors[d], lw=2, zorder=3,
                label=labels[d])
    ax.plot([0], [0], "+", color=INK, ms=10, mew=1.5)
    ax.text(0.3, -0.3, "zenith", color=INK2, fontsize=8, va="top")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for t, (xx, yy) in {"N": (0, lim), "S": (0, -lim), "E": (lim, 0), "W": (-lim, 0)}.items():
        ax.text(xx * 1.04, yy * 1.04, t, ha="center", va="center", color=INK, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5, handlelength=2.2)
    ax.set_title("Sun position around mid-day, drawn on the site plan (N up, E right)", pad=26)
    fig.savefig(FIG / "fig2_sunpath_clash_windows.png")
    plt.close(fig)


def fig3_calendar():
    df = pd.read_csv(RES / "uniform_daily_clash_minutes_5cm.csv", parse_dates=["date"])
    full = pd.date_range("2025-10-01", "2026-03-15", freq="D")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    pitches = sorted(df["pitch_m"].unique())
    for col, p in zip(SEQ, pitches):
        g = df[df["pitch_m"] == p].set_index("date")["clash_min"].reindex(full, fill_value=0)
        ax.plot(g.index, g.values, color=col, lw=2, label=f"{p:.2f} m")
    ax.set_ylabel("clash minutes per day")
    ax.set_ylim(0, 92)
    ax.set_xlim(full[0], full[-1])
    ax.legend(title="pivot spacing (X = Y)", title_fontsize=8.5, fontsize=8.5, ncol=5, loc="upper left",
              alignment="left")
    ax.set_title("Daily clash time vs spacing (5 cm clearance) - zero everywhere from 2.15 m", pad=6)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.savefig(FIG / "fig3_clash_minutes_per_day.png")
    plt.close(fig)


def fig4_sweeps(summ):
    sw = pd.read_csv(RES / "sweep_uniform_x_only_y_only.csv")
    st = pd.read_csv(RES / "sweep_staggered_y_const.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    top = 1.05 * max(sw.clash_hours.max(), st[st.px <= 3.0].clash_hours.max())
    for ax, c in zip(axes, [5, 10]):
        u = sw[(sw.clearance_cm == c) & (sw["mode"] == "uniform")]
        x = sw[(sw.clearance_cm == c) & (sw["mode"] == "x_only")]
        s = st[st.clearance_cm == c]
        ax.plot(u.px, u.clash_hours, color=BLUE, label="X and Y increased together")
        ax.plot(x.px, x.clash_hours, color=ORANGE, label="only X increased (Y = 1.70 m)")
        ax.plot(s.px, s.clash_hours, color=AQUA, label="only X, rows staggered (Y = 1.70 m)")
        pu = summ["B_uniform"][f"{c}cm"]["min_pitch_m"]
        ps = summ["E_staggered"][f"{c}cm"]["min_px_m"]
        for xx, col, txt in [(pu, BLUE, f"{pu:.3f} m"), (ps, AQUA, f"{ps:.3f} m")]:
            ax.plot([xx], [0], "o", ms=9, color=col, mec=SURFACE, mew=2, zorder=5, clip_on=False)
            ax.annotate(txt, xy=(xx, 0), xytext=(xx, 9), ha="center", color=INK, fontsize=9,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
        plateau = float(x.clash_hours.iloc[-1])
        ax.text(2.98, plateau - 3, f"only X: stays at {plateau:.0f} h/yr\n(N-S neighbour still clashes)",
                ha="right", va="top", color=INK, fontsize=9)
        ax.set_xlim(1.7, 3.0)
        ax.set_ylim(0, top)
        ax.set_xlabel("spacing that is increased: X (and Y where stated) [m]")
        ax.set_title(f"{c} cm clearance", pad=4)
    axes[0].set_ylabel("clash hours per year")
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Which spacing changes remove the clashes", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.savefig(FIG / "fig4_clash_hours_vs_spacing.png")
    plt.close(fig)


def fig5_layouts(summ):
    pu = float(np.ceil(summ["B_uniform"]["5cm"]["min_pitch_m"] * 100) / 100)
    ps = float(np.ceil(summ["E_staggered"]["5cm"]["min_px_m"] * 100) / 100)
    r = summ["B_uniform"]["5cm"]["min_pitch_m"] / 2  # keep-out radius (5 cm clearance)
    W = S.PANEL_W
    layouts = [("Today 1.70 x 1.70 m", 1.70, 1.70, False),
               (f"Option B: {pu:.2f} x {pu:.2f} m", pu, pu, False),
               (f"Option E: {ps:.2f} x 1.70 m, staggered", ps, 1.70, True)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (title, px, py, stag) in zip(axes, layouts):
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        pts = []
        for j in range(4):
            for i in range(4):
                pts.append((i * px + (px / 2 if (stag and j % 2) else 0), j * py))
        pts = np.array(pts)
        # overlapping keep-out circles -> highlight
        for (x, y) in pts:
            close = [(x2, y2) for (x2, y2) in pts if 0 < np.hypot(x2 - x, y2 - y) < 2 * r - 1e-6]
            col = CRITICAL if close else BLUE
            ax.add_patch(Circle((x, y), r, facecolor=col, alpha=0.12, edgecolor=col, lw=1))
            ax.add_patch(MplPolygon(square(x, y, W, 0), closed=True, facecolor="#d9d9d9", edgecolor=INK2, lw=1))
            ax.plot([x], [y], "o", ms=4, color=INK)
        area = px * py
        ax.set_title(title, pad=4)
        tag = "today" if abs(area - 2.89) < 1e-6 else f"{100 * (area / 2.89 - 1):+.0f} % vs today"
        ax.text(pts[:, 0].min() - r, -r - 0.3, f"{area:.2f} m² per LCP ({tag})", color=INK, fontsize=9.5,
                va="top")
        ax.set_xlim(-1.3, 10.4)
        ax.set_ylim(-1.9, 7.7)
    fig.text(0.01, 0.0, "Top view of one 4x4 group. Circle = space a panel sweeps when it turns in "
             "azimuth near zenith (incl. 5 cm clearance); red = circles overlap (clash possible). "
             "Same scale in all three.", color=INK2, fontsize=8.5)
    fig.savefig(FIG / "fig5_layout_options.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    summ = json.load(open(RES / "summary.json"))
    fig1_geometry(summ)
    fig2_skyview()
    fig3_calendar()
    fig4_sweeps(summ)
    fig5_layouts(summ)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
