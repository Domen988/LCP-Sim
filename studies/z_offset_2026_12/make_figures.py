#!/usr/bin/env python3
"""
Figures for the Z-offset study (reads results/, writes figures/*.png).

    python studies/z_offset_2026_12/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parent / "spacing_2026_12"))
import make_figures as MF  # noqa: E402  (palette + rcParams of the spacing study)

FIG = STUDY / "figures"
RES = STUDY / "results"
W, T, P, DZ = 1.46, 0.15, 1.70, 0.30
SLAB_ABOVE_PIVOT = 0.38 - T / 2      # slab centre above the pivot, along the panel normal


def slab(pivot, tilt_deg, sun_side):
    """Edge-on panel in the view along the tilt axis. sun_side = +1: sun towards +u, -1: towards -u."""
    t = np.radians(tilt_deg)
    n = np.array([sun_side * np.sin(t), np.cos(t)])
    s = np.array([np.cos(t), -sun_side * np.sin(t)])
    c = np.asarray(pivot, float) + SLAB_ABOVE_PIVOT * n
    return np.array([c + a * (W / 2) * s + b * (T / 2) * n for a, b in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]), n


def fig1_mechanism():
    u = P * np.cos(np.radians(45))           # pivot separation seen along the tilt axis: 1.20 m
    cases = [("Sun at zenith\n", 0.0, +1, "Raised panel passes 15 cm above\nthe lower one: no clash"),
             ("Sun 13° off zenith,\non the raised panel's side", 13.0, +1,
              "Tilt adds to the lift:\n56 cm apart, no clash"),
             ("Sun 13° off zenith,\non the lower panel's side", 13.0, -1,
              "Tilt cancels the lift: both panels\nin one plane again, clash")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    for ax, (title, tilt, side, note) in zip(axes, cases):
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        pa, pb = np.array([0.0, 1.0]), np.array([u, 1.0 + DZ])
        A, n = slab(pa, tilt, side)
        B, _ = slab(pb, tilt, side)
        ax.plot([-1.3, u + 1.3], [0, 0], color=MF.AXIS, lw=1)
        for p in (pa, pb):
            ax.plot([p[0], p[0]], [0, p[1]], color=MF.INK2, lw=2)
            ax.plot([p[0]], [p[1]], "o", ms=7, color=MF.INK, mec=MF.SURFACE, mew=1.5, zorder=6)
        for poly in (A, B):
            ax.add_patch(MplPolygon(poly, closed=True, facecolor=MF.BLUE, alpha=0.25, edgecolor=MF.BLUE, lw=1.5, zorder=3))
        ov = Polygon(A).intersection(Polygon(B))
        if not ov.is_empty and ov.area > 1e-6:
            ax.add_patch(MplPolygon(np.array(ov.exterior.coords), closed=True, facecolor=MF.CRITICAL,
                                    edgecolor=MF.CRITICAL, zorder=5))
        # sun rays
        t = np.radians(tilt)
        sdir = np.array([side * np.sin(t), np.cos(t)])
        for x0 in (-0.6, u / 2, u + 0.6):
            base = np.array([x0, 2.05])
            ax.annotate("", xy=base, xytext=base + 0.55 * sdir,
                        arrowprops=dict(arrowstyle="-|>", color=MF.YELLOW, lw=1.5))
        ax.text(pa[0], -0.12, "lower", ha="center", va="top", color=MF.INK2, fontsize=9)
        ax.text(pb[0], -0.12, "raised 30 cm", ha="center", va="top", color=MF.INK2, fontsize=9)
        ax.text(u / 2, -0.52, note, ha="center", va="top", color=MF.INK, fontsize=9.5)
        ax.set_xlim(-1.35, u + 1.35)
        ax.set_ylim(-1.05, 2.75)
        ax.set_title(title, pad=2, fontsize=10.5)
    fig.savefig(FIG / "fig1_why_tilt_cancels_the_lift.png")
    plt.close(fig)


def fig2_hours_vs_lift():
    sw = pd.read_csv(RES / "sweep_dz_checkerboard.csv")
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    top = 1.08 * sw[sw.clearance_cm == 5].clash_hours.max()
    ax.axvspan(0.20, 0.30, color="#efefef", zorder=0)
    ax.text(0.25, top * 0.985, "proposed\nlift", ha="center", va="top", color=MF.INK2, fontsize=9)
    cols = [MF.SEQ[0], MF.SEQ[2], MF.SEQ[4]]
    for col, depth in zip(cols, [0.15, 0.30, 0.45]):
        g = sw[(sw.depth_m == depth) & (sw.clearance_cm == 5)]
        ax.plot(g.dz_m, g.clash_hours, color=col, label=f"{depth:.2f} m" + (" (simulator)" if depth == 0.15 else ""))
    g = sw[(sw.depth_m == 0.15) & (sw.clearance_cm == 5)]
    today = float(g[g.dz_m == 0].clash_hours.iloc[0])
    ax.plot([0], [today], "o", ms=8, color=MF.SEQ[0], mec=MF.SURFACE, mew=2, zorder=5, clip_on=False)
    ax.annotate(f"today: {today:.0f} h/yr", xy=(0, today), xytext=(0.06, 25), color=MF.INK, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=MF.INK2, lw=1))
    ax.annotate("clash-free only above\n1.31 to 1.38 m of lift", xy=(1.33, 0), xytext=(1.36, 0.36 * top), ha="center",
                color=MF.INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=MF.INK2, lw=1))
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, top)
    ax.set_xlabel("lift of every other panel [m]")
    ax.set_ylabel("clash hours per year")
    ax.legend(title="depth of the\ntilting assembly", title_fontsize=9, fontsize=9, loc="upper left",
              bbox_to_anchor=(1.01, 1.0), alignment="left")
    ax.set_title("A lift adds clash time until it reaches about 1.3 m (pitch 1.70 m, 5 cm clearance)", pad=6)
    fig.savefig(FIG / "fig2_clash_hours_vs_lift.png")
    plt.close(fig)


def fig3_calendar():
    df = pd.read_csv(RES / "daily_clash_minutes_dz.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(10, 4.3))
    cols = [MF.SEQ[0], MF.SEQ[1], MF.SEQ[3], MF.SEQ[4]]
    labels = {0.0: "no lift (today)", 0.2: "0.20 m", 0.3: "0.30 m", 0.5: "0.50 m"}
    for col, dz in zip(cols, [0.0, 0.2, 0.3, 0.5]):
        g = df[np.isclose(df.dz_m, dz)].sort_values("date")
        ax.plot(g.date, g.clash_min, color=col, lw=2, label=labels[dz])
    ax.set_ylabel("clash minutes per day")
    ax.set_ylim(0, 235)
    ax.set_xlim(pd.Timestamp("2025-07-01"), pd.Timestamp("2026-06-30"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(title="lift of every other panel", title_fontsize=9, fontsize=9, ncol=4, loc="upper left",
              alignment="left")
    ax.set_title("With a lift the clashes leave mid-summer and fill spring and autumn instead", pad=6)
    fig.savefig(FIG / "fig3_clash_minutes_per_day.png")
    plt.close(fig)


def fig4_lift_vs_pitch():
    df = pd.read_csv(RES / "min_lift_vs_pitch.csv")
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for col, c, safe in [(MF.BLUE, 5, 2.1448), (MF.ORANGE, 10, 2.2203)]:
        g = df[df.clearance_cm == c]
        pp = np.linspace(1.70, safe, 200)
        ax.plot(pp, np.sqrt(np.maximum(0, safe ** 2 - pp ** 2)), color=col, lw=2, label=f"{c} cm clearance")
        ax.plot(g.pitch_m, g.min_lift_m, "o", ms=7, color=col, mec=MF.SURFACE, mew=1.5, zorder=4, clip_on=False)
    ax.axhline(0.30, color=MF.AXIS, lw=1)
    ax.text(1.705, 0.33, "0.30 m lift", color=MF.INK2, fontsize=9, va="bottom")
    ax.annotate("0.30 m of lift saves\nabout 2 cm of spacing", xy=(2.123, 0.30), xytext=(1.93, 0.52),
                color=MF.INK, fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=MF.INK2, lw=1))
    ax.set_xlim(1.70, 2.25)
    ax.set_ylim(0, 1.5)
    ax.set_xlabel("pivot spacing, X = Y [m]")
    ax.set_ylabel("lift needed for zero clashes [m]")
    ax.legend(fontsize=9, loc="upper right")
    ax.set_title("Lift needed at each spacing: dots = simulation, line = √(d² − p²)", pad=6)
    fig.savefig(FIG / "fig4_lift_needed_vs_pitch.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    fig1_mechanism()
    fig2_hours_vs_lift()
    fig3_calendar()
    fig4_lift_vs_pitch()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
