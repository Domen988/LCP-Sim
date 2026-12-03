#!/usr/bin/env python3
"""
One-page summary (A4) of the spacing study: figures (SVG) + onepager.html.

Run from the repository root after spacing_study.py:
    python studies/spacing_2026_12/make_onepager.py
Then print onepager.html to PDF (A4, no margins/headers), e.g. open it in Chrome/Edge
and use Print -> Save as PDF, or with Playwright (see the README).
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
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, Polygon as MplPolygon  # noqa: E402
from shapely.geometry import Point  # noqa: E402

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY))
import make_figures as MF  # noqa: E402  (palette + helpers)
import spacing_study as S  # noqa: E402

FIG = STUDY / "figures"
RES = STUDY / "results"

FONT = "Inter" if any("Inter" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 8, "svg.fonttype": "path",
                     "axes.titlesize": 8.5, "axes.titleweight": "semibold"})


def fig_layouts(summ):
    """Four 4x4 groups at the same scale; red lenses = neighbours' sweep circles overlap."""
    d = summ["B_uniform"]["5cm"]["min_pitch_m"]          # sweep-circle diameter incl. 5 cm clearance
    r = d / 2
    pu = float(np.ceil(d * 100) / 100)
    ps = float(np.ceil(summ["E_staggered"]["5cm"]["min_px_m"] * 100) / 100)
    W = S.PANEL_W
    cases = [("Today", 1.70, 1.70, False),
             ("Only X wider", pu, 1.70, False),
             ("X and Y wider", pu, pu, False),
             ("Only X wider, rows staggered", ps, 1.70, True)]

    def pivots(px, py, stag):
        return np.array([(i * px + (px / 2 if (stag and j % 2) else 0), j * py)
                         for j in range(4) for i in range(4)])

    spans = []
    for _, px, py, stag in cases:
        p = pivots(px, py, stag)
        spans.append((p[:, 0].max() - p[:, 0].min()) + 2 * r)
    ymax = max(pivots(px, py, st)[:, 1].max() for _, px, py, st in cases) + 2 * r

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.35), gridspec_kw=dict(width_ratios=spans, wspace=0.12))
    for ax, (name, px, py, stag) in zip(axes, cases):
        p = pivots(px, py, stag)
        ax.set_aspect("equal")
        ax.axis("off")
        clash = False
        for k, (x, y) in enumerate(p):
            ax.add_patch(Circle((x, y), r, facecolor=MF.BLUE, alpha=0.07, edgecolor=MF.BLUE, lw=0.6))
            for (x2, y2) in p[k + 1:]:
                if np.hypot(x2 - x, y2 - y) < d - 1e-6:
                    clash = True
                    lens = Point(x, y).buffer(r, 64).intersection(Point(x2, y2).buffer(r, 64))
                    ax.add_patch(MplPolygon(np.array(lens.exterior.coords), closed=True,
                                            facecolor=MF.CRITICAL, edgecolor="none", alpha=0.85, zorder=3))
        for (x, y) in p:
            ax.add_patch(MplPolygon(MF.square(x, y, W, 0), closed=True, facecolor="#dcdcdc",
                                    edgecolor=MF.INK2, lw=0.6, zorder=2))
            ax.plot([x], [y], "o", ms=2.2, color=MF.INK, zorder=4)
        x0 = p[:, 0].min() - r
        ax.set_xlim(x0, p[:, 0].max() + r)
        ax.set_ylim(-r - 1.8, ymax - r + 0.1)
        ax.text(x0, ymax - r + 0.1, f"{name}\n{px:.2f} × {py:.2f} m", ha="left", va="bottom",
                fontsize=8, fontweight="semibold", color=MF.INK, linespacing=1.25)
        verdict = "clashes" if clash else "clash-free"
        col = MF.CRITICAL if clash else MF.GOOD
        ax.plot([x0 + 0.25], [-r - 0.55], "o", ms=5, color=col)
        ax.text(x0 + 0.6, -r - 0.55, verdict, va="center", fontsize=8, color=MF.INK, fontweight="semibold")
        ax.text(x0, -r - 1.35, f"{px * py:.2f} m² per LCP", va="center", fontsize=7.5, color=MF.INK2)
    fig.savefig(FIG / "onepager_layouts.svg", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_hours(summ):
    sw = pd.read_csv(RES / "sweep_uniform_x_only_y_only.csv")
    st = pd.read_csv(RES / "sweep_staggered_y_const.csv")
    c = 5
    u = sw[(sw.clearance_cm == c) & (sw["mode"] == "uniform")]
    x = sw[(sw.clearance_cm == c) & (sw["mode"] == "x_only")]
    s = st[(st.clearance_cm == c) & (st.px <= 3.0)]
    fig, ax = plt.subplots(figsize=(3.55, 2.15))
    ax.grid(True, color=MF.GRID, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MF.AXIS)
    ax.tick_params(colors=MF.INK2, labelsize=7.5)
    ax.plot(x.px, x.clash_hours, color=MF.ORANGE, lw=1.6, label="only X wider")
    ax.plot(s.px, s.clash_hours, color=MF.AQUA, lw=1.6, label="only X wider, rows staggered")
    ax.plot(u.px, u.clash_hours, color=MF.BLUE, lw=1.6, label="X and Y wider")
    pu = summ["B_uniform"]["5cm"]["min_pitch_m"]
    ps = summ["E_staggered"]["5cm"]["min_px_m"]
    for xx, col in [(pu, MF.BLUE), (ps, MF.AQUA)]:
        ax.plot([xx], [0], "o", ms=6, color=col, mec="white", mew=1.5, zorder=5, clip_on=False)
        ax.annotate(f"{xx:.2f} m", xy=(xx, 0), xytext=(xx, 13), ha="center", fontsize=7.5, color=MF.INK,
                    arrowprops=dict(arrowstyle="-", color=MF.INK2, lw=0.7))
    plateau = float(x.clash_hours.iloc[-1])
    ax.text(2.99, plateau - 3, f"only X: stays at {plateau:.0f} h/yr for any X", ha="right", va="top",
            fontsize=7.5, color=MF.INK)
    ax.set_xlim(1.7, 3.0)
    ax.set_ylim(0, 100)
    ax.set_xlabel("spacing being increased [m]", color=MF.INK2, fontsize=7.5)
    ax.set_ylabel("clash hours per year", color=MF.INK2, fontsize=7.5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.98), fontsize=7, frameon=False, labelcolor=MF.INK2,
              handlelength=1.6)
    fig.savefig(FIG / "onepager_clash_hours.svg", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>LCP spacing summary</title>
<style>
@page{size:A4;margin:0}
*{box-sizing:border-box}
html,body{margin:0}
body{font:8.6pt/1.38 Inter,"Segoe UI",Arial,sans-serif;color:#191919;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.page{width:210mm;height:297mm;padding:8.5mm 12mm 6.5mm;display:flex;flex-direction:column;gap:2.2mm;overflow:hidden}
h1{font-size:17pt;line-height:1.1;margin:0;font-weight:700;letter-spacing:-.01em}
.sub{color:#666;margin:1mm 0 0;font-size:8.2pt}
h2{font-size:9.2pt;margin:0 0 1.2mm;font-weight:700}
.q{background:#f1f5fd;border-left:3px solid #257de0;padding:2mm 3mm;font-size:8.8pt}
.q b{font-weight:700}
.row{display:grid;gap:5mm}
.r3{grid-template-columns:92mm 1fr}
table{border-collapse:collapse;width:100%;font-size:8.2pt;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:1.05mm 1.4mm;border-bottom:.5pt solid #dcdcdc;vertical-align:top}
th{font-weight:700;border-bottom:.9pt solid #191919}
.spec{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1.4mm 4mm;border-top:.9pt solid #191919;border-bottom:.5pt solid #dcdcdc;padding:1.6mm 0}
.spec div{font-size:8.4pt}
.spec span{display:block;color:#666;font-size:7.2pt}
.ans td:first-child{width:52mm}
.ans td:first-child{font-weight:600}
.no{color:#b3261e;font-weight:700}
.yes{font-weight:700}
.fig img{width:100%;display:block}
.fig.lay img{width:90%;margin:0 auto}
.cap{color:#555;font-size:7.6pt;margin-top:1mm}
.box{border:.6pt solid #dcdcdc;border-radius:1.5mm;padding:2.2mm 2.8mm}
.est{background:#fafafa}
.tag{display:inline-block;font-size:7pt;font-weight:700;color:#666;border:.6pt solid #bbb;border-radius:1mm;padding:0 1.2mm;margin-left:1mm;vertical-align:1px}
p{margin:0 0 1.4mm}
ol{margin:0;padding-left:4.2mm}
li{margin:0 0 .8mm}
.stack{display:flex;flex-direction:column;gap:2.6mm}
.foot{margin-top:auto;color:#777;font-size:7pt;border-top:.5pt solid #dcdcdc;padding-top:1.6mm}
</style></head>
<body><div class="page">

<div>
<h1>LCP pivot spacing vs. Dec/Jan mid-day clashes</h1>
<p class="sub">Simulation summary &middot; LCP-Sim &middot; Koster plant &middot; 3 December 2026</p>
</div>

<div class="q"><b>Question from the TKM meeting:</b> how far apart must the LCPs be to avoid the Dec/Jan mid-day clashes? Is widening only X enough?</div>

<div>
<h2>Current geometry (as simulated)</h2>
<div class="spec">
<div><span>Panel outline</span>1.46 × 1.46 m</div>
<div><span>Thickness / pivot below glass</span>0.15 m / 0.38 m</div>
<div><span>Pivot spacing in a 4×4 field</span>1.70 m (X) × 1.70 m (Y)</div>
<div><span>Spacing between fields</span>2.30 m (X) / 2.40 m (Y)</div>
<div><span>Grid orientation</span>5.35° from N (X ≈ E, Y ≈ N)</div>
<div><span>Tracking</span>azimuth-elevation</div>
<div><span>Clearance between panels</span>5 cm (10 cm also shown)</div>
<div><span>Site</span>Koster, 25.9° S</div>
</div>
</div>

<div>
<h2>Answer</h2>
<table class="ans">
<tr><th>Pivot spacing</th><th>5 cm clearance</th><th>10 cm clearance</th></tr>
<tr><td>Today, 1.70 × 1.70 m</td><td>clashes on 115 days/yr (25 Oct to 16 Feb), up to 70 min/day</td><td>153 days/yr, up to 112 min/day</td></tr>
<tr><td>X and Y wider</td><td class="yes">2.15 m (min. 2.144 m), ×1.26, +44 cm</td><td class="yes">2.22 m, ×1.31, +52 cm</td></tr>
<tr><td>Only X wider (Y = 1.70 m)</td><td><span class="no">not enough:</span> N-S neighbours still clash, 54 h/yr for any X</td><td><span class="no">not enough</span> (97 h/yr)</td></tr>
<tr><td>Only X wider, staggered rows</td><td class="yes">X = 2.62 m (×1.54), Y = 1.70 m</td><td class="yes">X = 2.86 m (×1.68)</td></tr>
<tr><td>Gaps between 4×4 fields</td><td>already clash-free</td><td>already clash-free</td></tr>
</table>
</div>

<div class="fig lay">
<h2>Layout options, top view of one 4×4 group (same scale)</h2>
<img src="figures/onepager_layouts.svg" alt="Four layouts: today, only X wider, X and Y wider, only X wider with staggered rows">
<div class="cap">Circle = space a panel sweeps when it turns in azimuth near zenith (incl. 5 cm clearance). Red = two neighbours' circles overlap, so those panels can clash. With only X wider, the north-south pairs still overlap.</div>
</div>

<div class="row r3">
<div class="fig">
<h2>Clash hours per year vs. spacing (5 cm clearance)</h2>
<img src="figures/onepager_clash_hours.svg" alt="Clash hours per year against spacing">
<div class="cap">Widening only X leaves the north-south clashes; that curve never reaches zero.</div>
</div>
<div class="stack">
<div>
<h2>Why so much</h2>
<p>Around noon from late October to mid-February the sun stands 75 to 88° high. The panels lie almost flat while the azimuth drive turns them with the sun. At 45° to the grid, neighbouring corners need 2 × 1.03 m = 2.06 m, more than 1.70 m, so the spacing must be at least the panel diagonal plus clearance. The Koster sun path reaches that worst case. Today's corners overlap by up to 26 cm; they meet diagonally, so the spacing grows by 26 × √2 ≈ 37 cm, plus 7 cm for the clearance: +44 cm.</p>
</div>
<div class="box est">
<h2>Side effect: less shading <span class="tag">ESTIMATE</span></h2>
<p>At 2.15 m the annual self-shading loss drops from about 16 % to about 7 %: roughly +11 % direct-beam energy per LCP, for about +40 % land per LCP (field gaps included). Basis: simulator's shadow model, direct beam only, average-day DNI; indicative, not a yield forecast.</p>
</div>
</div>
</div>

<div>
<h2>To confirm with TKM</h2>
<div class="row" style="grid-template-columns:1fr 1fr">
<p>1. Real moving outline (frame, drive, cables, fibres). Each extra cm of width adds 1.4 cm of spacing.</p>
<p>2. Pivot placement, tracking and deflection tolerances. If they don't fit into 5 cm, plan for 10 cm (2.22 m).</p>
</div>
</div>

<div class="foot">Method: LCP-Sim azimuth-elevation tracking and box clash model; Koster sun ephemeris Oct 2025 to Mar 2026 at 5 s steps; cross-checked minute by minute against the simulator's own run.</div>

</div></body></html>
"""


def main():
    summ = json.load(open(RES / "summary.json"))
    fig_layouts(summ)
    fig_hours(summ)
    (STUDY / "onepager.html").write_text(HTML, encoding="utf-8")
    print("wrote", STUDY / "onepager.html")


if __name__ == "__main__":
    main()
