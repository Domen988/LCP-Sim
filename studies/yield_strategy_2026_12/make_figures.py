#!/usr/bin/env python3
"""
Figures for the yield-strategy study (writes figures/*.png).

    python studies/yield_strategy_2026_12/make_figures.py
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "spacing_2026_12"))
import make_figures as MF  # noqa: E402  (palette + rcParams)
import spacing_study as S  # noqa: E402
import run_study as RS  # noqa: E402
import ys_core as C  # noqa: E402
import ys_eval as E  # noqa: E402
import ys_map as M  # noqa: E402
import ys_plan as P  # noqa: E402

FIG = HERE / "figures"
RES = HERE / "results"
GEOM = C.Geometry()


def fig1_safe_poses(sm_raw):
    """Safe / unsafe poses of a yielding panel for three tracker azimuths (tracker elevation 86 deg)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True)
    jT = int(round((86.0 - sm_raw.elT_lo) / M.D_ELT))
    az = np.arange(-40, 121)
    for ax, aT in zip(axes, (28, 36, 45)):
        img = np.zeros((76, len(az)))
        for i, a in enumerate(az):
            img[:, i] = sm_raw.unsafe[aT, jT, int(a) % 360, :]
        ax.imshow(img, origin="lower", extent=(az[0] - 0.5, az[-1] + 0.5, 14.5, 90.5), aspect="auto",
                  cmap=matplotlib.colors.ListedColormap([MF.SURFACE, "#f3c6c6"]), vmin=0, vmax=1, interpolation="nearest")
        ax.axvline(aT, color=MF.ORANGE, lw=2)
        ax.plot([aT], [86], "o", ms=9, color=MF.INK, mec=MF.SURFACE, mew=2, zorder=5)
        ax.grid(False)
        ax.set_xlim(-40, 120)
        ax.set_ylim(15, 90)
        ax.set_xlabel("azimuth of the yielding panel [°]")
        ax.set_title(f"Tracking neighbours at azimuth {aT}°", pad=4, fontsize=10.5)
    axes[0].set_ylabel("elevation of the yielding panel [°]")
    axes[0].annotate("tracking pose", xy=(28, 86), xytext=(-34, 84), color=MF.INK, fontsize=9, va="center",
                     arrowprops=dict(arrowstyle="-", color=MF.INK2, lw=1))
    axes[0].text(29.5, 20, "lower the\nelevation only", color=MF.INK, fontsize=9, ha="left", va="bottom")
    axes[0].text(63, 40, "safe", color=MF.INK, fontsize=10, ha="center", fontweight="bold")
    axes[1].text(54, 40, "safe", color=MF.INK, fontsize=10, ha="center", fontweight="bold")
    axes[2].text(46, 40, "safe", color=MF.INK, fontsize=10, ha="center", fontweight="bold")
    axes[2].text(95, 70, "closer than\n5 cm or\ncolliding", color=MF.INK, fontsize=9, ha="center")
    fig.savefig(FIG / "fig1_safe_poses.png")
    plt.close(fig)


def fig2_day_examples(sm):
    sun = S.load_sun_csv([(2025, 11), (2026, 1)])
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.4), sharex="col")
    cases = [("2026-01-21", "all", "21 Jan: every panel lowers its elevation together"),
             ("2025-11-05", "half", "5 Nov: one half keeps tracking, the other half moves away")]
    for col, (day, kind, title) in enumerate(cases):
        d = sun.loc[day]
        az, el = d["az"].values - RS.ROT, d["el"].values
        a, b, pa, pb, p0 = RS.plans_for_day(sm, az, el, P.V_MOTOR, P.V_PLAN, P.TIME_MARGIN_S)
        plan = pa if kind == "all" else pb
        sim = E.simulate(az, el, plan)
        s0 = E.simulate(az, el, p0)
        tt = E.clash_series(s0["azT"], s0["elT"], s0["azY"], s0["elY"], 0, 0.0, 0.0, 0.0, *GEOM.args())
        t = pd.date_range(d.index[0] + pd.Timedelta(hours=2), periods=len(sim["sun_el"]), freq="1s").tz_localize(None)
        dev = ((np.abs(sim["elY"] - sim["sun_el"]) > 0.3) | (np.abs(sim["azY"] - sim["sun_az"]) > 0.3)) & (sim["sun_el"] > 40)
        i0, i1 = np.nonzero(dev)[0][0] - 1500, np.nonzero(dev)[0][-1] + 1500
        sl = slice(i0, i1)
        for row, (key, lab) in enumerate((("el", "elevation [°]"), ("az", "azimuth, plant frame [°]"))):
            ax = axes[row, col]
            # shade the windows in which tracking panels would clash
            edges = np.diff(np.concatenate([[0], tt[sl].astype(int), [0]]))
            for s_, e_ in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
                ax.axvspan(t[sl][s_], t[sl][min(e_, len(t[sl]) - 1)], color="#f3c6c6", lw=0, zorder=0)
            ax.plot(t[sl], sim["sun_" + key][sl], color=MF.INK2, lw=1.5,
                    label="sun" if kind == "all" else "sun and tracking half")
            ax.plot(t[sl], sim[key + "Y"][sl], color=MF.BLUE, lw=2,
                    label="all panels" if kind == "all" else "yielding half")
            ax.set_ylabel(lab)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            if row == 0:
                ax.set_title(title, pad=4, fontsize=10.5)
                ax.legend(fontsize=8.5, loc="lower center", ncol=2)
                ax.set_ylim(50, 92)
        axes[1, col].set_xlabel("local time (SAST)")
    fig.text(0.01, -0.01, "Red bands: times when panels that simply track would be closer than 5 cm.",
             color=MF.INK2, fontsize=8.5)
    fig.savefig(FIG / "fig2_day_examples.png")
    plt.close(fig)


def fig3_season():
    df = pd.read_csv(RES / "daily.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.plot(df.date, df.tt_dni_wh / 1000, color=MF.INK2, lw=1.5, label="lower bound: all panels off only while they would clash")
    ax.plot(df.date, df.all_loss_wh / 1000, color=MF.BLUE, lw=2, label="ALL: every panel lowers its elevation")
    h = df[df.half_feasible & (df.half_bad_s == 0)]
    ax.plot(h.date, h.half_loss_wh / 1000, "o", ms=5, color=MF.ORANGE, mec=MF.SURFACE, mew=0.8,
            label="HALF: one half moves away (days on which it is possible)")
    ax.set_ylabel("direct-beam energy lost per day [kWh/m²]")
    ax.set_ylim(0, 1.42)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title("Energy cost of clash avoidance per day (5 cm clearance, motors 5°/min, with margins)", pad=6)
    fig.savefig(FIG / "fig3_season_loss.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    fig1_safe_poses(M.SafeMap(GEOM, dilate=False))
    fig2_day_examples(M.SafeMap(GEOM))
    fig3_season()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
