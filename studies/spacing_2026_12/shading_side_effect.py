#!/usr/bin/env python3
"""
Side effect of a larger pivot spacing: annual self-shading loss.

Uses LCP-Sim's own ShadowEngine (lcp/physics/shadows.py) for an interior panel of an
infinite lattice, all panels tracking (min. elevation 15 deg, as in the app).
Difference to the app: the app's 3x3 kernel only lets the 8 nearest neighbours cast
shadows; at low sun, panels up to ~8 m away can shade, so here every lattice point
within 8.1 m is included (W*sqrt(2)/sin(15 deg) = 7.98 m).

Energy weighting: the app's DNI table (SimulationRunner.get_dni, local time SAST),
full calendar year, 10-min steps, pvlib sun positions.

Run from the repository root:
    python studies/spacing_2026_12/shading_side_effect.py            # infinite lattices
    python studies/spacing_2026_12/shading_side_effect.py --fields   # real 4x4 field layout
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY))
import spacing_study as S  # noqa: E402  (also puts the repo root on sys.path)
from lcp.physics.shadows import ShadowEngine  # noqa: E402

REACH_M = 8.1
STEP = "10min"


def neighbours(a1, a2, reach=REACH_M, n=8):
    out = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            if i == 0 and j == 0:
                continue
            v = i * np.asarray(a1, float) + j * np.asarray(a2, float)
            if np.hypot(*v) <= reach:
                out.append(np.array([v[0], v[1], 0.0]))
    return out


def annual_shading(sun, R, sv, dni_w, offs, eng):
    loss = np.empty(len(sun))
    origin = np.zeros(3)
    for k in range(len(sun)):
        nb = [(o, R[k]) for o in offs]
        loss[k] = eng.calculate_loss(origin, R[k], nb, sv[k])[0]
    return float((dni_w * loss).sum() / dni_w.sum()), loss


def main():
    t0 = time.time()
    summ = json.load(open(S.RESULTS / "summary.json"))
    p5 = summ["B_uniform"]["5cm"]["min_pitch_m"]
    p10 = summ["B_uniform"]["10cm"]["min_pitch_m"]
    s5 = summ["E_staggered"]["5cm"]["min_px_m"]
    s10 = summ["E_staggered"]["10cm"]["min_px_m"]
    r = lambda x: float(np.ceil(x * 100) / 100)  # round up to the cm, as one would build it
    layouts = {
        "current 1.70 x 1.70": ((1.70, 0), (0, 1.70)),
        f"uniform {r(p5):.2f} x {r(p5):.2f} (5 cm)": ((r(p5), 0), (0, r(p5))),
        f"uniform {r(p10):.2f} x {r(p10):.2f} (10 cm)": ((r(p10), 0), (0, r(p10))),
        f"staggered {r(s5):.2f} x 1.70 (5 cm)": ((r(s5), 0), (r(s5) / 2, 1.70)),
        f"staggered {r(s10):.2f} x 1.70 (10 cm)": ((r(s10), 0), (r(s10) / 2, 1.70)),
    }

    sun = S.load_sun_pvlib("2025-01-01", "2026-01-01")
    sun = sun[sun.index.minute % 10 == 0]
    sun = sun[sun["el"] >= S.MIN_ELEVATION]
    R = S.orientations(sun, S.PLANT_ROTATION)
    sv = S.unit_vectors(sun["az"].values - S.PLANT_ROTATION, sun["el"].values)  # plant frame
    dni = S.DNI()
    dni_w = dni(sun.index.tz_convert(S.TZ).tz_localize(None))
    eng = ShadowEngine(S.make_geo())

    rows = []
    for name, (a1, a2) in layouts.items():
        offs = neighbours(a1, a2)
        frac, _ = annual_shading(sun, R, sv, dni_w, offs, eng)
        area = abs(a1[0] * a2[1] - a1[1] * a2[0])
        rows.append(dict(layout=name, area_per_panel_m2=area, neighbours=len(offs),
                         annual_shading_loss_pct=100 * frac))
        print(f"  {name:36s} area {area:5.2f} m2  shading loss {100*frac:5.2f} %")
    df = pd.DataFrame(rows)
    base = df.iloc[0]["annual_shading_loss_pct"]
    df["gain_vs_current_pct_points"] = base - df["annual_shading_loss_pct"]
    df["area_vs_current_pct"] = 100 * (df["area_per_panel_m2"] / df.iloc[0]["area_per_panel_m2"] - 1)
    df.to_csv(S.RESULTS / "shading_annual.csv", index=False)
    print(df.round(2).to_string(index=False))
    print(f"Done in {time.time()-t0:.0f} s")


# --------------------------------------------------------------------------
# Field-aware check: real 4x4 fields (inner pitch p, 2.3 / 2.4 m between fields)
# --------------------------------------------------------------------------
FIELD_STEP_MIN = 20


def field_pivots(p_in, fsx=S.FIELD_SPACING_X, fsy=S.FIELD_SPACING_Y, nf=3):
    """Pivot coordinates of (2*nf+1)^2 fields of 4x4, field (0,0) local index (0..3, 0..3)."""
    sx, sy = 3 * p_in + fsx, 3 * p_in + fsy
    pts = {}
    for fi in range(-nf, nf + 1):
        for fj in range(-nf, nf + 1):
            for i in range(4):
                for j in range(4):
                    pts[(fi, fj, i, j)] = np.array([fi * sx + i * p_in, fj * sy + j * p_in, 0.0])
    return pts, sx * sy / 16.0


def _field_worker(args):
    p_in, i, j, az, el = args
    sun = pd.DataFrame({"az": az, "el": el})
    R = S.orientations(sun, S.PLANT_ROTATION)
    sv = S.unit_vectors(az - S.PLANT_ROTATION, el)
    pts, _ = field_pivots(p_in)
    me = pts[(0, 0, i, j)]
    offs = [v - me for k, v in pts.items() if k != (0, 0, i, j) and np.hypot(*(v - me)[:2]) <= REACH_M]
    eng = ShadowEngine(S.make_geo())
    origin = np.zeros(3)
    return np.array([eng.calculate_loss(origin, R[k], [(o, R[k]) for o in offs], sv[k])[0]
                     for k in range(len(az))])


def field_aware():
    from multiprocessing import Pool
    t0 = time.time()
    sun = S.load_sun_pvlib("2025-01-01", "2026-01-01")
    sun = sun[sun.index.minute % FIELD_STEP_MIN == 0]
    sun = sun[sun["el"] >= S.MIN_ELEVATION]
    dni_w = S.DNI()(sun.index.tz_convert(S.TZ).tz_localize(None))
    summ = json.load(open(S.RESULTS / "summary.json"))
    p5 = float(np.ceil(summ["B_uniform"]["5cm"]["min_pitch_m"] * 100) / 100)
    p10 = float(np.ceil(summ["B_uniform"]["10cm"]["min_pitch_m"] * 100) / 100)
    rows = []
    for p_in in [S.PITCH_X, p5, p10]:
        jobs = [(p_in, i, j, sun["az"].values, sun["el"].values) for i in range(4) for j in range(4)]
        with Pool() as pool:
            losses = pool.map(_field_worker, jobs)
        per_pos = [float((dni_w * l).sum() / dni_w.sum()) for l in losses]
        _, area = field_pivots(p_in)
        rows.append(dict(layout=f"4x4 fields, inner pitch {p_in:.2f} m, field gaps "
                                f"{S.FIELD_SPACING_X}/{S.FIELD_SPACING_Y} m",
                         inner_pitch_m=p_in, area_per_panel_m2=area,
                         annual_shading_loss_pct=100 * float(np.mean(per_pos)),
                         min_position_pct=100 * min(per_pos), max_position_pct=100 * max(per_pos)))
        print(rows[-1])
    df = pd.DataFrame(rows)
    df["gain_vs_current_pct_points"] = df.iloc[0]["annual_shading_loss_pct"] - df["annual_shading_loss_pct"]
    df["area_vs_current_pct"] = 100 * (df["area_per_panel_m2"] / df.iloc[0]["area_per_panel_m2"] - 1)
    df.to_csv(S.RESULTS / "shading_annual_field_layout.csv", index=False)
    print(df.round(2).to_string(index=False))
    print(f"Done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    if "--fields" in sys.argv:
        field_aware()
    else:
        main()
