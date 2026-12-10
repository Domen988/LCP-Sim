#!/usr/bin/env python3
"""
Fault behaviour: one panel stops (drive fault) while its neighbours keep moving.

For a set of days and for every minute t0 between 08:00 and 12:00 UTC the panel is frozen in the
pose it has at t0; its four neighbours continue as planned. Reported: how often that ends in a
clearance violation / in physical contact the same day, and how long it takes.

Cases
  tracking   no avoidance strategy at all: frozen panel among tracking neighbours
  ALL        frozen panel among neighbours that follow the ALL-DIP plan
  HALF-Y     a yielding panel freezes, tracking neighbours continue
  HALF-T     a tracking panel freezes, yielding neighbours continue their plan

    python studies/yield_strategy_2026_12/fault_analysis.py            # drives 5 deg/min (first report)
    python studies/yield_strategy_2026_12/fault_analysis.py 10         # drives 10 deg/min, checkerboard only
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "spacing_2026_12"))
import spacing_study as S  # noqa: E402
import ys_core as C  # noqa: E402
import ys_eval as E  # noqa: E402
import ys_map as M  # noqa: E402
import ys_plan as P  # noqa: E402
import run_study as RS  # noqa: E402

DAYS = ["2025-10-28", "2025-11-05", "2025-11-21", "2025-12-21", "2026-01-21", "2026-02-10"]


@njit(parallel=True, cache=True)
def first_clash(az_fix, el_fix, az_mov, el_mov, t0s, p, hw, ht, off, min_el):
    """For each t0: seconds until the panel frozen at pose(t0) of the FIX series is closer than the
    clearance to a neighbour following the MOV series; -1 if never (until the end of the arrays)."""
    out = np.full(len(t0s), -1, dtype=np.int64)
    n = len(az_mov)
    for k in prange(len(t0s)):
        A = np.empty((3, 3))
        B = np.empty((3, 3))
        t0 = t0s[k]
        fa, fe = az_fix[t0], el_fix[t0]
        for t in range(t0, n):
            if C.clash_any4(az_mov[t], el_mov[t], fa, fe, p, hw, ht, off, min_el, A, B):
                out[k] = t - t0
                break
    return out


def stats(tt):
    hit = tt >= 0
    if not hit.any():
        return dict(share_pct=0.0, min_min=None, median_min=None)
    return dict(share_pct=float(100.0 * hit.mean()), min_min=float(tt[hit].min() / 60.0),
                median_min=float(np.median(tt[hit]) / 60.0))


def main(v_motor=None):
    vm = P.V_MOTOR if v_motor is None else float(v_motor)
    vp = P.V_PLAN if v_motor is None else 0.8 * float(v_motor)
    geom = C.Geometry()
    g0 = C.Geometry(clearance=0.0)
    sm = M.SafeMap(geom)
    sun = S.load_sun_csv([(2025, 10), (2025, 11), (2025, 12), (2026, 1), (2026, 2)])
    t0s = np.arange(8 * 3600, 12 * 3600 + 1, 60)             # every minute 08:00-12:00 UTC (10:00-14:00 SAST)
    rows = []
    for day in DAYS:
        d = sun.loc[day]
        az, el = d["az"].values - RS.ROT, d["el"].values
        a, b, pa, pb, p0 = RS.plans_for_day(sm, az, el, vm, vp, P.TIME_MARGIN_S)
        sims = {"tracking": E.simulate(az, el, p0, vm)}
        cases = [("tracking", sims["tracking"], "T", "T")]
        if v_motor is None:
            sims["ALL"] = E.simulate(az, el, pa, vm)
            cases.append(("ALL", sims["ALL"], "T", "T"))
        if b["feasible"]:
            sims["HALF"] = E.simulate(az, el, pb, vm)
        if "HALF" in sims:
            cases += [("HALF-Y", sims["HALF"], "Y", "T"), ("HALF-T", sims["HALF"], "T", "Y")]
        for name, sim, fix, mov in cases:
            args = (sim["az" + fix], sim["el" + fix], sim["az" + mov], sim["el" + mov], t0s)
            clr = stats(first_clash(*args, *geom.args()))
            con = stats(first_clash(*args, *g0.args()))
            rows.append(dict(date=day, sun_el_max=float(el.max()), case=name,
                             clearance_violation_share_pct=clr["share_pct"], clearance_min_min=clr["min_min"],
                             contact_share_pct=con["share_pct"], contact_min_min=con["min_min"],
                             contact_median_min=con["median_min"]))
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(RS.RESULTS / ("fault_analysis.csv" if v_motor is None else f"fault_analysis_{vm:g}.csv"), index=False)
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
