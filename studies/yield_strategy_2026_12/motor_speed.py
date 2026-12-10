#!/usr/bin/env python3
"""
Minimum motor speed for the checkerboard strategy (half of the panels yield, the other half tracks).

For each motor speed the yielding half is planned for every event day of the season
(project sun tables, Jul 2025 - Mar 2026), simulated at 1 s and verified.

  python studies/yield_strategy_2026_12/motor_speed.py            # scan, equal speed on both axes (resumes)
  python studies/yield_strategy_2026_12/motor_speed.py --axes     # different speeds on azimuth and elevation (resumes)

Planning speed is 80 % of the motor speed; the planner moves on a 1 deg grid at 1-min knots,
so planning speeds are whole deg/min and the motor-speed resolution of the scan is 1.25 deg/min.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "spacing_2026_12"))
import spacing_study as S  # noqa: E402
import ys_core as C  # noqa: E402
import ys_eval as E  # noqa: E402
import ys_map as M  # noqa: E402
import ys_plan as P  # noqa: E402

RESULTS = HERE / "results"
ROT = S.PLANT_ROTATION
MONTHS = [(2025, m) for m in range(7, 13)] + [(2026, m) for m in range(1, 4)]
TZ_H = 2


def annual_dni(dni):
    yr = pd.date_range("2025-01-01", "2026-01-01", freq="1min", inclusive="left")
    return float(dni(yr).sum() / 60.0 / 1000.0)


def half_season(sm, sun, dni, v_motor, v_plan, tm=P.TIME_MARGIN_S, sc=None, verify=True, keep=False):
    """Plan + simulate + verify the yielding half for every day. Returns (DataFrame, plans)."""
    geom = sm.geom
    rows, plans = [], {}
    for day, d in sun.groupby(sun.index.normalize()):
        if len(d) < 1440 or d["el"].max() < sm.elT_lo + 5:
            continue
        az_loc, el = d["az"].values - ROT, d["el"].values
        b = P.plan_day(sm, az_loc, el, v_motor, v_plan, tm)
        if b["events"] == 0:
            continue
        row = dict(date=str(day.date()), sun_el_max=float(el.max()), feasible=bool(b["feasible"]))
        if b["feasible"] and verify:
            ones = np.ones(len(el), bool)
            plan = dict(azT=b["azT"], elT=b["elT"], trackT=ones, azY=b["azY"], elY=b["elY"], trackY=b["track"])
            p0 = dict(plan, azY=b["azT"], elY=b["elT"], trackY=ones)
            sim = E.simulate(az_loc, el, plan, v_motor)
            s0 = E.simulate(az_loc, el, p0, v_motor)
            base_off = E.off_sun(s0["azT"], s0["elT"], s0["sun_az"], s0["sun_el"], geom.min_el)
            offY = E.off_sun(sim["azY"], sim["elY"], sim["sun_az"], sim["sun_el"], geom.min_el) & ~base_off
            t1 = pd.date_range(d.index[0], periods=(len(d) - 1) * 60 + 1, freq="1s")
            w = dni((t1 + pd.Timedelta(hours=TZ_H)).tz_localize(None)) / 3600.0
            ver = E.verify(sim, geom, sc)
            m = ~b["track"]
            row.update(off_min=float(offY.sum() / 60.0), loss_wh=float((w * 0.5 * offY).sum()),
                       track_lag_s=int(base_off.sum()),
                       bad_s=int(max(ver.values())), bad_nominal_s=int(ver["nominal"]),
                       clearance_cm=E.min_clearance(sim, geom),
                       elY_min=float(b["elY"][m].min()),
                       az_off_max=float(np.abs(b["azY"][m] - b["azT"][m]).max()),
                       rate_az=float(np.abs(np.diff(sim["azY"])).max() * 60.0),
                       rate_el=float(np.abs(np.diff(sim["elY"])).max() * 60.0))
        rows.append(row)
        if keep:
            plans[str(day.date())] = b
    return pd.DataFrame(rows), plans


def summarise(df, annual):
    ok = df[df.feasible]
    out = dict(event_days=int(len(df)), feasible_days=int(df.feasible.sum()),
               infeasible=[d for d in df.date[~df.feasible]])
    if len(ok) and "bad_s" in ok:
        out.update(verify_fail_days=int((ok.bad_s > 0).sum()),
                   off_hours=float(ok.off_min.sum() / 60.0),
                   loss_pct=float(100.0 * ok.loss_wh.sum() / 1000.0 / annual),
                   off_min_day_max=float(ok.off_min.max()), off_min_day_median=float(ok.off_min.median()),
                   clearance_cm_min=float(ok.clearance_cm.min()), elY_min=float(ok.elY_min.min()),
                   az_off_max=float(ok.az_off_max.max()),
                   rate_az_max=float(ok.rate_az.max()), rate_el_max=float(ok.rate_el.max()),
                   tracker_lag_days=int((ok.track_lag_s > 0).sum()))
    return out


def scan(plan_speeds=(4, 5, 6, 7, 8, 10, 12, 16), nomargin_speeds=(3, 4, 5, 6, 7, 8)):
    sun = S.load_sun_csv(MONTHS)
    dni = S.DNI()
    annual = annual_dni(dni)
    geom = C.Geometry()
    sm = M.SafeMap(geom)
    sm0 = M.SafeMap(geom, dilate=False)
    sc = E.scenarios(int(P.TIME_MARGIN_S), 0.5)
    path = RESULTS / "motor_speed.json"
    out = json.load(open(path)) if path.exists() else {"with margins": {}, "no margins": {}}
    for vp in plan_speeds:
        if f"{vp / 0.8:g}" in out["with margins"]:
            continue
        vm = vp / 0.8
        t0 = time.time()
        df, _ = half_season(sm, sun, dni, vm, float(vp), sc=sc)
        r = summarise(df, annual)
        out["with margins"][f"{vm:g}"] = r
        df.to_csv(RESULTS / f"motor_daily_plan{vp}.csv", index=False)
        print(f"motor {vm:5.2f} plan {vp:2d}: {r['feasible_days']}/{r['event_days']} days, "
              + (f"verify fail {r['verify_fail_days']}, off {r['off_hours']:.1f} h, loss {r['loss_pct']:.2f} %, "
                 f"rates az {r['rate_az_max']:.1f} el {r['rate_el_max']:.1f}" if "loss_pct" in r else "")
              + f"  [{time.time()-t0:.0f} s]", flush=True)
        json.dump(out, open(RESULTS / "motor_speed.json", "w"), indent=1)
    # theoretical limit: no timing margin, no pointing margin, plan at full motor speed
    for vp in nomargin_speeds:
        if f"{vp:g}" in out["no margins"]:
            continue
        t0 = time.time()
        df, _ = half_season(sm0, sun, dni, float(vp), float(vp), tm=0.0, sc=sc[:1])
        r = summarise(df, annual)
        out["no margins"][f"{vp:g}"] = r
        print(f"NO MARGINS motor {vp}: {r['feasible_days']}/{r['event_days']} days, "
              + (f"nominal fail {r['verify_fail_days']}, off {r['off_hours']:.1f} h, loss {r['loss_pct']:.2f} %" if "loss_pct" in r else "")
              + f"  [{time.time()-t0:.0f} s]", flush=True)
        json.dump(out, open(RESULTS / "motor_speed.json", "w"), indent=1)


def axes(pairs=None):
    """Different speeds on the two axes: (azimuth, elevation) planning speed in deg/min.
    Default: a cross through the design point (8, 8). Fully verified like the main scan."""
    sun = S.load_sun_csv(MONTHS)
    dni = S.DNI()
    annual = annual_dni(dni)
    sm = M.SafeMap(C.Geometry())
    sc = E.scenarios(int(P.TIME_MARGIN_S), 0.5)
    pairs = pairs or [(8, 4), (8, 3), (8, 2), (8, 1), (7, 8), (6, 8), (5, 8)]
    path = RESULTS / "motor_axes.json"
    out = json.load(open(path)) if path.exists() else {}
    for va, ve in pairs:
        key = f"{va / 0.8:g}|{ve / 0.8:g}"
        if key in out:
            continue
        t0 = time.time()
        df, _ = half_season(sm, sun, dni, (va / 0.8, ve / 0.8), (float(va), float(ve)), sc=sc)
        r = summarise(df, annual)
        out[key] = dict(feasible_days=r["feasible_days"], event_days=r["event_days"],
                        **({k: r[k] for k in ("verify_fail_days", "off_hours", "loss_pct", "off_min_day_max", "elY_min")}
                           if r["feasible_days"] == r["event_days"] else {}))
        print(key, out[key], f"[{time.time()-t0:.0f} s]", flush=True)
        json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    axes() if "--axes" in sys.argv else scan()
