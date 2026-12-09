#!/usr/bin/env python3
"""
Yield-strategy study: plan, simulate and verify clash avoidance for every day of the season.

Strategies
  ALL   every panel lowers its elevation together (azimuth keeps tracking); 100 % of panels off sun
  HALF  checkerboard: one half keeps tracking, the other half moves in azimuth AND elevation
        (two-axis evasive move found by shortest-path search); 50 % of panels off sun
  BEST  per day the cheaper of the two that is feasible and passes verification

Run from the repository root:
    python studies/yield_strategy_2026_12/run_study.py                 # headline case, full verification
    python studies/yield_strategy_2026_12/run_study.py --sensitivity   # motor speed, margins, depth, clearance
    python studies/yield_strategy_2026_12/run_study.py --export-app-format OUT_DIR   # ALL plan as monthly CSVs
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


def plans_for_day(sm, az_loc, el, v_motor, v_plan, tm, el_mismatch=P.EL_MISMATCH):
    a = P.plan_day_all(sm, az_loc, el, v_motor, v_plan, tm, el_mismatch)
    b = P.plan_day(sm, az_loc, el, v_motor, v_plan, tm)
    ones = np.ones(len(el), bool)
    pa = dict(azT=a["azT"], elT=a["el"], trackT=a["track"], azY=a["azT"], elY=a["el"], trackY=a["track"])
    pb = dict(azT=b["azT"], elT=b["elT"], trackT=ones, azY=b["azY"], elY=b["elY"], trackY=b["track"])
    p0 = dict(azT=a["azT"], elT=a["elT"], trackT=ones, azY=a["azT"], elY=a["elT"], trackY=ones)
    return a, b, pa, pb, p0


def season(geom, v_motor=P.V_MOTOR, v_plan=P.V_PLAN, tm=P.TIME_MARGIN_S, dilate=True, elT_lo=60.0,
           full_verify=True, sun=None, dni=None, keep_tables=False, label="", el_mismatch=P.EL_MISMATCH):
    t0 = time.time()
    sm = M.SafeMap(geom, elT_lo=elT_lo, dilate=dilate)
    sun = S.load_sun_csv(MONTHS) if sun is None else sun
    dni = S.DNI() if dni is None else dni
    sc_full = E.scenarios(int(P.TIME_MARGIN_S), 0.5)
    sc = sc_full if full_verify else sc_full[:3]
    rows, tables = [], {}
    for day, d in sun.groupby(sun.index.normalize()):
        if len(d) < 1440 or d["el"].max() < elT_lo + 5:
            continue
        az_loc, el = d["az"].values - ROT, d["el"].values
        a, b, pa, pb, p0 = plans_for_day(sm, az_loc, el, v_motor, v_plan, tm, el_mismatch)
        if a["events"] == 0:
            continue
        t1 = pd.date_range(d.index[0], periods=(len(d) - 1) * 60 + 1, freq="1s")
        w = dni((t1 + pd.Timedelta(hours=TZ_H)).tz_localize(None)) / 3600.0        # Wh/m2 per second
        s0 = E.simulate(az_loc, el, p0, v_motor)
        base_off = E.off_sun(s0["azT"], s0["elT"], s0["sun_az"], s0["sun_el"], geom.min_el)
        tt = E.clash_series(s0["azT"], s0["elT"], s0["azY"], s0["elY"], 0, 0.0, 0.0, 0.0, *geom.args())
        row = dict(date=str(day.date()), sun_el_max=float(el.max()), tt_clash_min=tt.sum() / 60.0,
                   tt_dni_wh=float((w * tt).sum()))
        sims = {}
        for name, plan, feas in (("all", pa, a["feasible"]), ("half", pb, b["feasible"])):
            row[f"{name}_feasible"] = bool(feas)
            if not feas:
                row.update({f"{name}_off_min": np.nan, f"{name}_loss_wh": np.nan, f"{name}_bad_s": np.nan,
                            f"{name}_clearance_cm": np.nan})
                continue
            sim = E.simulate(az_loc, el, plan, v_motor)
            sims[name] = sim
            offT = E.off_sun(sim["azT"], sim["elT"], sim["sun_az"], sim["sun_el"], geom.min_el) & ~base_off
            offY = E.off_sun(sim["azY"], sim["elY"], sim["sun_az"], sim["sun_el"], geom.min_el) & ~base_off
            ver = E.verify(sim, geom, sc)
            row[f"{name}_off_min"] = float(offY.sum() / 60.0)
            row[f"{name}_offT_min"] = float(offT.sum() / 60.0)
            row[f"{name}_loss_wh"] = float((w * (0.5 * offT + 0.5 * offY)).sum())
            row[f"{name}_bad_s"] = int(max(ver.values()))
            row[f"{name}_bad_nominal_s"] = int(ver["nominal"])
            row[f"{name}_clearance_cm"] = E.min_clearance(sim, geom) if full_verify else np.nan
        cands = [(row[f"{n}_loss_wh"], n) for n in ("half", "all") if row[f"{n}_feasible"] and row[f"{n}_bad_s"] == 0]
        row["best"] = min(cands)[1] if cands else "none"
        row["best_loss_wh"] = min(cands)[0] if cands else np.nan
        rows.append(row)
        if keep_tables:
            tables[str(day.date())] = dict(index=d.index, sun_az=d["az"].values, sun_el=el, a=a, b=b, best=row["best"])
    df = pd.DataFrame(rows)
    print(f"[{label}] {len(df)} event days in {time.time()-t0:.0f} s")
    return df, tables


def summarise(df, annual_dni_kwh):
    def pct(col):
        return 100.0 * df[col].sum() / 1000.0 / annual_dni_kwh
    out = dict(event_days=int(len(df)),
               tt_clash_hours=float(df.tt_clash_min.sum() / 60.0),
               bound_all_pct=pct("tt_dni_wh"), bound_half_pct=0.5 * pct("tt_dni_wh"),
               all_feasible_days=int(df.all_feasible.sum()), half_feasible_days=int(df.half_feasible.sum()),
               all_off_hours=float(df.all_off_min.sum() / 60.0),
               half_off_hours_on_feasible_days=float(df.half_off_min.sum() / 60.0),
               all_loss_pct=pct("all_loss_wh"),
               all_verify_fail_days=int((df.all_bad_s > 0).sum()),
               half_verify_fail_days=int((df.half_bad_s > 0).sum()),
               best_loss_pct=pct("best_loss_wh"),
               best_choice_days=df.best.value_counts().to_dict())
    both = df[df.half_feasible & (df.half_bad_s == 0)]
    out["half_loss_pct_on_its_days"] = 100.0 * both.half_loss_wh.sum() / 1000.0 / annual_dni_kwh
    out["all_loss_pct_on_those_days"] = 100.0 * both.all_loss_wh.sum() / 1000.0 / annual_dni_kwh
    return out


def export_tables(tables, path):
    """One row per minute for every event day: commands for both checkerboard groups (true azimuth)."""
    frames = []
    for day, t in tables.items():
        a, b, best = t["a"], t["b"], t["best"]
        n = len(t["sun_el"])
        wrap = lambda x: (x + ROT) % 360.0
        if best == "half":
            ya, ye, ytr = wrap(b["azY"]), b["elY"], b["track"]
            ta, te, ttr = t["sun_az"], t["sun_el"], np.ones(n, bool)
        else:
            ya, ye, ytr = wrap(a["azT"]), a["el"], a["track"]
            ta, te, ttr = ya, ye, ytr
        ytr = np.asarray(ytr, bool)
        ttr = np.asarray(ttr, bool)
        ya = np.where(ytr, t["sun_az"], ya)
        ye = np.where(ytr, t["sun_el"], ye)
        ta = np.where(ttr, t["sun_az"], ta)
        te = np.where(ttr, t["sun_el"], te)
        active = ~(ytr & ttr)
        if not active.any():
            continue
        i0, i1 = max(0, np.nonzero(active)[0][0] - 2), min(n - 1, np.nonzero(active)[0][-1] + 2)
        sl = slice(i0, i1 + 1)
        frames.append(pd.DataFrame({
            "time_utc": t["index"][sl].strftime("%Y-%m-%d %H:%M"),
            "strategy": "HALF" if best == "half" else "ALL",
            "sun_az": np.round(t["sun_az"][sl], 4), "sun_el": np.round(t["sun_el"][sl], 4),
            "groupA_az": np.round(ta[sl], 3), "groupA_el": np.round(te[sl], 3),
            "groupA_mode": np.where(ttr[sl], "TRACKING", "AVOID"),
            "groupB_az": np.round(ya[sl], 3), "groupB_el": np.round(ye[sl], 3),
            "groupB_mode": np.where(ytr[sl], "TRACKING", "AVOID")}))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(path, index=False)
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    sun = S.load_sun_csv(MONTHS)
    dni = S.DNI()
    yr = pd.date_range("2025-01-01", "2026-01-01", freq="1min", inclusive="left")
    annual = float(dni(yr).sum() / 60.0 / 1000.0)
    geom = C.Geometry()
    df, tables = season(geom, sun=sun, dni=dni, keep_tables=True, label="headline")
    df.to_csv(RESULTS / "daily.csv", index=False)
    summ = dict(inputs=dict(depth=geom.depth, clearance=geom.clearance, pitch=geom.pitch, v_motor=P.V_MOTOR,
                            v_plan=P.V_PLAN, time_margin_s=P.TIME_MARGIN_S, pointing_margin_deg=0.5,
                            annual_dni_kwh_m2=annual),
                headline=summarise(df, annual))
    tab = export_tables(tables, RESULTS / "avoidance_table.csv")
    summ["table_rows"] = int(len(tab))
    json.dump(summ, open(RESULTS / "summary.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(summ["headline"], indent=1, default=str))


def sensitivity():
    RESULTS.mkdir(exist_ok=True)
    sun = S.load_sun_csv(MONTHS)
    dni = S.DNI()
    yr = pd.date_range("2025-01-01", "2026-01-01", freq="1min", inclusive="left")
    annual = float(dni(yr).sum() / 60.0 / 1000.0)
    cases = [
        ("headline: depth 0.15 m, 5 cm, motor 5", dict()),
        ("no margins (plan at 5, no timing, no pointing)", dict(v_plan=5.0, tm=0.0, dilate=False, el_mismatch=0)),
        ("timing margin 10 s instead of 30 s", dict(tm=10.0, el_mismatch=1)),
        ("motor 2.5 deg/min", dict(v_motor=2.5, v_plan=2.0)),
        ("motor 10 deg/min", dict(v_motor=10.0, v_plan=8.0)),
        ("motor 20 deg/min", dict(v_motor=20.0, v_plan=16.0)),
        ("clearance 10 cm", dict(geom=C.Geometry(clearance=0.10), elT_lo=55.0)),
        ("depth 0.30 m", dict(geom=C.Geometry(depth=0.30), elT_lo=50.0)),
        ("depth 0.45 m", dict(geom=C.Geometry(depth=0.45), elT_lo=40.0)),
    ]
    out = {}
    for name, kw in cases:
        geom = kw.pop("geom", C.Geometry())
        df, _ = season(geom, sun=sun, dni=dni, full_verify=False, label=name, **kw)
        out[name] = summarise(df, annual)
        print(name, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[name].items()}, default=str), flush=True)
        json.dump(out, open(RESULTS / "sensitivity.json", "w"), indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))


def export_app_format(out_dir):
    """ALL strategy in the desktop app's export format: the monthly sun CSV plus three columns
    ('Stow Elevation DEG', 'Stow Azimuth DEG', 'Stow mode'). The columns apply to EVERY panel."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    geom = C.Geometry()
    sm = M.SafeMap(geom)
    for (y, m) in MONTHS:
        src = S.SUN_DIR / f"{y}_{m:02d}.csv"
        raw = pd.read_csv(src)
        sun = S.load_sun_csv([(y, m)])
        el_out = sun["el"].values.copy()
        az_out = sun["az"].values.copy()
        mode = np.full(len(sun), "TRACKING", dtype=object)
        pos = 0
        for day, d in sun.groupby(sun.index.normalize()):
            n = len(d)
            if n == 1440 and d["el"].max() >= sm.elT_lo + 5:
                a = P.plan_day_all(sm, d["az"].values - ROT, d["el"].values)
                if a["events"] and a["feasible"]:
                    off = ~a["track"]
                    el_out[pos:pos + n][off] = a["el"][off]
                    az_out[pos:pos + n][off] = (a["azT"][off] + ROT) % 360.0
                    mode[pos:pos + n][off] = "CLASH_AVOIDANCE"
            pos += n
        assert len(raw) == len(sun)
        raw["Stow Elevation DEG"] = np.round(el_out, 4)
        raw["Stow Azimuth DEG"] = np.round(az_out, 4)
        raw["Stow mode"] = mode
        raw.to_csv(out_dir / f"{y}_{m:02d}_all_dip.csv", index=False)
        print(f"{y}-{m:02d}: {int((mode != 'TRACKING').sum())} avoidance minutes -> {out_dir / f'{y}_{m:02d}_all_dip.csv'}")


if __name__ == "__main__":
    if "--sensitivity" in sys.argv:
        sensitivity()
    elif "--export-app-format" in sys.argv:
        export_app_format(sys.argv[sys.argv.index("--export-app-format") + 1])
    else:
        main()
