#!/usr/bin/env python3
"""
Build and check the two controller routes for the checkerboard strategy.

  Route A  declination map  (one table, every year)
  Route B  dated tables     (one table per date, regenerated per season)

Both are simulated second by second on five seasons and verified with the 27 error scenarios:
  2025/26  sun from the project tables
  2026/27 ... 2029/30  sun from pvlib (SPA)

  python studies/yield_strategy_2026_12/controller_study.py [motor_deg_per_min]             # build the map, check both routes
  python studies/yield_strategy_2026_12/controller_study.py 10 2026/27 --export-dated     # dated table of one season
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
import ys_controller as K  # noqa: E402
import ys_core as C  # noqa: E402
import ys_eval as E  # noqa: E402
import ys_map as M  # noqa: E402
import ys_plan as P  # noqa: E402

RESULTS = HERE / "results"
ROT = S.PLANT_ROTATION
TZ_H = 2
CSV_MONTHS = [(2025, m) for m in range(10, 13)] + [(2026, m) for m in range(1, 4)]
SEASONS = ["2025/26", "2026/27", "2027/28", "2028/29", "2029/30"]


def season_sun(label):
    y = int(label[:4])
    if label == "2025/26":
        sun = S.load_sun_csv(CSV_MONTHS)
        return sun[(sun.index >= "2025-10-08") & (sun.index < "2026-03-06")], "project sun tables"
    return S.load_sun_pvlib(f"{y}-10-08", f"{y+1}-03-06"), "pvlib SPA"


def run_day(route, d, sm, pm, v_motor, v_plan, sc, dni, full=True):
    geom = sm.geom
    az_loc, el = d["az"].values - ROT, d["el"].values
    sun_az, sun_el = P.interp_dir(az_loc, el, 60)
    t1 = d.index[0].timestamp() + np.arange(len(sun_az), dtype=np.float64)
    step = v_motor / 60.0
    azT, elT = P.follow(sun_az, step), P.follow(sun_el, step)
    row = dict(date=str(d.index[0].date()), sun_el_max=float(el.max()), feasible=True)
    if route in ("A", "A2"):
        # A : the lookup key (declination, hour angle) comes from the sun position group A follows
        # A2: the lookup runs on a different sun algorithm (NOAA) than the one group A follows
        caz, cel, mode, info = K.map_command(pm, t1, sun=(sun_az, sun_el) if route == "A" else None)
        row.update(map_row=info["row"], dec_noon=info["dec_noon"], dec_err=float(info["dec_noon"] - pm["dec"][info["row"]]))
    else:
        b = P.plan_day(sm, az_loc, el, v_motor, v_plan)
        row["feasible"] = bool(b["feasible"])
        if not b["feasible"]:
            return row, None
        caz, cel, mode = K.table_command(b["azY"], b["elY"], b["track"], sun_az, sun_el)
    azY, elY = P.follow(caz, step), P.follow(cel, step)
    sim = dict(sun_az=sun_az, sun_el=sun_el, azT=azT, elT=elT, azY=azY, elY=elY)
    ver = E.verify(sim, geom, sc)
    base_off = E.off_sun(azT, elT, sun_az, sun_el, geom.min_el)
    offY = E.off_sun(azY, elY, sun_az, sun_el, geom.min_el) & ~base_off
    tt = E.clash_series(azT, elT, azT, elT, 0, 0.0, 0.0, 0.0, *geom.args())
    w = dni((pd.DatetimeIndex((t1 * 1e9).astype("datetime64[ns]")) + pd.Timedelta(hours=TZ_H))) / 3600.0
    act = mode > 0
    seg = act[1:] & act[:-1]
    rate = lambda c: float(np.abs(np.diff(c))[seg].max() * 60.0) if seg.any() else 0.0
    row.update(avoid_min=float(act.sum() / 60.0), off_min=float(offY.sum() / 60.0),
               loss_wh=float((w * 0.5 * offY).sum()), tt_clash_min=float(tt.sum() / 60.0),
               bad_s=int(max(ver.values())), bad_nominal_s=int(ver["nominal"]),
               clearance_cm=E.min_clearance(sim, geom) if (full and act.any()) else np.nan,
               elY_min=float(elY[act].min()) if act.any() else np.nan,
               azY_min=float(azY[act].min()) if act.any() else np.nan,
               azY_max=float(azY[act].max()) if act.any() else np.nan,
               az_off_max=float(np.abs(azY[act] - azT[act]).max()) if act.any() else 0.0,
               rate_az=rate(caz), rate_el=rate(cel))
    return row, (sim, mode)


def summarise(df, annual):
    ok = df[df.feasible]
    ev = ok[ok.avoid_min > 0]
    return dict(days_checked=int(len(df)), avoid_days=int(len(ev)), infeasible_days=int((~df.feasible).sum()),
                first=str(ev.date.min()) if len(ev) else None, last=str(ev.date.max()) if len(ev) else None,
                verify_fail_days=int((ok.bad_s > 0).sum()), worst_bad_s=int(ok.bad_s.max()),
                nominal_fail_days=int((ok.bad_nominal_s > 0).sum()),
                off_hours=float(ok.off_min.sum() / 60.0), loss_pct=float(100.0 * ok.loss_wh.sum() / 1000.0 / annual),
                off_min_day_max=float(ok.off_min.max()), tt_clash_hours=float(ok.tt_clash_min.sum() / 60.0),
                clearance_cm_min=float(ev.clearance_cm.min()) if len(ev) else None,
                elY_min=float(ev.elY_min.min()) if len(ev) else None,
                azY_min=float(ev.azY_min.min()) if len(ev) else None, azY_max=float(ev.azY_max.max()) if len(ev) else None,
                az_off_max=float(ev.az_off_max.max()) if len(ev) else None,
                cmd_rate_az_max=float(ev.rate_az.max()) if len(ev) else None,
                cmd_rate_el_max=float(ev.rate_el.max()) if len(ev) else None)


def export_map_csv(rows, path):
    fr = []
    for dec, m0, n, az, el in zip(rows["dec"], rows["m0"], rows["n"], rows["az"], rows["el"]):
        if n == 0:
            continue
        tr = np.isnan(az)
        fr.append(pd.DataFrame({"declination_deg": round(float(dec), 4), "minute_from_solar_noon": m0 + np.arange(n),
                                "mode": np.where(tr, "TRACK", "AVOID"),
                                "azimuth_deg": np.where(tr, np.nan, np.round((az + ROT) % 360.0, 2)),
                                "elevation_deg": el}))
    out = pd.concat(fr, ignore_index=True)
    out.to_csv(path, index=False)
    return out


def main(v_motor):
    RESULTS.mkdir(exist_ok=True)
    v_plan = 0.8 * v_motor
    tag = f"{v_motor:g}".replace(".", "p")
    geom = C.Geometry()
    sm = M.SafeMap(geom)
    dni = S.DNI()
    yr = pd.date_range("2025-01-01", "2026-01-01", freq="1min", inclusive="left")
    annual = float(dni(yr).sum() / 60.0 / 1000.0)
    sc = E.scenarios(int(P.TIME_MARGIN_S), 0.5)

    t0 = time.time()
    npz, meta = RESULTS / f"declination_map_{tag}.npz", RESULTS / f"declination_map_{tag}.json"
    if npz.exists() and meta.exists() and "--rebuild" not in sys.argv:
        z = np.load(npz)
        pm = dict(dec=z["dec"], m_lo=int(z["m_lo"]), AZ=z["AZ"], EL=z["EL"])
        info = json.load(open(meta))
    else:
        rows = K.build_map(sm, v_motor, v_plan,
                           progress=lambda i, n, dec, b: (i % 40 == 0) and print(f"  row {i}/{n} dec {dec:.3f} events {b['events']} feasible {b['feasible']} cost {b['cost_min']:.0f}", flush=True))
        pm = K.pack_map(rows)
        np.savez_compressed(npz, dec=pm["dec"], m_lo=pm["m_lo"], AZ=pm["AZ"], EL=pm["EL"])
        tab = export_map_csv(rows, RESULTS / f"declination_map_{tag}.csv")
        nonempty = int((rows["n"] > 0).sum())
        info = dict(v_motor=v_motor, v_plan=v_plan, rows=int(len(rows["dec"])), rows_with_avoidance=nonempty,
                    rows_infeasible=int((~rows["feasible"]).sum()), table_rows=int(len(tab)),
                    dec_first_avoid=float(rows["dec"][rows["n"] > 0].max()), build_s=time.time() - t0,
                    empty_rows_at_edge=int((rows["dec"] > rows["dec"][rows["n"] > 0].max()).sum()))
        json.dump(info, open(meta, "w"), indent=1)
    print("map:", info, flush=True)

    out = dict(map=info, seasons={})
    for label in SEASONS:
        sun, src = season_sun(label)
        res = {}
        for route in ("A", "A2", "B"):
            t0 = time.time()
            rr = []
            for day, d in sun.groupby(sun.index.normalize()):
                if len(d) < 1440 or d["el"].max() < sm.elT_lo + 5:
                    continue
                r, _ = run_day(route, d, sm, pm, v_motor, v_plan, sc, dni)
                rr.append(r)
            df = pd.DataFrame(rr)
            df.to_csv(RESULTS / f"route{route}_{label.replace('/', '_')}_{tag}.csv", index=False)
            res[route] = summarise(df, annual)
            res[route]["sun"] = src
            print(label, route, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[route].items()}),
                  f"[{time.time()-t0:.0f} s]", flush=True)
        out["seasons"][label] = res
        json.dump(out, open(RESULTS / f"controller_routes_{tag}.json", "w"), indent=1)


def export_dated(label, v_motor):
    """Route B deliverable: the dated table of one season (UTC minutes, group B pose, compass azimuth)."""
    sm = M.SafeMap(C.Geometry())
    sun, _ = season_sun(label)
    frames = []
    for day, d in sun.groupby(sun.index.normalize()):
        if len(d) < 1440 or d["el"].max() < sm.elT_lo + 5:
            continue
        b = P.plan_day(sm, d["az"].values - ROT, d["el"].values, v_motor, 0.8 * v_motor)
        act = np.nonzero(~b["track"])[0]
        if b["events"] == 0 or len(act) == 0:
            continue
        assert b["feasible"]
        sl = slice(max(0, act[0] - 2), min(len(d) - 1, act[-1] + 2) + 1)
        tr = b["track"][sl]
        frames.append(pd.DataFrame({
            "time_utc": d.index[sl].strftime("%Y-%m-%d %H:%M"),
            "sun_azimuth_deg": np.round(d["az"].values[sl], 4), "sun_elevation_deg": np.round(d["el"].values[sl], 4),
            "groupB_mode": np.where(tr, "TRACK", "AVOID"),
            "groupB_azimuth_deg": np.where(tr, np.round(d["az"].values[sl], 4), np.round((b["azY"][sl] + ROT) % 360.0, 2)),
            "groupB_elevation_deg": np.where(tr, np.round(d["el"].values[sl], 4), b["elY"][sl])}))
    out = pd.concat(frames, ignore_index=True)
    path = RESULTS / f"dated_table_{label.replace('/', '_')}_{v_motor:g}.csv"
    out.to_csv(path, index=False)
    print(f"{path}: {len(out)} rows, {out.time_utc.str[:10].nunique()} days")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    vm = float(args[0]) if args else 10.0
    if "--export-dated" in sys.argv:
        export_dated(args[1] if len(args) > 1 else "2026/27", vm)
    else:
        main(vm)
