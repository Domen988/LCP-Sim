#!/usr/bin/env python3
"""
Evaluate the two stow strategies that already exist in the desktop app
(lcp/analysis/stow_strategy.py) with this study's simulator and verifier.

The generator is called exactly as the GUI calls it ("Stow Strategy Generator" panel, default
values): Clash Contour (buffer 0.5 deg) and Counter-Rotation (stow elevation 30 deg, offset 45 deg,
min gap 5 min), motor speed 5 deg/min, on a 1-min simulation of Oct 2025 - Feb 2026.

    python studies/yield_strategy_2026_12/eval_existing.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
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
import ys_plan as P  # noqa: E402

from lcp.analysis.contour_map import ContourMapper  # noqa: E402
from lcp.analysis.stow_strategy import StowStrategyGenerator  # noqa: E402

RESULTS = HERE / "results"
ROT = S.PLANT_ROTATION
MONTHS = [(2025, 10), (2025, 11), (2025, 12), (2026, 1), (2026, 2)]
TZ_H = 2


def make_source_sim(sun, geom, folder: Path):
    """timeseries.csv + config.json in the app's saved-simulation format (sun-up minutes, UTC)."""
    d = sun[sun["el"] > 0]
    az_loc = d["az"].values - ROT
    tt = E.clash_series(az_loc, d["el"].values, az_loc, d["el"].values, 0, 0.0, 0.0, 0.0, *geom.args())
    ts = pd.DataFrame({"time": d.index.tz_localize(None).strftime("%Y-%m-%dT%H:%M:%S"),
                       "sun_az": d["az"].values, "sun_el": d["el"].values, "safety": tt,
                       "act_w": 0.0, "theo_w": 0.0})
    folder.mkdir(parents=True, exist_ok=True)
    ts.to_csv(folder / "timeseries.csv", index=False)
    cfg = {"geometry": {"width": geom.width, "length": geom.width, "thickness": geom.depth,
                        "pivot_offset": [0.0, 0.0, geom.off], "pivot_depth": geom.pivot_depth},
           "config": {"grid_pitch_x": geom.pitch, "grid_pitch_y": geom.pitch, "tolerance": geom.clearance,
                      "total_panels": 240, "plant_rotation": ROT, "min_elevation": geom.min_el,
                      "field_spacing_x": 2.3, "field_spacing_y": 2.4, "sun_source": "csv",
                      "duration_days": 151, "timestep_min": 1}}
    json.dump(cfg, open(folder / "config.json", "w"))
    return ts


def run_generator(mode, folder: Path, contour_path=None):
    gen = StowStrategyGenerator(strategy_mode=mode, min_safe_interval_min=5, safe_stow_el=30.0,
                                westward_offset_deg=45.0, max_motor_speed_deg_per_min=5.0,
                                contour_map_path=contour_path, el_buffer=0.5)
    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        df = gen.process_csv(str(folder / "timeseries.csv"), str(folder / "config.json"))
    log = buf.getvalue()
    return df, log, time.time() - t0


def evaluate(df, sun, geom, dni, apply_to_all=False, label="", v_motor=P.V_MOTOR):
    """df: generator output (time, sun_az, sun_el, stow_az, stow_el, mode) at 1-min, sun-up rows."""
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize("UTC")
    df = df.set_index("time")
    df.index = df.index.as_unit("ns")
    geom0 = C.Geometry(width=geom.width, depth=geom.depth, pivot_depth=geom.pivot_depth, pitch=geom.pitch,
                       clearance=0.0, min_el=geom.min_el)
    sc = E.scenarios()
    rows = []
    for day, d in sun.groupby(sun.index.normalize()):
        if len(d) < 1440:
            continue
        g = df.reindex(d.index)
        mode = g["mode"].fillna("TRACKING").values
        if (mode == "TRACKING").all():
            continue
        az_loc, el = d["az"].values - ROT, d["el"].values
        az_s, el_s = P.interp_dir(az_loc, el, 1)                 # 1-min sun in (-180, 180]
        trackY = mode == "TRACKING"
        yaz = ((g["stow_az"].fillna(d["az"]).values - ROT + 180.0) % 360.0) - 180.0
        yel = g["stow_el"].fillna(d["el"]).values
        # continuous azimuth through the manoeuvre (shortest way between rows)
        yaz = np.degrees(np.unwrap(np.radians(yaz)))
        yaz = np.where(trackY, az_s, yaz)
        yel = np.where(trackY, el_s, yel)
        ones = np.ones(len(el), bool)
        if apply_to_all:
            plan = dict(azT=yaz, elT=yel, trackT=trackY, azY=yaz, elY=yel, trackY=trackY)
        else:
            plan = dict(azT=az_s, elT=el_s, trackT=ones, azY=yaz, elY=yel, trackY=trackY)
        p0 = dict(azT=az_s, elT=el_s, trackT=ones, azY=az_s, elY=el_s, trackY=ones)
        sim = E.simulate(az_loc, el, plan, v_motor)
        s0 = E.simulate(az_loc, el, p0, v_motor)
        base_off = E.off_sun(s0["azT"], s0["elT"], s0["sun_az"], s0["sun_el"], geom.min_el)
        offT = E.off_sun(sim["azT"], sim["elT"], sim["sun_az"], sim["sun_el"], geom.min_el) & ~base_off
        offY = E.off_sun(sim["azY"], sim["elY"], sim["sun_az"], sim["sun_el"], geom.min_el) & ~base_off
        t1 = pd.date_range(d.index[0], periods=(len(d) - 1) * 60 + 1, freq="1s")
        w = dni((t1 + pd.Timedelta(hours=TZ_H)).tz_localize(None)) / 3600.0
        ver = E.verify(sim, geom, sc)
        contact = E.verify(sim, geom0, sc[:1])["nominal"]
        na = ~trackY
        step_az = np.abs(np.diff(yaz))[na[1:] | na[:-1]]
        step_el = np.abs(np.diff(yel))[na[1:] | na[:-1]]
        rows.append(dict(date=str(day.date()), sun_el_max=float(el.max()),
                         off_min=float(offY.sum() / 60.0), offT_min=float(offT.sum() / 60.0),
                         loss_wh=float((w * (0.5 * offT + 0.5 * offY)).sum()),
                         clearance_violation_s=int(ver["nominal"]), contact_s=int(contact),
                         worst_scenario_s=int(max(ver.values())),
                         table_max_az_rate=float(step_az.max()) if len(step_az) else 0.0,
                         table_max_el_rate=float(step_el.max()) if len(step_el) else 0.0))
    out = pd.DataFrame(rows)
    print(f"[{label}] {len(out)} days with a manoeuvre; days with clearance violations: "
          f"{int((out.clearance_violation_s > 0).sum())}, with physical contact: {int((out.contact_s > 0).sum())}")
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    geom = C.Geometry()
    sun = S.load_sun_csv(MONTHS)
    dni = S.DNI()
    yr = pd.date_range("2025-01-01", "2026-01-01", freq="1min", inclusive="left")
    annual = float(dni(yr).sum() / 60.0 / 1000.0)
    summary = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "season"
        make_source_sim(sun, geom, src)
        # clash contour from the same simulation (what "Clash Contour Mapping" does)
        with contextlib.redirect_stdout(io.StringIO()):
            contour = ContourMapper(output_dir=str(tmp / "Safe Elevation Contours")).generate_map(str(src), "season")
        cl = json.load(open(contour))["clash_contour"]
        summary["contour"] = dict(points=len(cl), az_min=cl[0][0], az_max=cl[-1][0],
                                  el_min=min(p[1] for p in cl), el_max=max(p[1] for p in cl))
        cases = [("clash_contour_half", "Clash Contour", contour, False),
                 ("clash_contour_all", "Clash Contour", contour, True),
                 ("counter_rotation_half", "Counter-Rotation", None, False)]
        outputs = {}
        for key, mode, cpath, to_all in cases:
            if mode not in outputs:
                df, log, secs = run_generator(mode, src, cpath)
                outputs[mode] = (df, log, secs)
                print(f"generator '{mode}' ran in {secs:.0f} s; last log lines: {log.strip().splitlines()[-3:]}")
            df, log, secs = outputs[mode]
            ideal = evaluate(df, sun, geom, dni, apply_to_all=to_all, label=key + " (ideal motors)", v_motor=600.0)
            res = evaluate(df, sun, geom, dni, apply_to_all=to_all, label=key)
            res.to_csv(RESULTS / f"existing_{key}.csv", index=False)
            summary[key] = dict(
                ideal_motor_days_with_clearance_violation=int((ideal.clearance_violation_s > 0).sum()),
                ideal_motor_clearance_violation_minutes=float(ideal.clearance_violation_s.sum() / 60.0),
                ideal_motor_days_with_physical_contact=int((ideal.contact_s > 0).sum()),
                ideal_motor_physical_contact_minutes=float(ideal.contact_s.sum() / 60.0),
                days=int(len(res)), off_sun_hours=float(res.off_min.sum() / 60.0),
                loss_pct_of_annual_dni=100.0 * res.loss_wh.sum() / 1000.0 / annual,
                days_with_clearance_violation=int((res.clearance_violation_s > 0).sum()),
                clearance_violation_minutes=float(res.clearance_violation_s.sum() / 60.0),
                days_with_physical_contact=int((res.contact_s > 0).sum()),
                physical_contact_minutes=float(res.contact_s.sum() / 60.0),
                days_failing_any_scenario=int((res.worst_scenario_s > 0).sum()),
                max_table_az_rate_deg_per_min=float(res.table_max_az_rate.max()),
                max_table_el_rate_deg_per_min=float(res.table_max_el_rate.max()),
                generator_log_tail=log.strip().splitlines()[-4:])
    json.dump(summary, open(RESULTS / "existing_summary.json", "w"), indent=2,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
