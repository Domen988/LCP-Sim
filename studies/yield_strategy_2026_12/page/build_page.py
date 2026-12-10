#!/usr/bin/env python3
"""
Assemble the team briefing page (one self-contained HTML file) from the study results.

    python studies/yield_strategy_2026_12/page/build_page.py [motor_deg_per_min]

Reads   results/motor_speed.json, results/controller_routes_<motor>.json, results/declination_map_<motor>.npz,
        results/routeA_2026_27_<motor>.csv, results/fault_analysis.csv, results/page_check.json (optional),
        the pitch and lift sweeps of the two earlier studies
Writes  LCP_clash_avoidance.html next to the study report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAGE = Path(__file__).resolve().parent
STUDY = PAGE.parent
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(STUDY.parent / "spacing_2026_12"))
import spacing_study as S  # noqa: E402
import ys_controller as K  # noqa: E402

RES = STUDY / "results"
ALPHABET = "".join(chr(c) for c in range(35, 127) if c not in (60, 92))      # 90 symbols, no '<' or backslash
TRACK = len(ALPHABET) - 1


def encode_map(npz):
    AZ, EL, m_lo = npz["AZ"], npz["EL"], int(npz["m_lo"])
    azmin = int(np.floor(np.nanmin(AZ))) if np.isfinite(AZ).any() else 0
    rows = []
    for az, el in zip(AZ, EL):
        ok = np.nonzero(~np.isnan(az))[0]
        if len(ok) == 0:
            rows.append([0, ""])
            continue
        i0, i1 = ok[0], ok[-1]
        s = []
        for a, e in zip(az[i0:i1 + 1], el[i0:i1 + 1]):
            if np.isnan(a):
                s.append(ALPHABET[0] * 2 + ALPHABET[TRACK])
            else:
                ia, ie = int(round(a)) - azmin, int(round(e)) - 15
                assert abs(a - round(a)) < 1e-6 and abs(e - round(e)) < 1e-6 and 0 <= ie < TRACK and 0 <= ia < len(ALPHABET) ** 2
                s.append(ALPHABET[ia // len(ALPHABET)] + ALPHABET[ia % len(ALPHABET)] + ALPHABET[ie])
        rows.append([int(m_lo + i0), "".join(s)])
    return dict(alphabet=ALPHABET, azmin=azmin, dec=[round(float(d), 5) for d in npz["dec"]], rows=rows)


def pitch_curve():
    """Clash hours per year against uniform pitch, 1 cm steps (parallel tracking, 5 cm clearance)."""
    cache = RES / "pitch_curve_fine.csv"
    if cache.exists():
        return pd.read_csv(cache)
    sun = S.densify(S.load_sun_csv(S.SEASON_MONTHS), S.DENSE_STEP_S, S.EL_MIN)
    a, e = np.radians(sun["az"].values - S.PLANT_ROTATION), np.radians(sun["el"].values)
    sa, ca, se, ce = np.sin(a), np.cos(a), np.sin(e), np.cos(e)
    day = sun.index.tz_convert(S.TZ).normalize()
    A, B = S.PANEL_W + 0.05, S.PANEL_T + 0.05
    out = []
    for p in np.round(np.arange(1.70, 2.3001, 0.01), 2):
        hit = np.zeros(len(a), bool)
        for vx, vy in ((p, 0.0), (0.0, p)):
            dx = vx * ca - vy * sa
            h = vx * sa + vy * ca
            hit |= (np.abs(dx) < A) & (np.abs(se * h) < A) & (np.abs(ce * h) < B)
        out.append(dict(pitch_m=p, clash_hours=hit.sum() * S.DENSE_STEP_S / 3600.0, clash_days=int(pd.Series(hit).groupby(day.values).any().sum())))
    df = pd.DataFrame(out)
    df.to_csv(cache, index=False)
    return df


def year_shift():
    """How far the same calendar date moves from one year to the next and after four years."""
    def noon(y, mth, d):
        t = pd.Timestamp(year=y, month=mth, day=d, hour=10, tz="UTC").timestamp()
        for _ in range(3):
            t -= float(K.noaa(np.array([t]))["ha"][0]) * 240.0
        return t, float(K.noaa(np.array([t]))["dec"][0])
    days = pd.date_range("2026-10-20", "2027-02-21", freq="1D")
    d1 = t1 = d4 = t4 = 0.0
    for day in days:
        for base in (0, 1, 2, 3):
            y = day.year + base
            if day.month == 2 and day.day == 29:
                continue
            ta, da = noon(y, day.month, day.day)
            tb, db = noon(y + 1, day.month, day.day)
            tc, dc = noon(y + 4, day.month, day.day)
            sod = lambda t: t % 86400.0
            d1, t1 = max(d1, abs(db - da)), max(t1, abs(sod(tb) - sod(ta)))
            d4, t4 = max(d4, abs(dc - da)), max(t4, abs(sod(tc) - sod(ta)))
    return d1, t1, d4, t4


def main(v_motor=10.0):
    tag = f"{v_motor:g}".replace(".", "p")
    ms = json.load(open(RES / "motor_speed.json"))
    routes = json.load(open(RES / f"controller_routes_{tag}.json"))
    npz = np.load(RES / f"declination_map_{tag}.npz")
    lift = pd.read_csv(STUDY.parent / "z_offset_2026_12" / "results" / "sweep_dz_checkerboard.csv")
    lift = lift[(lift.depth_m == 0.15) & (lift.clearance_cm == 5)]
    lift_min = float(pd.read_csv(STUDY.parent / "z_offset_2026_12" / "results" / "min_lift_vs_pitch.csv").query("clearance_cm == 5 and pitch_m == 1.7").min_lift_m.iloc[0])
    pc = pitch_curve()
    spacing = json.load(open(STUDY.parent / "spacing_2026_12" / "results" / "summary.json"))
    pitch_min = float(spacing["B_uniform"]["5cm"]["min_pitch_m"])          # smallest clash-free pitch for the real sun path
    dip = json.load(open(RES / "dip_only.json"))

    emap = encode_map(npz)
    n_entries = sum(len(r[1]) // 3 for r in emap["rows"])
    n_rows_used = sum(1 for r in emap["rows"] if r[1])

    cur = routes["seasons"]["2026/27"]["A"]
    sa = pd.read_csv(RES / f"routeA_2026_27_{tag}.csv")
    sa = sa[(sa.date >= "2026-10-12") & (sa.date <= "2027-03-01")]
    allA = [routes["seasons"][s]["A"] for s in routes["seasons"]]
    allB = [routes["seasons"][s]["B"] for s in routes["seasons"]]
    allA2 = [routes["seasons"][s]["A2"] for s in routes["seasons"]]
    a2_days, a2_s = sum(r["verify_fail_days"] for r in allA2), max(r["worst_bad_s"] for r in allA2)
    days_checked = sum(r["days_checked"] for r in allA)
    fails = sum(r["verify_fail_days"] for r in allA) + sum(r["verify_fail_days"] for r in allB) + sum(r["infeasible_days"] for r in allB)

    motor_rows = []
    for v, r in ms["with margins"].items():
        motor_rows.append(dict(v=f"{float(v):g}", plan=f"{0.8*float(v):g}", days=r["feasible_days"], total=r["event_days"],
                               off=r.get("off_hours", 0.0), loss=r.get("loss_pct", 0.0), design=abs(float(v) - v_motor) < 1e-9))
    full = [r for r in motor_rows if r["days"] == r["total"]]
    fastest = full[-1]
    nm = ms.get("no margins", {})
    nm_ok = [float(v) for v, r in nm.items() if r["feasible_days"] == r["event_days"]]
    ax = json.load(open(RES / "motor_axes.json"))
    design = next(r for r in motor_rows if r["design"])
    axis_rows = [dict(az=design["v"], el=design["v"], days=design["days"], total=design["total"], off=design["off"], loss=design["loss"], design=True)]
    for key, r in ax.items():
        a, e = (float(x) for x in key.split("|"))
        if a == e or (r["feasible_days"] == r["event_days"] and "off_hours" not in r):
            continue                                   # skip the design point and rows that were planned but not verified
        axis_rows.append(dict(az=f"{a:g}", el=f"{e:g}", days=r["feasible_days"], total=r["event_days"], off=r.get("off_hours"),
                              loss=r.get("loss_pct"), design=False))
    axis_rows.sort(key=lambda r: (-float(r["az"]), -float(r["el"])))
    el_ok = [r for r in axis_rows if float(r["az"]) == v_motor and r["days"] == r["total"] and r["off"] is not None]
    el_slow = min(el_ok, key=lambda r: float(r["el"]))
    d1, t1, d4, t4 = year_shift()
    fa = pd.read_csv(RES / f"fault_analysis_{v_motor:g}.csv")
    fault_min = float(fa[fa.case.str.startswith("HALF")].contact_min_min.min())
    first = pd.Timestamp(cur["first"])
    last = pd.Timestamp(cur["last"])
    fmt_d = lambda t: f"{t.day} {t.strftime('%b')}"
    tt_hours = float(pc.clash_hours.iloc[0])
    tt_days = int(pc.clash_days.iloc[0])
    lift_at = lambda dz: float(lift.loc[(lift.dz_m - dz).abs().idxmin(), "clash_hours"])
    az_lo = min(r["azY_min"] for r in allA) + K.ROT
    az_hi = max(r["azY_max"] for r in allA) + K.ROT
    comp = lambda a: f"{a % 360:.0f}°"
    check = json.load(open(RES / "page_check.json")) if (RES / "page_check.json").exists() else None

    txt = dict(
        tt_hours=f"{tt_hours:.0f} h", tt_days=str(tt_days),
        loss=f"{cur['loss_pct']:.1f} %", motor=f"{v_motor:g} °/min",
        avoid_days=f"{cur['avoid_days']} days", avoid_span=f"{fmt_d(first)} to {fmt_d(last)}",
        off_hours=f"{cur['off_hours']:.0f} h", off_day_max=f"{cur['off_min_day_max']:.0f} min",
        el_min=f"{min(r['elY_min'] for r in allA):.0f}°", az_off=f"{max(r['az_off_max'] for r in allA):.0f}°",
        az_range=f"{comp(az_lo)} through north to {comp(az_hi)} (compass)" if az_lo < 0 else f"{comp(az_lo)} to {comp(az_hi)} (compass)",
        sun_rate="5.6 °/min",
        fast_note=f"at {fastest['v']} °/min group B is off the sun {fastest['off']:.0f} h a year instead of "
                  f"{next(r for r in motor_rows if r['design'])['off']:.0f} h, and the cost drops to {fastest['loss']:.2f} %",
        nomargin_note=(f"With every reserve removed (no timing or pointing margin, plan at full drive speed) the search first finds a move "
                       f"for every day at {min(nm_ok):g} °/min, and those moves no longer hold the 5 cm at every second. The floor set by "
                       f"geometry is near {min(nm_ok):g} °/min; {v_motor:g} °/min is the value with reserves.") if nm_ok else "",
        el_note=(f"with {el_slow['el']} °/min in elevation every day still has a verified move, and the cost rises from "
                 f"{design['loss']:.2f} % to {el_slow['loss']:.2f} %."),
        el_speed_min=f"{el_slow['el']} °/min",
        days_checked=f"{days_checked:,}",
        verify_result=("no second closer than 5 cm in any case, on either route." if fails == 0 else f"{fails} day(s) with a failed case."),
        clear_min=f"{min(r['clearance_cm_min'] for r in allA if r['clearance_cm_min'] is not None):.0f} cm",
        page_check=(f"Its setpoints were compared with the Python simulation at {check['n']:,} instants (no difference above 0.001°) "
                    f"and its clash test on {check['clash_cases']:,} random panel pairs (no difference)."
                    if check and check["max_deg"] < 0.001 and check["clash_mismatch"] == 0 else ""),
        pitch_min=f"{int(pitch_min * 1000) / 1000:.3f} m", pitch_min_num=round(pitch_min, 4),
        a2_note=(f"In the check, a lookup fed by a second sun algorithm that differs by 0.1° from the one group A follows lost part of "
                 f"its margin on {a2_days} days near the solstice (up to {a2_s} s in one error case)." if a2_days else
                 "In the check, a lookup fed by a second, slightly different sun algorithm also passed."),
        dip_note=(f"Straight below that point the map is often red all the way down: for {100*dip['share_no_dip']:.0f} % of the sun positions "
                  f"that cause a clash, no elevation at the same azimuth is free. Tilting group B down is not enough on its own."),
        lift_30_days=str(int(lift.loc[(lift.dz_m - 0.30).abs().idxmin(), "clash_days"])),
        lift_20=f"{lift_at(0.20):.0f} h", lift_30=f"{lift_at(0.30):.0f} h", lift_min=f"{lift_min:.2f} m", lift_min_num=round(lift_min, 2),
        map_size=f"The table has {len(emap['dec'])} rows, {n_rows_used} of them with a move, and {n_entries:,} entries in total.",
        year_note=(f"The same calendar date finds the sun up to {d1:.2f}° of declination and {t1:.0f} s away from where it was a year "
                   f"earlier. After four years the difference is {d4:.2f}° and {t4:.0f} s."),
        fault_min=f"{fault_min:.1f} minutes",
    )
    pitch = [[float(p), round(float(h), 2), int(d)] for p, h, d in zip(pc.pitch_m, pc.clash_hours, pc.clash_days)]
    liftc = [[float(z), round(float(h), 2), int(d)] for z, h, d in zip(lift.dz_m, lift.clash_hours, lift.clash_days)]
    # the exact points where each curve reaches zero (from the two earlier studies)
    pitch = sorted([q for q in pitch if q[0] < pitch_min or q[1] == 0] + [[round(pitch_min, 4), 0.0, 0]])
    liftc = sorted([q for q in liftc if q[0] < lift_min or q[1] == 0] + [[round(lift_min, 4), 0.0, 0]])
    rr = []
    for s, r in routes["seasons"].items():
        rr.append(dict(season=s, sun=r["A"]["sun"].replace("pvlib SPA", "SPA algorithm (pvlib)"),
                       A=dict(days=r["A"]["avoid_days"], off=r["A"]["off_hours"], loss=r["A"]["loss_pct"], fail=r["A"]["verify_fail_days"]),
                       B=dict(days=r["B"]["avoid_days"], off=r["B"]["off_hours"], loss=r["B"]["loss_pct"],
                              fail=r["B"]["verify_fail_days"] + r["B"]["infeasible_days"])))
    data = dict(map=emap, motor=motor_rows, axes=axis_rows, routes=rr, pitch=pitch, lift=liftc, txt=txt,
                season=dict(dates=sa.date.tolist(), tt=[round(float(x), 1) for x in sa.tt_clash_min], off=[round(float(x), 1) for x in sa.off_min]))
    js = (PAGE / "app.js").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    html = (PAGE / "page.html").read_text().replace("/*APP*/", js)
    assert "</script" not in js.lower()
    out = STUDY / "LCP_clash_avoidance.html"
    out.write_text(html, encoding="utf-8")
    print(f"{out}  {len(html)/1024:.0f} kB  (map {n_entries} entries, {n_rows_used}/{len(emap['dec'])} rows)")
    print(json.dumps(txt, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 10.0)
