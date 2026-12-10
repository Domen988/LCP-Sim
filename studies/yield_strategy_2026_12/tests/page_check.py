#!/usr/bin/env python3
"""
Check the briefing page against the Python controller.

1. Python computes the group B setpoint (route A) at random instants of random days, 2025-2031.
2. The page (headless Chromium) computes the same instants with its own JavaScript.
3. Largest differences are written to results/page_check.json; the page quotes them.

    python studies/yield_strategy_2026_12/tests/page_check.py [motor_deg_per_min]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
import ys_controller as K  # noqa: E402
import ys_core as C  # noqa: E402

RES = STUDY / "results"


def main(v_motor=10.0, n_days=60, per_day=80, seed=7):
    tag = f"{v_motor:g}".replace(".", "p")
    z = np.load(RES / f"declination_map_{tag}.npz")
    pm = dict(dec=z["dec"], m_lo=int(z["m_lo"]), AZ=z["AZ"], EL=z["EL"])
    rng = np.random.default_rng(seed)
    ref = []
    for _ in range(n_days):
        season = int(rng.integers(2025, 2031))
        day = pd.Timestamp(f"{season}-10-05", tz="UTC") + pd.Timedelta(days=int(rng.integers(0, 150)))
        t = day.timestamp() + np.arange(86400, dtype=np.float64)
        az, el, mode, info = K.map_command(pm, t)
        s = K.noaa(t)
        hi = np.nonzero(s["el"] > 55)[0]
        act = np.nonzero(mode > 0)[0]
        pick = np.concatenate([rng.choice(hi, per_day // 2), rng.choice(act, per_day // 2) if len(act) else rng.choice(hi, per_day // 2)])
        frac = rng.random(len(pick)) * 0.999                       # sub-second instants too
        tt = t[pick] + frac
        az2, el2, mode2, _ = K.map_command(pm, np.concatenate([t, tt]))    # same day context
        for j, k in enumerate(range(len(t), len(t) + len(tt))):
            ref.append(dict(t=float(tt[j]), az=float(az2[k]), el=float(el2[k]), mode=int(mode2[k]), row=int(info["row"])))
    # a few clash-test cases for the page's box test (random poses, the four neighbours, 5 cm)
    geom = C.Geometry()
    poses = np.column_stack([rng.uniform(-180, 180, 3000), rng.uniform(60, 90, 3000), rng.uniform(-180, 180, 3000), rng.uniform(15, 90, 3000)])
    hit = C.clash_any4_many(*[np.ascontiguousarray(poses[:, i]) for i in range(4)], *geom.args())
    # parallel panels with every second one lifted (the "raise every second panel" model of the page)
    lift = np.column_stack([rng.uniform(-180, 180, 3000), rng.uniform(15, 90, 3000), rng.uniform(0, 1.5, 3000)])
    A, B = np.empty((3, 3)), np.empty((3, 3))
    lhit = [int(any(C.clash_pair(a, e, a, e, vx, vy, dz, geom.hw, geom.ht, geom.off, geom.min_el, A, B)
                    for vx, vy in ((1.7, 0.0), (-1.7, 0.0), (0.0, 1.7), (0.0, -1.7)))) for a, e, dz in lift]
    payload = dict(ref=ref, poses=poses.round(6).tolist(), hit=[int(h) for h in hit], lift=lift.round(6).tolist(), lhit=lhit)
    tmp = RES / "_page_check_input.json"
    json.dump(payload, open(tmp, "w"))
    out = subprocess.run(["node", str(HERE / "page_check.js"), str(STUDY / "LCP_clash_avoidance.html"), str(tmp)],
                         capture_output=True, text=True)
    tmp.unlink()
    if out.returncode != 0:
        print(out.stdout, out.stderr)
        raise SystemExit(1)
    res = json.loads(out.stdout.strip().splitlines()[-1])
    res["n"] = len(ref)
    json.dump(res, open(RES / "page_check.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    assert res["max_deg"] < 0.01 and res["mode_mismatch"] == 0 and res["row_mismatch"] == 0 and res["clash_mismatch"] == 0 \
        and res["lift_mismatch"] == 0 and res["errors"] == 0 and res["external_requests"] == 0, "page differs from the Python controller"
    print("OK")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 10.0)
