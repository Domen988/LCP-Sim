#!/usr/bin/env python3
"""
Cross-check: run the desktop app's own simulation worker (lcp/gui/runner.py,
SimulationWorker - the code behind "RUN SIMULATION") headless for one day and compare
its per-minute clash flag with this study's clash computation.

Run from the repository root (needs PyQt6, like the app):
    python studies/spacing_2026_12/validate_against_app.py
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY))
import spacing_study as S  # noqa: E402

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import QCoreApplication  # noqa: E402

from lcp.gui.runner import SimulationWorker  # noqa: E402
from lcp.gui.state import AppState  # noqa: E402

DAYS = [datetime(2025, 11, 21), datetime(2025, 12, 21), datetime(2026, 1, 21)]
CASES = [(0.05, 1.70), (0.10, 1.70), (0.05, 2.10), (0.05, 2.15), (0.10, 2.22)]


def run_app(day: datetime, clearance: float, pitch: float) -> pd.Series:
    state = AppState(geometry=S.make_geo(), config=S.make_cfg(clearance, pitch, pitch))
    state.config.sun_source = "csv"
    state.sim_settings.timestep_min = 1
    out = {}
    w = SimulationWorker(state, day, 1)
    w.finished_data.connect(lambda data: out.setdefault("d", data))
    w.error.connect(lambda e: out.setdefault("err", e))
    w.run()  # synchronous, same thread
    if "err" in out:
        raise RuntimeError(out["err"])
    frames = out["d"][0]["frames"]
    return pd.Series({f["time"]: bool(f["safety"]) for f in frames})


def run_study(day: datetime, clearance: float, pitch: float, times) -> pd.Series:
    # In CSV mode the app treats its naive timestamps as UTC (the CSV's time base).
    sun = S.load_sun_csv([(day.year, day.month)])
    sun = sun.loc[pd.DatetimeIndex(times).tz_localize("UTC")]
    R = S.orientations(sun, S.PLANT_ROTATION)
    anyc, _, _ = S.clash_masks(R, S.rect_lattice(pitch, pitch, clearance), clearance)
    return pd.Series(anyc, index=times)


def main():
    QCoreApplication(sys.argv)
    os.chdir(S.ROOT)  # the app resolves its data files relative to the working directory
    rows = []
    for day in DAYS:
        for c, p in CASES:
            app = run_app(day, c, p)
            st = run_study(day, c, p, app.index)
            rows.append(dict(day_utc=day.date(), clearance_cm=int(c * 100), pitch_m=p,
                             app_clash_min=int(app.sum()), study_clash_min=int(st.sum()),
                             mismatching_minutes=int((app.values != st.values).sum())))
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(S.RESULTS / "validation_vs_app.csv", index=False)
    assert (df["mismatching_minutes"] == 0).all(), "study and app disagree"
    print("OK: study clash flags identical to the desktop app's SimulationWorker")


if __name__ == "__main__":
    main()
