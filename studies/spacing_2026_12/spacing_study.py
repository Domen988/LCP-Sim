#!/usr/bin/env python3
"""
LCP pivot-spacing study (Dec 2026)
==================================

Question from the project lead:
  * How much must the LCP pivot spacing grow so the panels never clash in
    the DEC/JAN mid-day sun?
  * Can we grow only X and keep Y constant?
  * (Option E) Does a staggered-row layout (Y constant, X grown, every other
    row shifted by half a pitch) work?

Physics
-------
Re-uses the LCP-Sim physics unchanged:
  * lcp.physics.kinematics.AzElRig        -> panel orientation for a sun position
  * lcp.physics.collisions.CollisionDetector -> box/box clash test (incl. tolerance)
Neighbouring panels track identically (same rotation matrix), which is exactly the
situation the desktop app evaluates in its 3x3 kernel.

For two identical, parallel boxes the clash test reduces to (local panel frame):
    |d_x| < W + c   and   |d_y| < L + c   and   |d_z| < T + c
where d = R^T (pivot_b - pivot_a) and c is the clearance ("Clash Tolerance").
Scaling the pivot offset by k scales d by k, so the smallest k that clears a pair is
    k_clear = min_j (lim_j / |d_j|)
which lets us compute the minimum spacing exactly instead of by trial and error.
Every result is re-checked with the app's own CollisionDetector.

Run from the repository root:
    python studies/spacing_2026_12/spacing_study.py
Outputs: studies/spacing_2026_12/results/
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))

from lcp.core.config import ScenarioConfig  # noqa: E402
from lcp.core.geometry import PanelGeometry  # noqa: E402
from lcp.core.solar import SolarCalculator  # noqa: E402
from lcp.physics.collisions import CollisionDetector  # noqa: E402
from lcp.physics.kinematics import AzElRig  # noqa: E402
from lcp.simulation import SimulationRunner  # noqa: E402

RESULTS = STUDY / "results"
SUN_DIR = ROOT / "sun positions CSV"
DNI_CSV = ROOT / "Koster direct normal irradiance_Wh per square meter.csv"
TZ = "Africa/Johannesburg"  # SAST, UTC+2 (no DST)

# --------------------------------------------------------------------------
# Design values = desktop-app defaults (lcp/gui/mainwindow.py, lcp/core/config.py)
# --------------------------------------------------------------------------
PANEL_W = 1.46          # m, panel width
PANEL_L = 1.46          # m, panel length
PANEL_T = 0.15          # m, slab thickness used by the clash model
PIVOT_DEPTH = 0.38      # m, glass surface to pivot
PITCH_X = 1.70          # m, pivot-to-pivot inside a 4x4 field
PITCH_Y = 1.70
FIELD_SPACING_X = 2.30  # m, pivot-to-pivot across a field boundary
FIELD_SPACING_Y = 2.40
PLANT_ROTATION = 5.35   # deg, grid rotated clockwise from North
MIN_ELEVATION = 15.0    # deg, tracker lower limit (irrelevant for high-sun clashes)

CLEARANCES = [0.0, 0.05, 0.10]   # m, 0 = touching, 5 cm = app default, 10 cm
HEADLINE = 0.05
EL_MIN = 60.0          # deg, only sun positions above this are analysed (proved safe below)
DENSE_STEP_S = 5       # s, resampling step for the analysed high-sun windows

SEASON_MONTHS = [(2025, m) for m in range(7, 13)] + [(2026, m) for m in range(1, 4)]


# --------------------------------------------------------------------------
# Helpers: geometry / config exactly as the app builds them
# --------------------------------------------------------------------------
def make_geo() -> PanelGeometry:
    return PanelGeometry(width=PANEL_W, length=PANEL_L, thickness=PANEL_T,
                         pivot_offset=(0.0, 0.0, PIVOT_DEPTH - PANEL_T / 2))


def make_cfg(clearance: float, px: float = PITCH_X, py: float = PITCH_Y,
             rotation: float = PLANT_ROTATION) -> ScenarioConfig:
    return ScenarioConfig(grid_pitch_x=px, grid_pitch_y=py, tolerance=clearance,
                          plant_rotation=rotation, min_elevation=MIN_ELEVATION,
                          field_spacing_x=FIELD_SPACING_X, field_spacing_y=FIELD_SPACING_Y)


def limits(clearance: float) -> np.ndarray:
    """Per-axis clash limits used by CollisionDetector._check_parallel."""
    return np.array([PANEL_W + clearance, PANEL_L + clearance, PANEL_T + clearance])


def cutoff(clearance: float) -> float:
    """Pivot distance beyond which two parallel panels can never clash (|d| = |v|)."""
    return float(np.linalg.norm(limits(clearance)))


def min_clash_elevation(vec_len: float, clearance: float) -> float:
    """Lowest sun elevation at which a horizontal pivot offset of length vec_len can clash.

    With d = (p cos(phi), p sin(phi) sin(el), p sin(phi) cos(el)) a clash needs
    p cos(phi) < W' and p sin(phi) cos(el) < T'.  For p > W' that implies
    cos(el) < T' / sqrt(p^2 - W'^2).
    """
    w, _, t = limits(clearance)
    if vec_len <= w:
        return 0.0
    c = t / np.sqrt(vec_len ** 2 - w ** 2)
    return float(np.degrees(np.arccos(min(1.0, c))))


# --------------------------------------------------------------------------
# Sun positions
# --------------------------------------------------------------------------
def load_sun_csv(months) -> pd.DataFrame:
    frames = []
    for (y, m) in months:
        p = SUN_DIR / f"{y}_{m:02d}.csv"
        df = pd.read_csv(p)
        df.columns = [c.strip() for c in df.columns]
        t = pd.to_datetime(dict(year=df["YEAR"], month=df["Month"], day=df["Day"])) + \
            pd.to_timedelta(df["Time UTC"].str.strip() + ":00")
        frames.append(pd.DataFrame({"az": df["Azimuth DEG"].astype(float).values,
                                    "el": df["Elevation DEG"].astype(float).values},
                                   index=pd.DatetimeIndex(t).as_unit("ns").tz_localize("UTC")))
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated()]


def load_sun_pvlib(start: str, end: str) -> pd.DataFrame:
    times = pd.date_range(start, end, freq="1min", tz="UTC", inclusive="left")
    sp = SolarCalculator().loc.get_solarposition(times)
    return pd.DataFrame({"az": sp["azimuth"].values, "el": sp["elevation"].values}, index=times)


def unit_vectors(az_deg, el_deg) -> np.ndarray:
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], axis=-1)


def densify(sun: pd.DataFrame, step_s: int, el_min: float) -> pd.DataFrame:
    """Resample 1-min data to step_s inside windows with el > el_min.

    Interpolates the sun *direction vector* (then renormalises), which is exact to
    ~1e-6 rad for a 1-min step and avoids azimuth wrap-around problems near zenith.
    """
    t = sun.index.as_unit("ns").asi8  # ns (pandas 3 may store us)
    v = unit_vectors(sun["az"].values, sun["el"].values)
    hi = sun["el"].values > el_min
    keep = hi.copy()
    keep[1:] |= hi[:-1]
    keep[:-1] |= hi[1:]
    dt = np.diff(t)
    pair = keep[:-1] & keep[1:] & (dt == 60_000_000_000)
    idx = np.nonzero(pair)[0]
    f = np.arange(0, 60, step_s) / 60.0
    V = v[idx, None, :] * (1 - f)[None, :, None] + v[idx + 1, None, :] * f[None, :, None]
    V /= np.linalg.norm(V, axis=-1, keepdims=True)
    T = t[idx, None] + (f * 60e9).astype(np.int64)[None, :]
    V = V.reshape(-1, 3)
    T = T.reshape(-1)
    el = np.degrees(np.arcsin(np.clip(V[:, 2], -1, 1)))
    az = np.degrees(np.arctan2(V[:, 0], V[:, 1])) % 360.0
    out = pd.DataFrame({"az": az, "el": el},
                       index=pd.DatetimeIndex(T.astype("datetime64[ns]")).tz_localize("UTC"))
    return out[out["el"] > el_min]


# --------------------------------------------------------------------------
# Kinematics & clash maths
# --------------------------------------------------------------------------
def orientations(sun: pd.DataFrame, rotation: float) -> np.ndarray:
    """Same call the GUI runner makes: local_az = sun_az - plant_rotation."""
    local_az = sun["az"].values - rotation
    el = np.maximum(MIN_ELEVATION, sun["el"].values)
    return AzElRig().get_orientation(local_az, el)  # (N, 3, 3)


def local_offset(R: np.ndarray, v: np.ndarray) -> np.ndarray:
    """d = R^T v for every sample -> (N, 3)."""
    return np.einsum("nij,i->nj", R, v)


def k_clear(d: np.ndarray, lim: np.ndarray) -> np.ndarray:
    """Scale factor on the pivot offset that just separates the pair (>1 means clash now)."""
    with np.errstate(divide="ignore"):
        return (lim[None, :] / np.abs(d)).min(axis=1)


@dataclass
class LatticeVec:
    i: int
    j: int
    v: np.ndarray
    label: str


def lattice_vectors(a1, a2, clearance: float, n: int = 6, label_fn=None) -> list[LatticeVec]:
    """All pivot offsets i*a1 + j*a2 (one per +/- pair) short enough to possibly clash."""
    out = []
    cut = cutoff(clearance) + 1e-9
    for i in range(-n, n + 1):
        for j in range(0, n + 1):
            if j == 0 and i <= 0:
                continue
            v = i * np.asarray(a1, float) + j * np.asarray(a2, float)
            if np.hypot(v[0], v[1]) < cut:
                vv = np.array([v[0], v[1], 0.0])
                out.append(LatticeVec(i, j, vv, label_fn(i, j) if label_fn else f"({i},{j})"))
    return out


def rect_label(i, j):
    return {(1, 0): "X", (0, 1): "Y", (1, 1): "diag", (-1, 1): "diag"}.get((i, j), f"({i},{j})")


def stag_label(i, j):
    return {(1, 0): "same row", (0, 1): "adjacent row", (-1, 1): "adjacent row",
            (-1, 2): "two rows"}.get((i, j), f"({i},{j})")


def rect_lattice(px, py, clearance):
    return lattice_vectors((px, 0), (0, py), clearance, label_fn=rect_label)


def stag_lattice(px, py, clearance):
    """Rows along X with spacing px; adjacent rows py apart and shifted by px/2."""
    return lattice_vectors((px, 0), (px / 2, py), clearance, label_fn=stag_label)


def clash_masks(R, vecs, clearance):
    lim = limits(clearance)
    masks = {}
    kmax = np.zeros(len(R))
    for lv in vecs:
        k = k_clear(local_offset(R, lv.v), lim)
        masks[(lv.i, lv.j, lv.label)] = k > 1.0
        kmax = np.maximum(kmax, k)
    anyclash = np.zeros(len(R), bool)
    for m in masks.values():
        anyclash |= m
    return anyclash, masks, kmax


def app_clash(R, vecs, clearance, px=PITCH_X, py=PITCH_Y):
    """Same test via the app's CollisionDetector (validation)."""
    col = CollisionDetector(make_geo(), make_cfg(clearance, px, py))
    out = np.zeros(len(R), bool)
    for lv in vecs:
        out |= col.check_clash(np.zeros(3), lv.v, R)
    return out


# --------------------------------------------------------------------------
# DNI (vectorised copy of SimulationRunner.get_dni, validated against it)
# --------------------------------------------------------------------------
class DNI:
    def __init__(self):
        self.runner = SimulationRunner(str(DNI_CSV))
        self.runner.load_data()
        self.anchors = np.array(self.runner.anchor_days)

    def __call__(self, local_times: pd.DatetimeIndex) -> np.ndarray:
        doy = local_times.dayofyear.values
        h = (local_times.hour + local_times.minute / 60 + local_times.second / 3600).values
        a = self.anchors
        span_wrap = (365 - a[11]) + a[0]
        prev = np.empty(len(doy), int)
        nxt = np.empty(len(doy), int)
        alpha = np.empty(len(doy), float)
        m1 = doy < a[0]
        m2 = doy >= a[-1]
        m3 = ~(m1 | m2)
        prev[m1], nxt[m1], alpha[m1] = 11, 0, ((365 - a[11]) + doy[m1]) / span_wrap
        prev[m2], nxt[m2], alpha[m2] = 11, 0, (doy[m2] - a[11]) / span_wrap
        i = np.searchsorted(a, doy[m3], side="right") - 1
        prev[m3], nxt[m3] = i, i + 1
        alpha[m3] = (doy[m3] - a[i]) / (a[i + 1] - a[i])
        vp = np.zeros(len(doy))
        vn = np.zeros(len(doy))
        for mi in range(12):
            s = self.runner.splines[mi]
            mp, mn = prev == mi, nxt == mi
            if mp.any():
                vp[mp] = np.maximum(0.0, s(h[mp]))
            if mn.any():
                vn[mn] = np.maximum(0.0, s(h[mn]))
        return (1 - alpha) * vp + alpha * vn

    def validate(self, n=400, seed=1):
        rng = np.random.default_rng(seed)
        t = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365 * 24 * 60, n), unit="min")
        t = pd.DatetimeIndex(t)
        mine = self(t)
        ref = np.array([self.runner.get_dni(x.to_pydatetime()) for x in t])
        return float(np.abs(mine - ref).max())


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------
def season_stats(index_utc: pd.DatetimeIndex, clash: np.ndarray, step_s: float,
                 dni: DNI | None = None, annual_dni_kwh: float | None = None) -> dict:
    loc = index_utc.tz_convert(TZ)
    n = int(clash.sum())
    res = {"clash_hours": n * step_s / 3600.0}
    if n == 0:
        res.update(clash_days=0, first_day=None, last_day=None, max_min_per_day=0.0,
                   dni_kwh_m2=0.0, dni_share_pct=0.0)
        return res
    lc = loc[clash]
    days = pd.Series(1, index=lc.normalize()).groupby(level=0).size() * step_s / 60.0
    res.update(clash_days=int(len(days)),
               first_day=str(days.index.min().date()), last_day=str(days.index.max().date()),
               max_min_per_day=float(days.max()))
    if dni is not None:
        e = float(dni(lc.tz_localize(None)).sum() * step_s / 3600.0 / 1000.0)  # kWh/m2
        res["dni_kwh_m2"] = e
        res["dni_share_pct"] = 100.0 * e / annual_dni_kwh if annual_dni_kwh else None
    return res


def daily_table(index_utc, clash, step_s):
    loc = index_utc.tz_convert(TZ)
    df = pd.DataFrame({"t": loc, "clash": clash})
    df = df[df["clash"]]
    if df.empty:
        return pd.DataFrame(columns=["date", "clash_min", "windows", "first", "last"])
    rows = []
    gap = pd.Timedelta(seconds=3 * step_s)
    for d, g in df.groupby(df["t"].dt.date):
        ts = g["t"].sort_values()
        windows = int((ts.diff() > gap).sum() + 1)
        rows.append(dict(date=str(d), clash_min=len(g) * step_s / 60.0, windows=windows,
                         first=ts.iloc[0].strftime("%H:%M:%S"), last=ts.iloc[-1].strftime("%H:%M:%S")))
    return pd.DataFrame(rows)


def windows_detail(index_utc, clash, step_s, sun, R_labels=None):
    """List individual clash windows (start, end, duration, az/el range)."""
    loc = index_utc.tz_convert(TZ)
    idx = np.nonzero(clash)[0]
    if len(idx) == 0:
        return []
    out = []
    start = idx[0]
    prev = idx[0]
    gap_ns = 3 * step_s * 1e9
    t = index_utc.as_unit("ns").asi8
    for k in list(idx[1:]) + [None]:
        if k is None or (t[k] - t[prev]) > gap_ns:
            sl = slice(start, prev + 1)
            out.append(dict(start=str(loc[start]), end=str(loc[prev]),
                            minutes=float(((t[prev] - t[start]) / 1e9 + step_s) / 60),
                            sun_az_start=float(sun["az"].values[start]), sun_az_end=float(sun["az"].values[prev]),
                            sun_el_min=float(sun["el"].values[sl][clash[sl]].min()),
                            sun_el_max=float(sun["el"].values[sl][clash[sl]].max())))
            if k is not None:
                start = k
        if k is not None:
            prev = k
    return out


# --------------------------------------------------------------------------
# Main study
# --------------------------------------------------------------------------
def main():
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary: dict = {"inputs": dict(
        panel_w=PANEL_W, panel_l=PANEL_L, panel_t=PANEL_T, pivot_depth=PIVOT_DEPTH,
        pitch_x=PITCH_X, pitch_y=PITCH_Y, field_spacing_x=FIELD_SPACING_X,
        field_spacing_y=FIELD_SPACING_Y, plant_rotation=PLANT_ROTATION,
        min_elevation=MIN_ELEVATION, clearances=CLEARANCES, el_min=EL_MIN,
        dense_step_s=DENSE_STEP_S, sun_source="repo CSV ephemeris Jul-2025..Mar-2026 (UTC), 1 min, "
                                              "direction-interpolated to 5 s; pvlib cross-check")}

    # Proof that analysing only el > EL_MIN is enough for every lattice used here
    shortest = 1.70
    worst_el = max(min_clash_elevation(shortest, c) for c in CLEARANCES)
    assert worst_el > EL_MIN + 5, worst_el
    summary["el_filter_proof"] = {f"min_clash_el_for_1.70m_c{int(c*100)}cm": min_clash_elevation(shortest, c)
                                  for c in CLEARANCES}

    # ---------------- Sun data ----------------
    print("Loading sun data ...")
    sun1 = load_sun_csv(SEASON_MONTHS)
    sun = densify(sun1, DENSE_STEP_S, EL_MIN)
    R = orientations(sun, PLANT_ROTATION)
    idx = sun.index
    print(f"  CSV: {len(sun1)} 1-min samples, {len(sun)} dense samples with el>{EL_MIN}")
    summary["max_sun_elevation_deg"] = float(sun1["el"].max())
    summary["max_sun_elevation_time_sast"] = str(sun1["el"].idxmax().tz_convert(TZ))

    dni = DNI()
    dni_err = dni.validate()
    assert dni_err < 1e-6, dni_err
    # annual DNI over a full calendar year (2025), 1-min, local time
    yr = pd.date_range("2025-01-01", "2026-01-01", freq="1min", inclusive="left")
    annual_dni = float(dni(yr).sum() / 60.0 / 1000.0)
    summary["annual_dni_kwh_m2"] = annual_dni
    print(f"  annual DNI from DNI table: {annual_dni:.0f} kWh/m2 (vectorised DNI max err {dni_err:.1e})")

    # ---------------- A. Baseline ----------------
    print("A. Baseline 1.70 x 1.70 m ...")
    base = {}
    for c in CLEARANCES:
        vecs = rect_lattice(PITCH_X, PITCH_Y, c)
        anyc, masks, kmax = clash_masks(R, vecs, c)
        app = app_clash(R, vecs, c)
        assert np.array_equal(anyc, app), "mismatch vs app CollisionDetector"
        st = season_stats(idx, anyc, DENSE_STEP_S, dni, annual_dni)
        st["by_neighbour_hours"] = {}
        for (i, j, lab), m in masks.items():
            st["by_neighbour_hours"][lab] = st["by_neighbour_hours"].get(lab, 0) + m.sum() * DENSE_STEP_S / 3600
        st["min_clash_sun_el"] = float(sun["el"].values[anyc].min()) if anyc.any() else None
        base[c] = (anyc, masks, kmax, st)
        daily_table(idx, anyc, DENSE_STEP_S).to_csv(RESULTS / f"baseline_daily_c{int(c*100):02d}cm.csv", index=False)
        print(f"   c={c*100:.0f} cm: {st['clash_days']} days ({st['first_day']}..{st['last_day']}), "
              f"max {st['max_min_per_day']:.1f} min/day, {st['clash_hours']:.1f} h/yr, "
              f"min clash el {st['min_clash_sun_el']}")
    summary["A_baseline"] = {f"{int(c*100)}cm": base[c][3] for c in CLEARANCES}

    # Overlap at baseline (physical, clearance 0)
    anyc0, masks0, _, _ = base[0.0]
    lim0 = limits(0.0)
    best = dict(along_line=0, inplane=0, pen3d=0)
    for lv in rect_lattice(PITCH_X, PITCH_Y, 0.0):
        d = local_offset(R, lv.v)
        k = k_clear(d, lim0)
        m = k > 1
        if not m.any():
            continue
        along = (k[m] - 1) * np.linalg.norm(lv.v)
        inpl = np.minimum(lim0[0] - np.abs(d[m, 0]), lim0[1] - np.abs(d[m, 1]))
        pen = np.minimum(inpl, lim0[2] - np.abs(d[m, 2]))
        a = int(np.argmax(inpl))
        if inpl[a] > best["inplane"]:
            ii = np.nonzero(m)[0][a]
            best.update(inplane=float(inpl[a]), inplane_time=str(idx[ii].tz_convert(TZ)),
                        inplane_sun_az=float(sun["az"].values[ii]), inplane_sun_el=float(sun["el"].values[ii]),
                        inplane_neighbour=lv.label)
        best["along_line"] = max(best["along_line"], float(along.max()))
        best["pen3d"] = max(best["pen3d"], float(pen.max()))
    summary["A_baseline_overlap_m"] = best

    # Per-day maximum in-plane overlap (physical, no clearance) at the current pitch
    ov = np.zeros(len(R))
    for lv in rect_lattice(PITCH_X, PITCH_Y, 0.0):
        d = local_offset(R, lv.v)
        m = k_clear(d, lim0) > 1
        inpl = np.where(m, np.minimum(lim0[0] - np.abs(d[:, 0]), lim0[1] - np.abs(d[:, 1])), 0.0)
        ov = np.maximum(ov, inpl)
    dd = daily_table(idx, anyc0, DENSE_STEP_S)
    per_day = pd.Series(ov, index=idx.tz_convert(TZ).date).groupby(level=0).max()
    dd["max_overlap_cm"] = [100 * per_day[pd.Timestamp(d).date()] for d in dd["date"]]
    dd.to_csv(RESULTS / "baseline_daily_c00cm.csv", index=False)
    summary["A_overlap_days"] = dict(
        days_with_overlap=int(len(dd)),
        days_max_overlap_le_20cm=int((dd["max_overlap_cm"] <= 20).sum()),
        days_max_overlap_gt_20cm=int((dd["max_overlap_cm"] > 20).sum()))
    print(f"   overlap (no clearance): in-plane {best['inplane']*100:.1f} cm, "
          f"along pivot line {best['along_line']*100:.1f} cm, 3D penetration {best['pen3d']*100:.1f} cm")

    # Clash windows on characteristic days (headline clearance)
    anyc5 = base[HEADLINE][0]
    loc_dates = idx.tz_convert(TZ).date
    win = {}
    for d in ["2025-11-21", "2025-12-21", "2026-01-21", "2026-02-05"]:
        m = loc_dates == pd.Timestamp(d).date()
        win[d] = windows_detail(idx[m], anyc5[m], DENSE_STEP_S, sun[m])
    summary["A_windows_5cm"] = win

    # Sun-path examples for the figure (Dec 21 + others)
    ex = []
    for d in ["2025-11-21", "2025-12-21", "2026-01-21", "2026-02-21"]:
        m = loc_dates == pd.Timestamp(d).date()
        e = pd.DataFrame({"date": d, "time_sast": idx[m].tz_convert(TZ).strftime("%H:%M:%S"),
                          "sun_az": sun["az"].values[m], "sun_el": sun["el"].values[m],
                          "local_az": sun["az"].values[m] - PLANT_ROTATION,
                          "clash_5cm": anyc5[m], "clash_10cm": base[0.10][0][m]})
        ex.append(e)
    pd.concat(ex).to_csv(RESULTS / "sunpath_examples.csv", index=False)

    # ---------------- B. Uniform scaling ----------------
    print("B. Uniform spacing (X = Y) ...")
    uni = {}
    for c in CLEARANCES:
        kstar = float(base[c][2].max())
        pstar = PITCH_X * kstar
        # validate with the app's detector just above / below
        ok_above = not app_clash(R, rect_lattice(pstar + 5e-4, pstar + 5e-4, c), c).any()
        bad_below = app_clash(R, rect_lattice(pstar - 5e-3, pstar - 5e-3, c), c).any()
        assert ok_above and bad_below
        ii = int(np.argmax(base[c][2]))
        circ = np.hypot(PANEL_W + c, PANEL_L + c)
        uni[c] = dict(min_pitch_m=pstar, factor=kstar, increase_cm=(pstar - PITCH_X) * 100,
                      worst_time_sast=str(idx[ii].tz_convert(TZ)),
                      worst_sun_az=float(sun["az"].values[ii]), worst_sun_el=float(sun["el"].values[ii]),
                      worst_local_az=float(sun["az"].values[ii] - PLANT_ROTATION),
                      all_azimuth_bound_m=float(circ),
                      area_per_panel_m2=pstar ** 2)
        print(f"   c={c*100:.0f} cm: min pitch {pstar:.4f} m (x{kstar:.4f}, +{(pstar-PITCH_X)*100:.1f} cm); "
              f"diagonal bound {circ:.4f} m")
    summary["B_uniform"] = {f"{int(c*100)}cm": uni[c] for c in CLEARANCES}

    # Separate X and Y requirements (each axis neighbour alone)
    sep = {}
    for c in CLEARANCES:
        lim = limits(c)
        kx = k_clear(local_offset(R, np.array([PITCH_X, 0, 0])), lim).max()
        ky = k_clear(local_offset(R, np.array([0, PITCH_Y, 0])), lim).max()
        sep[c] = dict(px_min=float(PITCH_X * kx), py_min=float(PITCH_Y * ky))
    summary["B_axis_requirements"] = {f"{int(c*100)}cm": sep[c] for c in CLEARANCES}

    # Clash season vs uniform pitch (trade-off table)
    rows = []
    for c in [0.05, 0.10]:
        for p in [1.70, 1.75, 1.80, 1.85, 1.90, 1.95, 2.00, 2.05, 2.10, 2.15, 2.20, 2.25]:
            anyc, _, _ = clash_masks(R, rect_lattice(p, p, c), c)
            st = season_stats(idx, anyc, DENSE_STEP_S, dni, annual_dni)
            rows.append(dict(clearance_cm=int(c * 100), pitch_m=p, **st))
    tradeoff = pd.DataFrame(rows)
    tradeoff.to_csv(RESULTS / "uniform_pitch_vs_clash_season.csv", index=False)

    # Daily clash minutes for a few pitches (calendar figure)
    cal = []
    for p in [1.70, 1.80, 1.90, 2.00, 2.10]:
        anyc, _, _ = clash_masks(R, rect_lattice(p, p, HEADLINE), HEADLINE)
        dt_ = daily_table(idx, anyc, DENSE_STEP_S)
        dt_["pitch_m"] = p
        cal.append(dt_)
    pd.concat(cal).to_csv(RESULTS / "uniform_daily_clash_minutes_5cm.csv", index=False)

    # ---------------- C/D. X-only and Y-only ----------------
    print("C/D. Uniform, X-only and Y-only sweeps ...")
    sweep_rows = []
    grid = np.round(np.arange(1.70, 3.0001, 0.01), 3)
    for c in [0.05, 0.10]:
        for mode in ["uniform", "x_only", "y_only"]:
            for p in grid:
                px, py = {"uniform": (p, p), "x_only": (p, PITCH_Y), "y_only": (PITCH_X, p)}[mode]
                anyc, masks, _ = clash_masks(R, rect_lattice(px, py, c), c)
                byn = {}
                for (i, j, lab), m in masks.items():
                    byn[lab] = byn.get(lab, 0) + m.sum() * DENSE_STEP_S / 3600
                sweep_rows.append(dict(clearance_cm=int(c * 100), mode=mode, px=px, py=py,
                                       clash_hours=anyc.sum() * DENSE_STEP_S / 3600,
                                       clash_days=season_stats(idx, anyc, DENSE_STEP_S)["clash_days"],
                                       hours_X=byn.get("X", 0.0), hours_Y=byn.get("Y", 0.0),
                                       hours_diag=byn.get("diag", 0.0)))
    sweeps = pd.DataFrame(sweep_rows)
    sweeps.to_csv(RESULTS / "sweep_uniform_x_only_y_only.csv", index=False)
    xo = {}
    for c in [0.05, 0.10]:
        s = sweeps[(sweeps.clearance_cm == int(c * 100)) & (sweeps["mode"] == "x_only")]
        xo[f"{int(c*100)}cm"] = dict(
            min_clash_hours_over_sweep=float(s.clash_hours.min()),
            clash_hours_at_px_3m=float(s.clash_hours.iloc[-1]),
            clash_days_at_px_3m=int(s.clash_days.iloc[-1]),
            y_neighbour_hours_constant=bool(np.allclose(s.hours_Y, s.hours_Y.iloc[0])),
            y_neighbour_hours=float(s.hours_Y.iloc[0]))
    summary["C_x_only"] = xo

    # ---------------- E. Staggered rows, Y constant ----------------
    print("E. Staggered rows (Y = 1.70 m, alternate rows shifted px/2) ...")
    stag = {}
    stag_rows = []
    sgrid = np.round(np.arange(1.70, 3.2001, 0.01), 3)
    for c in CLEARANCES:
        clash_at = {}
        for px in sgrid:
            anyc, masks, _ = clash_masks(R, stag_lattice(px, PITCH_Y, c), c)
            clash_at[px] = anyc.any()
            byn = {}
            for (i, j, lab), m in masks.items():
                byn[lab] = byn.get(lab, 0) + m.sum() * DENSE_STEP_S / 3600
            stag_rows.append(dict(clearance_cm=int(c * 100), px=px, py=PITCH_Y,
                                  clash_hours=anyc.sum() * DENSE_STEP_S / 3600,
                                  clash_days=season_stats(idx, anyc, DENSE_STEP_S)["clash_days"],
                                  **{f"hours_{k.replace(' ', '_')}": v for k, v in byn.items()}))
        clashing = [p for p, v in clash_at.items() if v]
        last_bad = max(clashing)
        first_ok = min(p for p in sgrid if p > last_bad)
        lo, hi = last_bad, first_ok
        while hi - lo > 1e-4:
            mid = 0.5 * (lo + hi)
            if clash_masks(R, stag_lattice(mid, PITCH_Y, c), c)[0].any():
                lo = mid
            else:
                hi = mid
        # validate with the app detector
        assert not app_clash(R, stag_lattice(hi + 5e-4, PITCH_Y, c), c).any()
        assert app_clash(R, stag_lattice(lo - 5e-3, PITCH_Y, c), c).any()
        diag_len = float(np.hypot(hi / 2, PITCH_Y))
        stag[c] = dict(min_px_m=hi, factor_x=hi / PITCH_X, increase_x_cm=(hi - PITCH_X) * 100,
                       py_m=PITCH_Y, adjacent_row_distance_m=diag_len,
                       area_per_panel_m2=hi * PITCH_Y,
                       safe_for_all_px_above=bool(all(not clash_at[p] for p in sgrid if p >= first_ok)))
        print(f"   c={c*100:.0f} cm: min px {hi:.4f} m (x{hi/PITCH_X:.3f}), adjacent-row pivot distance "
              f"{diag_len:.4f} m, area/panel {hi*PITCH_Y:.2f} m2")
    pd.DataFrame(stag_rows).to_csv(RESULTS / "sweep_staggered_y_const.csv", index=False)
    summary["E_staggered"] = {f"{int(c*100)}cm": stag[c] for c in CLEARANCES}

    # ---------------- F. Sensitivities ----------------
    print("F. Sensitivities ...")
    sens = {}
    # F1 plant rotation
    rot = {}
    for r_ in [0.0, PLANT_ROTATION, -PLANT_ROTATION, 15.0, 45.0]:
        Rr = orientations(sun, r_)
        kk = clash_masks(Rr, rect_lattice(PITCH_X, PITCH_Y, HEADLINE), HEADLINE)[2].max()
        rot[f"{r_:+.2f}deg"] = float(PITCH_X * kk)
    sens["uniform_min_pitch_vs_rotation_5cm"] = rot
    # F2 inter-field gaps (4x4 fields), at the current and the new pitch
    fg = {}
    for c in [0.05, 0.10]:
        for p_in in [PITCH_X, uni[c]["min_pitch_m"]]:
            vecs = [np.array(v + (0.0,)) for v in [
                (FIELD_SPACING_X, 0), (0, FIELD_SPACING_Y), (FIELD_SPACING_X, p_in), (FIELD_SPACING_X, -p_in),
                (p_in, FIELD_SPACING_Y), (-p_in, FIELD_SPACING_Y), (FIELD_SPACING_X, FIELD_SPACING_Y),
                (FIELD_SPACING_X, -FIELD_SPACING_Y)]]
            lv = [LatticeVec(0, 0, v, "field") for v in vecs]
            anyc, _, kmax = clash_masks(R, lv, c)
            fg[f"{int(c*100)}cm_inner_pitch_{p_in:.3f}"] = dict(
                clash=bool(anyc.any()), worst_margin_factor=float(kmax.max()))
    sens["field_gaps"] = fg
    # F3 sun data source & time step
    src = {}
    sun_pv1 = load_sun_pvlib("2025-07-01", "2026-07-01")
    for name, s_ in [("csv_1min", sun1[sun1["el"] > EL_MIN]),
                     ("csv_5s", sun),
                     ("pvlib_1min", sun_pv1[sun_pv1["el"] > EL_MIN]),
                     ("pvlib_5s", densify(sun_pv1, DENSE_STEP_S, EL_MIN))]:
        Rs = orientations(s_, PLANT_ROTATION)
        o = {}
        for c in CLEARANCES:
            anyc, _, kmax = clash_masks(Rs, rect_lattice(PITCH_X, PITCH_Y, c), c)
            stp = 60 if "1min" in name else DENSE_STEP_S
            st = season_stats(s_.index, anyc, stp)
            o[f"{int(c*100)}cm"] = dict(min_uniform_pitch_m=float(PITCH_X * kmax.max()),
                                        baseline_clash_days=st["clash_days"],
                                        baseline_first_day=st["first_day"], baseline_last_day=st["last_day"],
                                        baseline_clash_hours=st["clash_hours"])
        src[name] = o
    sens["sun_source_and_timestep"] = src
    summary["F_sensitivity"] = sens

    summary["runtime_s"] = time.time() - t0
    with open(RESULTS / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Done in {summary['runtime_s']:.0f} s -> {RESULTS}")


if __name__ == "__main__":
    main()
