#!/usr/bin/env python3
"""
Z-offset study (Dec 2026): does raising every other LCP remove the clashes?

Idea under test
---------------
Raise panels in a checkerboard pattern by dz (20-30 cm proposed), so every panel's
four nearest neighbours (N, S, E, W) sit at the other height. Diagonal neighbours stay
at the same height (they are 2.40 m apart and never clash).

Physics
-------
Same as the spacing study: LCP-Sim's AzElRig orientation and the parallel-box clash
test of CollisionDetector, which already works on the full 3D pivot offset. Only the
pivot positions change: z = dz for panels with odd (row + column).

    clash  <=>  |d_x| < W + c  and  |d_y| < L + c  and  |d_z| < T + c,   d = R^T (pivot_b - pivot_a)

T is the depth of everything that tilts with the panel, measured square to the glass.
The simulator uses 0.15 m; this study also runs 0.30 m and 0.45 m, because for a
"pass over the neighbour" concept the depth decides the result.

Sun data: whole year and all elevations (a lift moves clashes to lower sun, so the
60 deg cut of the spacing study does not apply). Project ephemeris CSV Jul 2025-Mar 2026
plus pvlib for Apr-Jun 2026; 5 s steps above 60 deg elevation, 1 min below.

Run from the repository root:
    python studies/z_offset_2026_12/z_offset_study.py            # clash scenarios (~4 min)
    python studies/z_offset_2026_12/z_offset_study.py --shading  # shading side effect (~5 min)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parent / "spacing_2026_12"))
import spacing_study as S  # noqa: E402  (also puts the repo root on sys.path)

from lcp.core.geometry import PanelGeometry  # noqa: E402
from lcp.physics.collisions import CollisionDetector  # noqa: E402
from lcp.physics.engine import InfiniteKernel  # noqa: E402

RESULTS = STUDY / "results"
P0 = S.PITCH_X                      # 1.70 m
DEPTHS = [0.15, 0.30, 0.45]         # m, depth of the tilting assembly (0.15 = simulator)
CLEARANCES = [0.05, 0.10]
HEAD_T, HEAD_C = 0.15, 0.05
DZ_GRID = np.round(np.arange(0.0, 1.5001, 0.05), 3)
DZ_SHOW = [0.0, 0.20, 0.30, 0.50]


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def lim3(c: float, T: float) -> np.ndarray:
    return np.array([S.PANEL_W + c, S.PANEL_L + c, T + c])


def safe_distance(c: float, T: float) -> float:
    """3D pivot distance beyond which two parallel panels cannot clash at any orientation."""
    return float(np.linalg.norm(lim3(c, T)))


def checker_vectors(px, py, dz, c, T, n=3):
    """Pivot offsets from a LOW panel to its neighbours, checkerboard lift.

    Neighbours with odd (i + j) are dz higher. Offsets seen from a HIGH panel are the
    negatives of these and give identical clash results, so this one set covers all panels.
    """
    out, cut = [], safe_distance(c, T) + 1e-9
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            if i == 0 and j == 0:
                continue
            odd = (i + j) % 2 != 0
            if not odd and (j < 0 or (j == 0 and i < 0)):
                continue  # same-height neighbours: one per +/- pair is enough
            v = np.array([i * px, j * py, dz if odd else 0.0])
            if np.linalg.norm(v) < cut:
                out.append((i, j, v))
    return out


def row_vectors(px, py, dz, c, T, n=3):
    """Every other ROW (odd j) raised by dz instead of a checkerboard."""
    out, cut = [], safe_distance(c, T) + 1e-9
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            if i == 0 and j == 0:
                continue
            odd = j % 2 != 0
            if not odd and (j < 0 or (j == 0 and i < 0)):
                continue
            v = np.array([i * px, j * py, dz if odd else 0.0])
            if np.linalg.norm(v) < cut:
                out.append((i, j, v))
    return out


# --------------------------------------------------------------------------
# Sun data: whole year, all elevations
# --------------------------------------------------------------------------
def load_sun_year():
    csv = S.load_sun_csv(S.SEASON_MONTHS)                      # Jul 2025 .. Mar 2026
    pv = S.load_sun_pvlib("2026-04-01", "2026-07-01")          # Apr .. Jun 2026
    pv.index = pv.index.as_unit("ns")
    sun1 = pd.concat([csv, pv]).sort_index()
    dense = S.densify(sun1, S.DENSE_STEP_S, S.EL_MIN)          # el > 60 deg, 5 s
    coarse = sun1[(sun1["el"] > 0) & (sun1["el"] <= S.EL_MIN)]  # 0 < el <= 60 deg, 1 min
    sun = pd.concat([coarse.assign(w=60.0), dense.assign(w=float(S.DENSE_STEP_S))]).sort_index()
    return sun


class Scene:
    """Sun samples, panel orientations and fast evaluation of pivot-offset vectors."""

    def __init__(self):
        self.sun = load_sun_year()
        self.w = self.sun["w"].values
        self.el = self.sun["el"].values
        self.R = S.orientations(self.sun, S.PLANT_ROTATION)
        # d = R^T v = v_x * R[:,0,:] + v_y * R[:,1,:] + v_z * R[:,2,:]
        self.Ax, self.Ay, self.Az = self.R[:, 0, :], self.R[:, 1, :], self.R[:, 2, :]
        loc = self.sun.index.tz_convert(S.TZ)
        self.day_code, self.days = pd.factorize(loc.normalize())
        self.local = loc
        az_loc = np.radians(self.sun["az"].values - S.PLANT_ROTATION)
        self.sun_h = np.stack([np.sin(az_loc), np.cos(az_loc)], axis=1)  # horizontal sun direction, plant frame
        self.dni = S.DNI()(loc.tz_localize(None))
        yr = pd.date_range("2025-01-01", "2026-01-01", freq="1min", inclusive="left")
        self.annual_dni = float(S.DNI()(yr).sum() / 60.0 / 1000.0)

    def d(self, v):
        return v[0] * self.Ax + v[1] * self.Ay + v[2] * self.Az

    def clash(self, vecs, lim):
        anyc = np.zeros(len(self.w), bool)
        per = {}
        for (i, j, v) in vecs:
            m = S.k_clear(self.d(v), lim) > 1.0
            per[(i, j)] = m
            anyc |= m
        return anyc, per

    def stats(self, clash):
        sec = float(self.w[clash].sum())
        out = dict(clash_hours=sec / 3600.0)
        if sec == 0:
            out.update(clash_days=0, first_day=None, last_day=None, max_min_per_day=0.0,
                       el_min=None, el_max=None, dni_share_pct=0.0)
            return out
        per_day = np.bincount(self.day_code[clash], weights=self.w[clash], minlength=len(self.days)) / 60.0
        hit = np.nonzero(per_day > 0)[0]
        e = float((self.dni[clash] * self.w[clash]).sum() / 3600.0 / 1000.0)
        out.update(clash_days=int(len(hit)),
                   first_day=str(self.days[hit[0]].date()), last_day=str(self.days[hit[-1]].date()),
                   max_min_per_day=float(per_day.max()),
                   el_min=float(self.el[clash].min()), el_max=float(self.el[clash].max()),
                   dni_share_pct=100.0 * e / self.annual_dni)
        return out

    def daily_minutes(self, clash):
        per_day = np.bincount(self.day_code[clash], weights=self.w[clash], minlength=len(self.days)) / 60.0
        return pd.DataFrame({"date": [d.date() for d in self.days], "clash_min": per_day})

    def monthly_hours(self, clash):
        s = pd.Series(self.w[clash] / 3600.0, index=self.local[clash].strftime("%Y-%m"))
        return s.groupby(level=0).sum().round(2).to_dict()


def min_clear_dz(sc: Scene, vec_fn, px, py, c, T, hi_guess):
    """Smallest lift above which the layout is clash-free (coarse scan for islands + bisection)."""
    lim = lim3(c, T)
    grid = np.round(np.arange(0.0, hi_guess + 0.151, 0.05), 3)
    flags = [bool(sc.clash(vec_fn(px, py, dz, c, T), lim)[0].any()) for dz in grid]
    if not any(flags):
        return 0.0, False
    last_bad = max(i for i, f in enumerate(flags) if f)
    islands = any((not f) for f in flags[:last_bad])   # clash-free lift below a clashing one?
    lo, hi = grid[last_bad], grid[min(last_bad + 1, len(grid) - 1)]
    if flags[min(last_bad + 1, len(grid) - 1)]:
        raise RuntimeError("upper bracket still clashes; raise hi_guess")
    while hi - lo > 5e-4:
        mid = 0.5 * (lo + hi)
        if sc.clash(vec_fn(px, py, mid, c, T), lim)[0].any():
            lo = mid
        else:
            hi = mid
    return float(hi), bool(islands)


# --------------------------------------------------------------------------
# Main clash study
# --------------------------------------------------------------------------
def main():
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    sc = Scene()
    print(f"sun samples: {len(sc.w)} ({(sc.w == 60).sum()} at 1 min, {(sc.w == 5).sum()} at 5 s), "
          f"{len(sc.days)} days, annual DNI {sc.annual_dni:.0f} kWh/m2")
    summ = {"inputs": dict(pitch=P0, panel_w=S.PANEL_W, depths=DEPTHS, clearances=CLEARANCES,
                           rotation=S.PLANT_ROTATION, dz_grid=[float(DZ_GRID[0]), float(DZ_GRID[-1]), 0.05],
                           sun="CSV Jul 2025-Mar 2026 + pvlib Apr-Jun 2026; 5 s above 60 deg, 1 min below")}

    # ---- A. Checkerboard lift at today's 1.70 m pitch ----
    print("A. checkerboard lift at 1.70 m ...")
    rows = []
    keep = {}
    for T in DEPTHS:
        for c in CLEARANCES:
            lim = lim3(c, T)
            for dz in DZ_GRID:
                anyc, per = sc.clash(checker_vectors(P0, P0, dz, c, T), lim)
                st = sc.stats(anyc)
                rows.append(dict(depth_m=T, clearance_cm=int(c * 100), dz_m=float(dz), **st))
                if T == HEAD_T and c == HEAD_C and any(abs(dz - x) < 1e-9 for x in DZ_SHOW):
                    keep[float(dz)] = (anyc, per)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(RESULTS / "sweep_dz_checkerboard.csv", index=False)
    head = sweep[(sweep.depth_m == HEAD_T) & (sweep.clearance_cm == 5)]
    for dz in DZ_SHOW:
        r = head[np.isclose(head.dz_m, dz)].iloc[0]
        print(f"   dz={dz:.2f}: {r.clash_days} days ({r.first_day}..{r.last_day}), {r.clash_hours:.1f} h/yr, "
              f"max {r.max_min_per_day:.0f} min/day, sun el {r.el_min:.1f}..{r.el_max:.1f}")

    # daily calendar + monthly split + which side the sun is on, for the shown lifts
    cal, side, monthly = [], {}, {}
    for dz, (anyc, per) in keep.items():
        dfd = sc.daily_minutes(anyc)
        dfd["dz_m"] = dz
        cal.append(dfd)
        monthly[f"{dz:.2f}"] = sc.monthly_hours(anyc)
        if dz > 0:
            low = tot = 0.0
            for (i, j), m in per.items():
                if (i + j) % 2 == 0 or not m.any():
                    continue
                u = np.array([i, j], float) / np.hypot(i, j)        # direction low -> high panel
                on_low_side = (sc.sun_h[m] @ u) < 0
                low += float(sc.w[m][on_low_side].sum())
                tot += float(sc.w[m].sum())
            side[f"{dz:.2f}"] = 100.0 * low / tot if tot else None
    pd.concat(cal).to_csv(RESULTS / "daily_clash_minutes_dz.csv", index=False)
    summ["A_monthly_clash_hours"] = monthly
    summ["A_share_of_pair_clash_time_with_sun_on_low_side_pct"] = side
    summ["A_headline"] = {f"{dz:.2f}": head[np.isclose(head.dz_m, dz)].iloc[0].drop(
        ["depth_m", "clearance_cm", "dz_m"]).to_dict() for dz in DZ_SHOW}
    summ["A_all_depths_at_dz"] = {
        f"T{T:.2f}_c{int(c*100)}": {f"{dz:.2f}": {k: sweep[(sweep.depth_m == T) & (sweep.clearance_cm == int(c * 100))
                                                          & np.isclose(sweep.dz_m, dz)].iloc[0][k]
                                                  for k in ["clash_days", "clash_hours", "max_min_per_day",
                                                            "first_day", "last_day", "el_min", "el_max"]}
                                    for dz in DZ_SHOW}
        for T in DEPTHS for c in CLEARANCES}

    # ---- B. Minimum lift at 1.70 m, and minimum uniform pitch without lift, per depth ----
    print("B. minimum lift / minimum pitch per depth ...")
    B = {}
    for T in DEPTHS:
        for c in CLEARANCES:
            lim = lim3(c, T)
            dmin, islands = min_clear_dz(sc, checker_vectors, P0, P0, c, T,
                                         np.sqrt(max(0.0, safe_distance(c, T) ** 2 - P0 ** 2)))
            kmax = max(float(S.k_clear(sc.d(np.array([P0, 0, 0.0])), lim).max()),
                       float(S.k_clear(sc.d(np.array([0, P0, 0.0])), lim).max()))
            B[f"T{T:.2f}_c{int(c*100)}"] = dict(
                min_lift_at_1p70_m=dmin, clash_free_islands_below=islands,
                formula_lift_m=float(np.sqrt(safe_distance(c, T) ** 2 - P0 ** 2)),
                min_uniform_pitch_no_lift_m=P0 * kmax, formula_pitch_m=safe_distance(c, T))
            print(f"   T={T:.2f} c={c*100:.0f}cm: min lift {dmin:.3f} m (formula {B[f'T{T:.2f}_c{int(c*100)}']['formula_lift_m']:.3f}), "
                  f"min pitch without lift {P0*kmax:.3f} m (formula {safe_distance(c, T):.3f})")
    summ["B_min_lift_and_pitch"] = B

    # ---- C. Lift needed for intermediate pitches (X = Y), headline depth ----
    print("C. lift needed vs pitch ...")
    rows = []
    for c in CLEARANCES:
        for p in np.round(np.arange(1.70, 2.2001, 0.05), 2):
            bound = np.sqrt(max(0.0, safe_distance(c, HEAD_T) ** 2 - p ** 2))
            dmin, islands = min_clear_dz(sc, checker_vectors, p, p, c, HEAD_T, bound)
            rows.append(dict(clearance_cm=int(c * 100), pitch_m=float(p), min_lift_m=dmin,
                             formula_lift_m=float(bound), islands=islands,
                             dist3d_at_min_lift_m=float(np.hypot(p, dmin))))
    pd.DataFrame(rows).to_csv(RESULTS / "min_lift_vs_pitch.csv", index=False)

    # ---- D. Every other row raised, X widened to the clash-free 2.15 m ----
    print("D. rows raised, X = 2.15 m ...")
    rows = []
    lim = lim3(HEAD_C, HEAD_T)
    for dz in DZ_GRID:
        anyc, _ = sc.clash(row_vectors(2.15, P0, dz, HEAD_C, HEAD_T), lim)
        rows.append(dict(px=2.15, py=P0, dz_m=float(dz), **sc.stats(anyc)))
    dfr = pd.DataFrame(rows)
    dfr.to_csv(RESULTS / "sweep_dz_rows_x215.csv", index=False)
    dmin_rows, _ = min_clear_dz(sc, row_vectors, 2.15, P0, HEAD_C, HEAD_T,
                                np.sqrt(safe_distance(HEAD_C, HEAD_T) ** 2 - P0 ** 2))
    summ["D_rows_raised_x215"] = dict(min_lift_m=dmin_rows,
                                      hours_at_dz={f"{dz:.2f}": float(dfr[np.isclose(dfr.dz_m, dz)].clash_hours.iloc[0])
                                                   for dz in DZ_SHOW})

    # ---- F. Validation against the app's own classes ----
    print("F. validation against CollisionDetector / InfiniteKernel pair set ...")
    val = []
    for T in [0.15, 0.30]:
        for dz in [0.0, 0.20, 0.30, 0.50]:
            c = HEAD_C
            geo = PanelGeometry(width=S.PANEL_W, length=S.PANEL_L, thickness=T,
                                pivot_offset=(0.0, 0.0, S.PIVOT_DEPTH - T / 2))
            cfg = S.make_cfg(c)
            mine, _ = sc.clash(checker_vectors(P0, P0, dz, c, T), lim3(c, T))
            # (1) same vectors through CollisionDetector
            col = CollisionDetector(geo, cfg)
            a1 = np.zeros(len(sc.w), bool)
            for (_, _, v) in checker_vectors(P0, P0, dz, c, T):
                a1 |= col.check_clash(np.zeros(3), v, sc.R)
            # (2) the app's 3x3 kernel with pivots lifted by parity, all 36 pairs
            ker = InfiniteKernel(geo, cfg)
            piv = {k: p.copy() for k, p in ker.pivots.items()}
            for (r, cc), p in piv.items():
                p[2] = dz * ((r + cc) % 2)
            keys = list(piv)
            a2 = np.zeros(len(sc.w), bool)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    a2 |= ker.collider.check_clash(piv[keys[i]], piv[keys[j]], sc.R)
            val.append(dict(depth_m=T, dz_m=dz, study_h=float(sc.w[mine].sum() / 3600),
                            detector_mismatch=int((mine != a1).sum()), kernel_mismatch=int((mine != a2).sum())))
    dfv = pd.DataFrame(val)
    dfv.to_csv(RESULTS / "validation_vs_app.csv", index=False)
    assert (dfv.detector_mismatch == 0).all() and (dfv.kernel_mismatch == 0).all(), dfv
    summ["F_validation"] = "study == CollisionDetector == 3x3 kernel with lifted pivots (0 mismatching samples)"

    summ["runtime_s"] = time.time() - t0
    json.dump(summ, open(RESULTS / "summary.json", "w"), indent=2,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"Done in {summ['runtime_s']:.0f} s")


# --------------------------------------------------------------------------
# Shading side effect of the lift (real 4x4 fields, 16 positions)
# --------------------------------------------------------------------------
def _shade_worker(args):
    from lcp.physics.shadows import ShadowEngine
    dz, i, j, az, el = args
    sun = pd.DataFrame({"az": az, "el": el})
    R = S.orientations(sun, S.PLANT_ROTATION)
    sv = S.unit_vectors(az - S.PLANT_ROTATION, el)
    sx, sy = 3 * P0 + S.FIELD_SPACING_X, 3 * P0 + S.FIELD_SPACING_Y
    pts = {}
    for fi in range(-3, 4):
        for fj in range(-3, 4):
            for a in range(4):
                for b in range(4):
                    pts[(fi, fj, a, b)] = np.array([fi * sx + a * P0, fj * sy + b * P0, dz * ((a + b) % 2)])
    me = pts[(0, 0, i, j)]
    offs = [v - me for k, v in pts.items() if k != (0, 0, i, j) and np.hypot(*(v - me)[:2]) <= 8.1]
    eng = ShadowEngine(S.make_geo())
    o = np.zeros(3)
    return np.array([eng.calculate_loss(o, R[k], [(x, R[k]) for x in offs], sv[k])[0] for k in range(len(az))])


def shading():
    from multiprocessing import Pool
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    sun = S.load_sun_pvlib("2025-01-01", "2026-01-01")
    sun = sun[sun.index.minute % 20 == 0]
    sun = sun[sun["el"] >= S.MIN_ELEVATION]
    dni_w = S.DNI()(sun.index.tz_convert(S.TZ).tz_localize(None))
    rows = []
    for dz in DZ_SHOW:
        jobs = [(dz, i, j, sun["az"].values, sun["el"].values) for i in range(4) for j in range(4)]
        with Pool() as pool:
            losses = pool.map(_shade_worker, jobs)
        per = np.array([float((dni_w * l).sum() / dni_w.sum()) for l in losses])
        par = np.array([(i + j) % 2 for i in range(4) for j in range(4)])
        rows.append(dict(dz_m=dz, annual_shading_loss_pct=100 * per.mean(),
                         low_panels_pct=100 * per[par == 0].mean(), raised_panels_pct=100 * per[par == 1].mean()))
        print(rows[-1])
    pd.DataFrame(rows).to_csv(RESULTS / "shading_vs_dz.csv", index=False)
    print(f"Done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    shading() if "--shading" in sys.argv else main()
