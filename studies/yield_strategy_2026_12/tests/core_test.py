#!/usr/bin/env python3
"""
Tests for ys_core: the fast clash test must equal
  (1) the desktop app's CollisionDetector (general SAT path), and
  (2) an independent method: LP feasibility of "a point inside both grown boxes".

    python studies/yield_strategy_2026_12/tests/core_test.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))
import ys_core as C  # noqa: E402
from lcp.core.config import ScenarioConfig  # noqa: E402
from lcp.core.geometry import PanelGeometry  # noqa: E402
from lcp.physics.collisions import CollisionDetector  # noqa: E402
from lcp.physics.kinematics import AzElRig  # noqa: E402

rng = np.random.default_rng(11)
rig = AzElRig()


def random_cases(n, near_parallel_share=0.5):
    azT = rng.uniform(0, 360, n)
    elT = rng.uniform(16, 89, n)
    azY = rng.uniform(0, 360, n)
    elY = rng.uniform(16, 89, n)
    k = int(n * near_parallel_share)          # the cases that matter: similar azimuth, lower elevation
    azY[:k] = azT[:k] + rng.uniform(-4, 4, k)
    elT[:k] = rng.uniform(55, 89, k)
    elY[:k] = elT[:k] - rng.uniform(0, 40, k)
    elY = np.clip(elY, 15, 89.9)
    return azT, elT, azY, elY


def test_vs_app():
    total = mism = clashing = 0
    for depth, clr, pitch in [(0.15, 0.05, 1.70), (0.30, 0.05, 1.70), (0.45, 0.10, 1.70), (0.15, 0.0, 1.55), (0.20, 0.10, 2.0)]:
        g = C.Geometry(depth=depth, clearance=clr, pitch=pitch)
        geo = PanelGeometry(width=g.width, length=g.width, thickness=depth, pivot_offset=(0.0, 0.0, g.off))
        col = CollisionDetector(geo, ScenarioConfig(grid_pitch_x=pitch, grid_pitch_y=pitch, tolerance=clr))
        azT, elT, azY, elY = random_cases(20000)
        RT = rig.get_orientation(azT, np.maximum(15.0, elT))
        RY = rig.get_orientation(azY, np.maximum(15.0, elY))
        app = np.zeros(len(azT), bool)
        for v in ([pitch, 0, 0], [-pitch, 0, 0], [0, pitch, 0], [0, -pitch, 0]):
            app |= col.check_clash(np.zeros(3), np.array(v, float), RT, rot_b=RY)
        mine = C.clash_any4_many(azT, elT, azY, elY, *g.args())
        total += len(azT)
        mism += int((app != mine).sum())
        clashing += int(app.sum())
    print(f"vs app CollisionDetector: {mism} mismatches in {total} cases ({clashing} clashing)")
    assert mism == 0


def lp_intersect(cA, AxA, cB, AxB, ext):
    """Independent test: is there a point inside both boxes? Variables = box coordinates (a, b)."""
    # cA + AxA^T a = cB + AxB^T b  ->  [AxA^T, -AxB^T] [a; b] = cB - cA
    Aeq = np.hstack([AxA.T, -AxB.T])
    beq = cB - cA
    bounds = [(-ext[i % 3], ext[i % 3]) for i in range(6)]
    res = linprog(np.zeros(6), A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    return res.status == 0


def test_vs_lp():
    g = C.Geometry()
    azT, elT, azY, elY = random_cases(4000, near_parallel_share=0.8)
    ext = np.array([g.hw, g.hw, g.ht])
    A = np.empty((3, 3))
    B = np.empty((3, 3))
    mism = clashing = borderline = 0
    for i in range(len(azT)):
        v = np.array([[g.pitch, 0, 0], [-g.pitch, 0, 0], [0, g.pitch, 0], [0, -g.pitch, 0]][i % 4], float)
        mine = C.clash_pair(azT[i], elT[i], azY[i], elY[i], v[0], v[1], v[2], g.hw, g.ht, g.off, g.min_el, A, B)
        C.axes_of(azT[i], max(15.0, elT[i]), A)
        C.axes_of(azY[i], max(15.0, elY[i]), B)
        lp = lp_intersect(g.off * A[2], A.copy(), v + g.off * B[2], B.copy(), ext)
        if lp != mine:
            # tolerate only true borderline cases: re-test with boxes 0.1 mm larger / smaller
            a = lp_intersect(g.off * A[2], A.copy(), v + g.off * B[2], B.copy(), ext + 1e-4)
            b = lp_intersect(g.off * A[2], A.copy(), v + g.off * B[2], B.copy(), ext - 1e-4)
            if a != b:
                borderline += 1
            else:
                mism += 1
        clashing += int(mine)
    print(f"vs independent LP test: {mism} mismatches in {len(azT)} cases ({clashing} clashing, {borderline} within 0.1 mm of touching)")
    assert mism == 0


def test_parallel_limit():
    """For identical orientations the test must reduce to the parallel-box rule of the spacing study."""
    g = C.Geometry()
    az = rng.uniform(0, 360, 20000)
    el = rng.uniform(60, 89, 20000)
    mine = C.clash_any4_many(az, el, az, el, *g.args())
    a, e = np.radians(az), np.radians(el)
    W, T = g.width + g.clearance, g.depth + g.clearance
    ref = np.zeros(len(az), bool)
    for vx, vy in ((g.pitch, 0), (0, g.pitch)):
        dx = vx * np.cos(a) - vy * np.sin(a)
        h = vx * np.sin(a) + vy * np.cos(a)
        ref |= (np.abs(dx) < W) & (np.abs(np.sin(e) * h) < W) & (np.abs(np.cos(e) * h) < T)
    print(f"parallel limit: {(mine != ref).sum()} mismatches in {len(az)} cases ({ref.sum()} clashing)")
    assert (mine != ref).sum() == 0


if __name__ == "__main__":
    test_vs_app()
    test_vs_lp()
    test_parallel_limit()
    print("OK")
