#!/usr/bin/env python3
"""
End-to-end tests of the planner and the verifier.

    python studies/yield_strategy_2026_12/tests/plan_test.py     (~2 min)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "spacing_2026_12"))
sys.path.insert(0, str(HERE.parents[2]))
import spacing_study as S  # noqa: E402
import run_study as RS  # noqa: E402
import ys_core as C  # noqa: E402
import ys_eval as E  # noqa: E402
import ys_map as M  # noqa: E402
import ys_plan as P  # noqa: E402
from lcp.core.config import ScenarioConfig  # noqa: E402
from lcp.core.geometry import PanelGeometry  # noqa: E402
from lcp.physics.collisions import CollisionDetector  # noqa: E402
from lcp.physics.kinematics import AzElRig  # noqa: E402

rng = np.random.default_rng(5)
GEOM = C.Geometry()


def test_follow():
    target = np.cumsum(rng.normal(0, 0.3, 5000))
    out = P.follow(target, 0.1)
    assert np.abs(np.diff(out)).max() <= 0.1 + 1e-12
    slow = np.linspace(0, 10, 5000)
    assert np.allclose(P.follow(slow, 0.1), slow)
    print("follow(): rate limit respected, slow targets followed exactly")


def test_map_lookup(sm_raw):
    """Raw map cells must equal the direct clash test, including the 90-deg periodicity."""
    A, B = np.empty((3, 3)), np.empty((3, 3))
    mism = 0
    n = 20000
    for _ in range(n):
        azT = float(rng.integers(0, 360))
        elT = sm_raw.elT_lo + 0.5 * float(rng.integers(0, len(sm_raw.elT)))
        azY = float(rng.integers(-180, 540))
        elY = 15.0 + float(rng.integers(0, 76))
        direct = C.clash_any4(azT, elT, azY, elY, *GEOM.args(), A, B)
        mism += int(bool(M.lookup(sm_raw.unsafe, sm_raw.elT_lo, azT, elT, azY, elY)) != direct)
    print(f"safety map vs direct test (random azimuths in all quadrants): {mism} mismatches in {n}")
    assert mism == 0


def test_days(sm):
    sun = S.load_sun_csv([(2025, 10), (2025, 11), (2025, 12)])
    rig = AzElRig()
    col = CollisionDetector(PanelGeometry(width=GEOM.width, length=GEOM.width, thickness=GEOM.depth,
                                          pivot_offset=(0.0, 0.0, GEOM.off)), ScenarioConfig(tolerance=GEOM.clearance))
    for day in ("2025-10-28", "2025-11-05", "2025-12-21"):
        d = sun.loc[day]
        az, el = d["az"].values - RS.ROT, d["el"].values
        a, b, pa, pb, p0 = RS.plans_for_day(sm, az, el, P.V_MOTOR, P.V_PLAN, P.TIME_MARGIN_S)
        assert a["feasible"] and b["feasible"], day
        # pure tracking must clash on these days (otherwise the test proves nothing)
        s0 = E.simulate(az, el, p0)
        assert E.verify(s0, GEOM, E.scenarios()[:1])["nominal"] > 0
        for name, plan in (("ALL", pa), ("HALF", pb)):
            # commanded motion: planned axes stay within the planning speed. In ALL the azimuth simply
            # follows the sun (already limited to the motor speed), so it is checked against V_MOTOR.
            for g in ("T", "Y"):
                off = ~(plan["track" + g][1:] & plan["track" + g][:-1])
                az_lim = P.V_MOTOR + 1e-6 if name == "ALL" else P.V_PLAN + 0.6
                assert np.abs(np.diff(plan["az" + g]))[off].max(initial=0) <= az_lim, (day, name)
                assert np.abs(np.diff(plan["el" + g]))[off].max(initial=0) <= P.V_PLAN + 0.6, (day, name)
            sim = E.simulate(az, el, plan)
            ver = E.verify(sim, GEOM)
            assert max(ver.values()) == 0, (day, name, {k: v for k, v in ver.items() if v})
            # same check with the desktop app's own collision code on the simulated motion
            m = sim["sun_el"] > 60
            RT = rig.get_orientation(sim["azT"][m], np.maximum(15.0, sim["elT"][m]))
            RY = rig.get_orientation(sim["azY"][m], np.maximum(15.0, sim["elY"][m]))
            app = np.zeros(int(m.sum()), bool)
            for v in ([GEOM.pitch, 0, 0], [-GEOM.pitch, 0, 0], [0, GEOM.pitch, 0], [0, -GEOM.pitch, 0]):
                app |= col.check_clash(np.zeros(3), np.array(v, float), RT, rot_b=RY)
            assert app.sum() == 0, (day, name)
            print(f"{day} {name:4s}: 27 scenarios clean, app CollisionDetector clean on {int(m.sum())} s, "
                  f"off sun {int((~plan['trackY']).sum())} min")


if __name__ == "__main__":
    test_follow()
    test_map_lookup(M.SafeMap(GEOM, dilate=False))
    test_days(M.SafeMap(GEOM))
    print("OK")
