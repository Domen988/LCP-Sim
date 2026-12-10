"""
Second-by-second simulation and verification of a day plan.

A day plan gives, at 1-min knots, the commanded pose of two panel groups:
  group T ("trackers")  and  group Y ("yielders"); in the ALL-DIP strategy both get the same command.
Between knots the controller interpolates linearly; where a group is in TRACK at both
neighbouring knots it follows the true sun. Every motor is rate limited.

The verification does not use the safety map. It rebuilds both groups' real motion at 1 s and
tests every second with the box clash test, nominally and with timing / pointing errors.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

import ys_core as C
import ys_plan as P

POINT_TOL_COS = 0.9999      # app's pointing threshold (0.81 deg)
D2R = np.pi / 180.0


def command_1s(sun_az, sun_el, knot_az, knot_el, knot_track):
    """1 s command of one group from its 1-min knots (TRACK segments follow the true sun)."""
    n1 = len(knot_az)
    f = np.arange(60) / 60.0
    az = (knot_az[:-1, None] * (1 - f) + knot_az[1:, None] * f).reshape(-1)
    el = (knot_el[:-1, None] * (1 - f) + knot_el[1:, None] * f).reshape(-1)
    az = np.append(az, knot_az[-1])
    el = np.append(el, knot_el[-1])
    both = np.repeat(knot_track[:-1] & knot_track[1:], 60)
    both = np.append(both, knot_track[-1])
    az[both] = sun_az[both]
    el[both] = sun_el[both]
    assert len(az) == (n1 - 1) * 60 + 1
    return az, el


def simulate(sun_az_1min, sun_el_1min, plan, v_motor=P.V_MOTOR):
    """plan: dict with 1-min arrays azT, elT, trackT, azY, elY, trackY (local azimuth, deg).
    Returns 1 s arrays: sun, actual pose of group T and group Y."""
    sun_az, sun_el = P.interp_dir(sun_az_1min, sun_el_1min, 60)
    maz, mel = P.axis_speeds(v_motor)
    out = dict(sun_az=sun_az, sun_el=sun_el)
    for g in ("T", "Y"):
        caz, cel = command_1s(sun_az, sun_el, plan["az" + g], plan["el" + g], plan["track" + g])
        out["az" + g] = P.follow(caz, maz / 60.0)
        out["el" + g] = P.follow(cel, mel / 60.0)
    return out


@njit(cache=True)
def off_sun(az, el, sun_az, sun_el, min_el):
    """True where the panel misses the sun by more than the pointing tolerance."""
    out = np.zeros(len(az), dtype=np.bool_)
    for i in range(len(az)):
        e = max(min_el, el[i]) * D2R
        s = sun_el[i] * D2R
        c = np.sin(e) * np.sin(s) + np.cos(e) * np.cos(s) * np.cos((az[i] - sun_az[i]) * D2R)
        out[i] = c < POINT_TOL_COS
    return out


@njit(parallel=True, cache=True)
def clash_series(azT, elT, azY, elY, shift, dT_el, dY_el, dY_az, p, hw, ht, off, min_el):
    """Clash flag per second. Group Y is evaluated `shift` seconds late (+) or early (-) and with
    constant pointing offsets, against group T with an elevation offset."""
    n = len(azT)
    out = np.zeros(n, dtype=np.bool_)
    for i in prange(n):
        j = i - shift
        if j < 0:
            j = 0
        elif j >= n:
            j = n - 1
        A = np.empty((3, 3))
        B = np.empty((3, 3))
        out[i] = C.clash_any4(azT[i], elT[i] + dT_el, azY[j] + dY_az, elY[j] + dY_el, p, hw, ht, off, min_el, A, B)
    return out


def scenarios(time_s=30, point=0.5):
    """Nominal + timing errors + pointing errors + both combined (27 cases)."""
    sc = [("nominal", 0, 0.0, 0.0, 0.0)]
    for sh in (-time_s, time_s):
        sc.append((f"time {sh:+d}s", sh, 0.0, 0.0, 0.0))
    for a in (-point, point):
        for b in (-point, point):
            for c in (-point, point):
                sc.append((f"point T{a:+.1f} Y{b:+.1f} az{c:+.1f}", 0, a, b, c))
                for sh in (-time_s, time_s):
                    sc.append((f"time {sh:+d}s + point T{a:+.1f} Y{b:+.1f} az{c:+.1f}", sh, a, b, c))
    return sc


def verify(sim, geom: C.Geometry, sc=None, el_floor=40.0):
    """Returns {scenario: seconds with a clash} for the part of the day with the sun above el_floor."""
    m = sim["sun_el"] > el_floor
    azT, elT, azY, elY = (np.ascontiguousarray(sim[k][m]) for k in ("azT", "elT", "azY", "elY"))
    res = {}
    for name, sh, a, b, c in (sc or scenarios()):
        res[name] = int(clash_series(azT, elT, azY, elY, sh, a, b, c, *geom.args()).sum())
    return res


def min_clearance(sim, geom: C.Geometry, el_floor=40.0, grid_cm=(0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30)):
    """Largest clearance (cm, from grid) that the nominal motion keeps all day."""
    m = sim["sun_el"] > el_floor
    azT, elT, azY, elY = (np.ascontiguousarray(sim[k][m]) for k in ("azT", "elT", "azY", "elY"))
    best = -1
    for c in grid_cm:
        g = C.Geometry(width=geom.width, depth=geom.depth, pivot_depth=geom.pivot_depth, pitch=geom.pitch,
                       clearance=c / 100.0, min_el=geom.min_el)
        if clash_series(azT, elT, azY, elY, 0, 0.0, 0.0, 0.0, *g.args()).any():
            break
        best = c
    return best
