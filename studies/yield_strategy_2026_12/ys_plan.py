"""
Planner for the yielding half of the checkerboard.

For one day it returns, per minute, the azimuth / elevation the yielding panels must hold so
that they keep the clearance to their four tracking neighbours at all times, while spending as
few minutes as possible off the sun.

Method: shortest-path search (dynamic programming) over a grid of yielder poses
(azimuth x elevation, 1 deg cells) with one extra state "TRACK" (pointing at the sun).
  * knots every 60 s, straight moves between knots, at most V_PLAN deg/min on each axis
  * every move is checked at 6 s sub-steps against the 4D safety map
  * timing margin: a pose must be safe against the tracker's pose anywhere within +-TIME_MARGIN_S
  * cost = minutes not in TRACK (+ a tiny penalty on motion to avoid useless moves)
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

import ys_map as M

SUB = 10                  # sub-steps per minute (6 s)
V_MOTOR = 5.0             # deg/min, motor limit on each axis (desktop app default)
V_PLAN = 4.0              # deg/min used for planning (80 % of the motor limit)
TIME_MARGIN_S = 30.0      # relative timing error between yielders and trackers the plan tolerates
PAD_MIN = 45              # minutes of search window before the first / after the last event
AZ_PAD = 100.0            # deg of yielder azimuth range either side of the tracker's range
INF = 1.0e9


def axis_speeds(v):
    """Speed as (azimuth, elevation) in deg/min; a single number means the same on both axes."""
    if np.ndim(v) == 0:
        return float(v), float(v)
    return float(v[0]), float(v[1])


def shift_list(margin_s=TIME_MARGIN_S):
    n = int(round(margin_s / (60.0 / SUB)))
    s = sorted(set([0, n, -n] + list(range(-n + 2, n, 2))))
    return np.array(s, dtype=np.int64)


# --------------------------------------------------------------------------
# Trajectories
# --------------------------------------------------------------------------
def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)], axis=-1)


def interp_dir(az1, el1, sub):
    """Resample 1-min sun positions to `sub` steps per minute by interpolating the direction vector.
    Returns azimuth in (-180, 180] (north = 0, continuous through noon at Koster) and elevation."""
    v = unit(az1, el1)
    n = len(az1)
    f = np.arange(sub) / sub
    V = v[:-1, None, :] * (1 - f)[None, :, None] + v[1:, None, :] * f[None, :, None]
    V = np.concatenate([V.reshape(-1, 3), v[-1:]], axis=0)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    el = np.degrees(np.arcsin(np.clip(V[:, 2], -1, 1)))
    az = np.degrees(np.arctan2(V[:, 0], V[:, 1]))
    assert len(az) == (n - 1) * sub + 1
    return az, el


@njit(cache=True)
def follow(target, step_max):
    """Rate-limited follower: the motor moves towards the target by at most step_max per step."""
    out = np.empty_like(target)
    out[0] = target[0]
    for i in range(1, len(target)):
        d = target[i] - out[i - 1]
        if d > step_max:
            d = step_max
        elif d < -step_max:
            d = -step_max
        out[i] = out[i - 1] + d
    return out


# --------------------------------------------------------------------------
# Allowed sets
# --------------------------------------------------------------------------
@njit(cache=True)
def _tcell(azT, elT, elT_lo, nT):
    a = azT % 360.0
    k = int(np.floor(a / 90.0))
    iT = int(np.round((a - 90.0 * k) / M.D_AZT))
    if iT >= nT:
        iT = 0
        k += 1
    jT = int(np.round((elT - elT_lo) / M.D_ELT))
    return iT, jT, k


@njit(parallel=True, cache=True)
def track_allowed(unsafe, elT_lo, azT, elT, shifts):
    """1 where a yielder that simply tracks is safe (with the timing margin), per sub-step."""
    n = len(azT)
    out = np.ones(n, dtype=np.uint8)
    nT, nJ, nAY, nE = unsafe.shape
    for t in prange(n):
        jY = int(np.round((elT[t] - M.ELY_LO) / M.D_ELY))
        if jY < 0 or jY >= nE:
            continue
        for s in shifts:
            tt = min(max(t - s, 0), n - 1)
            iT, jT, k = _tcell(azT[tt], elT[tt], elT_lo, nT)
            if jT < 0 or jT >= nJ:
                continue                      # tracker below the mapped range: parallel tracking is safe
            iY = int(np.round(((azT[t] - 90.0 * k) % 360.0) / M.D_AZY)) % nAY
            if unsafe[iT, jT, iY, jY]:
                out[t] = 0
                break
    return out


@njit(parallel=True, cache=True)
def allowed_sets(unsafe, elT_lo, azT, elT, az_lo, Na, shifts):
    """A[t, ia, je] = 1 where the yielder pose (az_lo + ia, ELY_LO + je) is safe at sub-step t."""
    n = len(azT)
    nT, nJ, nAY, nE = unsafe.shape
    A = np.ones((n, Na, nE), dtype=np.uint8)
    for t in prange(n):
        for s in shifts:
            tt = min(max(t - s, 0), n - 1)
            iT, jT, k = _tcell(azT[tt], elT[tt], elT_lo, nT)
            if jT < 0:
                A[t, :, :] = 0               # tracker below the mapped range: only TRACK allowed
                break
            if jT >= nJ:
                jT = nJ - 1
            for ia in range(Na):
                iY = int(np.round(((az_lo + ia - 90.0 * k) % 360.0) / M.D_AZY)) % nAY
                for je in range(nE):
                    if unsafe[iT, jT, iY, je]:
                        A[t, ia, je] = 0
    return A


# --------------------------------------------------------------------------
# Dynamic programming
# --------------------------------------------------------------------------
@njit(cache=True)
def _path_ok(A, t0, az_a, el_a, az_b, el_b, az_lo):
    Na, nE = A.shape[1], A.shape[2]
    for s in range(1, SUB + 1):
        f = s / SUB
        ia = int(np.round(az_a + (az_b - az_a) * f - az_lo))
        je = int(np.round(el_a + (el_b - el_a) * f - M.ELY_LO))
        if ia < 0 or ia >= Na or je < 0 or je >= nE:
            return False
        if A[t0 + s, ia, je] == 0:
            return False
    return True


@njit(parallel=True, cache=True)
def _dp(A, A_track, azT_k, elT_k, az_lo, vaz, vel, lam):
    K = (A.shape[0] - 1) // SUB
    Na, nE = A.shape[1], A.shape[2]
    Ra = int(np.floor(vaz + 1e-9))
    Re = int(np.floor(vel + 1e-9))
    W = 2 * Re + 1
    TRK = (2 * Ra + 1) * W
    cost = np.full((Na, nE), INF)
    ctrack = 0.0 if A_track[0] else INF
    bp = np.full((K, Na, nE), -1, dtype=np.int16)       # source of each grid state
    bpt = np.full((K, 3), -1, dtype=np.int32)           # source of TRACK: (kind, ia, ja)
    for k in range(K):
        t0 = k * SUB
        new = np.full((Na, nE), INF)
        # TRACK -> TRACK
        ok = True
        for s in range(1, SUB + 1):
            if A_track[t0 + s] == 0:
                ok = False
                break
        newtrack = INF
        if ok and ctrack < INF:
            newtrack = ctrack
            bpt[k, 0] = 0
        # -> grid states
        for ib in prange(Na):
            azb = az_lo + ib
            for jb in range(nE):
                if A[t0 + SUB, ib, jb] == 0:
                    continue
                elb = M.ELY_LO + jb
                best = INF
                code = -1
                if ctrack < INF:
                    da = abs(azb - azT_k[k])
                    de = abs(elb - elT_k[k])
                    if da <= vaz and de <= vel:
                        c = ctrack + 1.0 + lam * (da + de)
                        if _path_ok(A, t0, azT_k[k], elT_k[k], azb, elb, az_lo):
                            best = c
                            code = TRK
                for di in range(-Ra, Ra + 1):
                    ia = ib + di
                    if ia < 0 or ia >= Na:
                        continue
                    for dj in range(-Re, Re + 1):
                        ja = jb + dj
                        if ja < 0 or ja >= nE:
                            continue
                        c0 = cost[ia, ja]
                        if c0 >= INF:
                            continue
                        c = c0 + 1.0 + lam * (abs(di) + abs(dj))
                        if c < best and _path_ok(A, t0, az_lo + ia, M.ELY_LO + ja, azb, elb, az_lo):
                            best = c
                            code = (di + Ra) * W + (dj + Re)
                new[ib, jb] = best
                bp[k, ib, jb] = code
        # grid -> TRACK
        if A_track[t0 + SUB]:
            for ia in range(Na):
                da = abs(azT_k[k + 1] - (az_lo + ia))
                if da > vaz:
                    continue
                for ja in range(nE):
                    c0 = cost[ia, ja]
                    if c0 >= INF:
                        continue
                    de = abs(elT_k[k + 1] - (M.ELY_LO + ja))
                    if de > vel:
                        continue
                    c = c0 + 1.0 + lam * (da + de)
                    if c < newtrack and _path_ok(A, t0, az_lo + ia, M.ELY_LO + ja, azT_k[k + 1], elT_k[k + 1], az_lo):
                        newtrack = c
                        bpt[k, 0] = 1
                        bpt[k, 1] = ia
                        bpt[k, 2] = ja
        cost = new
        ctrack = newtrack
    return ctrack, bp, bpt


def plan_window(smap: M.SafeMap, azT_sub, elT_sub, v_plan=V_PLAN, time_margin_s=TIME_MARGIN_S, lam=0.002):
    """Plan one search window. azT_sub / elT_sub: tracker pose at every 6 s sub-step (length K*SUB+1).
    Returns (cost_minutes, track_flag[K+1], az[K+1], el[K+1]) at the 1-min knots, or None if infeasible."""
    shifts = shift_list(time_margin_s)
    az_lo = float(np.floor(azT_sub.min() - AZ_PAD))
    Na = int(np.ceil(azT_sub.max() + AZ_PAD) - az_lo) + 1
    A = allowed_sets(smap.unsafe, smap.elT_lo, azT_sub, elT_sub, az_lo, Na, shifts)
    A_track = track_allowed(smap.unsafe, smap.elT_lo, azT_sub, elT_sub, shifts)
    azT_k, elT_k = azT_sub[::SUB].copy(), elT_sub[::SUB].copy()
    K = len(azT_k) - 1
    vaz, vel = axis_speeds(v_plan)
    ctrack, bp, bpt = _dp(A, A_track, azT_k, elT_k, az_lo, vaz, vel, lam)
    if ctrack >= INF:
        return None
    Ra, Re = int(np.floor(vaz + 1e-9)), int(np.floor(vel + 1e-9))
    W = 2 * Re + 1
    track = np.zeros(K + 1, bool)
    az = np.empty(K + 1)
    el = np.empty(K + 1)
    state = ("T", 0, 0)
    for k in range(K, -1, -1):
        if state[0] == "T":
            track[k], az[k], el[k] = True, azT_k[k], elT_k[k]
        else:
            az[k], el[k] = az_lo + state[1], M.ELY_LO + state[2]
        if k == 0:
            break
        if state[0] == "T":
            kind = bpt[k - 1, 0]
            state = ("T", 0, 0) if kind == 0 else ("G", int(bpt[k - 1, 1]), int(bpt[k - 1, 2]))
        else:
            code = int(bp[k - 1, state[1], state[2]])
            if code == (2 * Ra + 1) * W:
                state = ("T", 0, 0)
            else:
                di, dj = code // W - Ra, code % W - Re
                state = ("G", state[1] + di, state[2] + dj)
    return float(ctrack), track, az, el


def plan_day(smap: M.SafeMap, sun_az_1min, sun_el_1min, v_motor=V_MOTOR, v_plan=V_PLAN,
             time_margin_s=TIME_MARGIN_S):
    """Plan one day from 1-min sun positions (azimuth any convention, elevation deg).

    Returns dict with 1-min arrays: tracker az/el (rate-limited), yielder az/el, track flag.
    Azimuths are in (-180, 180], north = 0."""
    az_s, el_s = interp_dir(sun_az_1min, sun_el_1min, SUB)
    maz, mel = axis_speeds(v_motor)
    azT = follow(az_s, maz / SUB)
    elT = follow(el_s, mel / SUB)
    n1 = len(sun_az_1min)
    out = dict(azT=azT[::SUB].copy(), elT=elT[::SUB].copy(), track=np.ones(n1, bool),
               azY=azT[::SUB].copy(), elY=elT[::SUB].copy(), events=0, feasible=True, cost_min=0.0)
    shifts = shift_list(time_margin_s)
    ta = track_allowed(smap.unsafe, smap.elT_lo, azT, elT, shifts)
    ta[elT <= 0] = 1
    bad = np.nonzero(ta == 0)[0]
    if len(bad) == 0:
        return out
    out["events"] = int((np.diff(bad) > SUB).sum() + 1)
    k0 = max(0, bad[0] // SUB - PAD_MIN)
    k1 = min(n1 - 1, bad[-1] // SUB + 1 + PAD_MIN)
    res = plan_window(smap, azT[k0 * SUB:k1 * SUB + 1], elT[k0 * SUB:k1 * SUB + 1], v_plan, time_margin_s)
    if res is None:
        out["feasible"] = False
        return out
    cost, track, az, el = res
    out["cost_min"] = cost
    out["track"][k0:k1 + 1] = track
    out["azY"][k0:k1 + 1] = az
    out["elY"][k0:k1 + 1] = el
    return out


# --------------------------------------------------------------------------
# Strategy "ALL DIP": every panel lowers its elevation together, azimuth keeps tracking
# --------------------------------------------------------------------------
EL_MISMATCH = 2           # deg: neighbours may differ this much in elevation while ramping


@njit(parallel=True, cache=True)
def allowed_all(unsafe, elT_lo, azT, sun_el, shifts, nE_all, el_lo, mismatch):
    """B[t, j] = 1 where all panels may sit at elevation el_lo + j (azimuth = tracker azimuth).

    A neighbour may be up to TIME_MARGIN late/early (different azimuth) and `mismatch` deg
    higher or lower; every such combination must be safe in the 4D map."""
    n = len(azT)
    nT, nJ, nAY, nE = unsafe.shape
    B = np.ones((n, nE_all), dtype=np.uint8)
    for t in prange(n):
        for j in range(nE_all):
            e = el_lo + j
            if e > sun_el[t] + 0.5:
                B[t, j] = 0
                continue
            jY = int(np.round((e - M.ELY_LO) / M.D_ELY))
            bad = False
            for s in shifts:
                tt = min(max(t - s, 0), n - 1)
                for de in range(-mismatch, mismatch + 1):
                    eT = min(90.0, e + de)
                    iT, jT, k = _tcell(azT[tt], eT, elT_lo, nT)
                    if jT < 0 or jT >= nJ:
                        continue
                    iY = int(np.round(((azT[t] - 90.0 * k) % 360.0) / M.D_AZY)) % nAY
                    if unsafe[iT, jT, iY, jY]:
                        bad = True
                        break
                if bad:
                    break
            if bad:
                B[t, j] = 0
    return B


@njit(cache=True)
def _dp_all(B, A_track, sun_el_k, vmax, lam, el_lo):
    K = (B.shape[0] - 1) // SUB
    nE = B.shape[1]
    R = int(np.floor(vmax + 1e-9))
    cost = np.full(nE, INF)
    ctrack = 0.0 if A_track[0] else INF
    bp = np.full((K, nE), -2, dtype=np.int32)      # -1 = from TRACK, >= 0 = from grid state
    bpt = np.full(K, -2, dtype=np.int32)

    def ok_path(t0, ea, eb):
        for s in range(1, SUB + 1):
            j = int(np.round(ea + (eb - ea) * s / SUB - el_lo))
            if j < 0 or j >= nE or B[t0 + s, j] == 0:
                return False
        return True

    for k in range(K):
        t0 = k * SUB
        new = np.full(nE, INF)
        ok = True
        for s in range(1, SUB + 1):
            if A_track[t0 + s] == 0:
                ok = False
                break
        newtrack = INF
        if ok and ctrack < INF:
            newtrack = ctrack
            bpt[k] = -1
        for jb in range(nE):
            if B[t0 + SUB, jb] == 0:
                continue
            eb = el_lo + jb
            best = INF
            src = -2
            if ctrack < INF and abs(eb - sun_el_k[k]) <= vmax:
                c = ctrack + 1.0 + lam * abs(eb - sun_el_k[k])
                if ok_path(t0, sun_el_k[k], eb):
                    best = c
                    src = -1
            for ja in range(max(0, jb - R), min(nE, jb + R + 1)):
                if cost[ja] >= INF:
                    continue
                c = cost[ja] + 1.0 + lam * abs(jb - ja)
                if c < best and ok_path(t0, el_lo + ja, eb):
                    best = c
                    src = ja
            new[jb] = best
            bp[k, jb] = src
        if A_track[t0 + SUB]:
            for ja in range(nE):
                if cost[ja] >= INF:
                    continue
                ea = el_lo + ja
                if abs(sun_el_k[k + 1] - ea) > vmax:
                    continue
                c = cost[ja] + 1.0 + lam * abs(sun_el_k[k + 1] - ea)
                if c < newtrack and ok_path(t0, ea, sun_el_k[k + 1]):
                    newtrack = c
                    bpt[k] = ja
        cost = new
        ctrack = newtrack
    return ctrack, bp, bpt


def plan_day_all(smap: M.SafeMap, sun_az_1min, sun_el_1min, v_motor=V_MOTOR, v_plan=V_PLAN,
                 time_margin_s=TIME_MARGIN_S, el_mismatch=EL_MISMATCH):
    """ALL-DIP plan for one day: common elevation for every panel, azimuth = tracking."""
    az_s, el_s = interp_dir(sun_az_1min, sun_el_1min, SUB)
    step = v_motor / SUB
    azT = follow(az_s, step)
    elT = follow(el_s, step)
    n1 = len(sun_az_1min)
    out = dict(azT=azT[::SUB].copy(), elT=elT[::SUB].copy(), track=np.ones(n1, bool),
               el=elT[::SUB].copy(), events=0, feasible=True, cost_min=0.0)
    shifts = shift_list(time_margin_s)
    ta = track_allowed(smap.unsafe, smap.elT_lo, azT, elT, shifts)
    ta[elT <= 0] = 1
    bad = np.nonzero(ta == 0)[0]
    if len(bad) == 0:
        return out
    out["events"] = int((np.diff(bad) > SUB).sum() + 1)
    k0 = max(0, bad[0] // SUB - PAD_MIN)
    k1 = min(n1 - 1, bad[-1] // SUB + 1 + PAD_MIN)
    sl = slice(k0 * SUB, k1 * SUB + 1)
    el_lo = float(np.ceil(smap.elT_lo))
    nE_all = int(round(90.0 - el_lo)) + 1
    B = allowed_all(smap.unsafe, smap.elT_lo, azT[sl], elT[sl], shifts, nE_all, el_lo, int(el_mismatch))
    ctrack, bp, bpt = _dp_all(B, ta[sl], elT[sl][::SUB].copy(), float(v_plan), 0.002, el_lo)
    if ctrack >= INF:
        out["feasible"] = False
        return out
    K = k1 - k0
    track = np.zeros(K + 1, bool)
    el = np.empty(K + 1)
    state = -1
    elk = elT[sl][::SUB]
    for k in range(K, -1, -1):
        if state == -1:
            track[k], el[k] = True, elk[k]
        else:
            el[k] = el_lo + state
        if k == 0:
            break
        state = int(bpt[k - 1]) if state == -1 else int(bp[k - 1, state])
    out["cost_min"] = float(ctrack)
    out["track"][k0:k1 + 1] = track
    out["el"][k0:k1 + 1] = el
    return out
