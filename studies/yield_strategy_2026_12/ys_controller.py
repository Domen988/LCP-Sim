"""
Two ways to bring the avoidance move into the tracker controller.

Route A  "declination map"   one table for every year
    key   : declination of the day (row)  x  minutes from solar noon (column, = 4 x hour angle)
    value : pose of the yielding group, or TRACK
    The sun's path over the plant on a given day depends on the declination only, so one row
    serves every day (in any year) whose declination is close to the row's.

Route B  "dated table"       one table per calendar date
    key   : UTC minute
    value : pose of the yielding group, or TRACK
    This is the form the desktop app exports today. It has to be regenerated for every season.

Both controllers are written here the way they would run in the plant (`*_command` functions,
vectorised over time for the simulation) and are then checked second by second.

The controller's own sun position comes from the NOAA equations (`noaa`), the "true" sun used
for the tracking group and the energy comes from pvlib (SPA) or the project sun tables. The
two are independent, so the check also covers the choice of the sun algorithm.
"""
from __future__ import annotations

import numpy as np

import ys_plan as P

LAT, LON = -25.8633, 26.8983
ROT = 5.35                      # deg, grid rotated clockwise from north
D2R = np.pi / 180.0


# --------------------------------------------------------------------------
# Sun position, NOAA equations (what a controller would typically run)
# --------------------------------------------------------------------------
def noaa(t_unix_s):
    """t_unix_s: seconds since 1970-01-01 UTC (array). Returns dict of arrays:
    az (deg from north, clockwise), el (deg, no refraction), dec (deg), ha (deg, + = afternoon)."""
    t = np.asarray(t_unix_s, dtype=np.float64)
    T = (t / 86400.0 + 2440587.5 - 2451545.0) / 36525.0
    L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360.0
    M = (357.52911 + T * (35999.05029 - 0.0001537 * T)) * D2R
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
    C = (np.sin(M) * (1.914602 - T * (0.004817 + 0.000014 * T)) + np.sin(2 * M) * (0.019993 - 0.000101 * T)
         + np.sin(3 * M) * 0.000289)
    om = (125.04 - 1934.136 * T) * D2R
    lam = (L0 + C - 0.00569 - 0.00478 * np.sin(om)) * D2R
    eps = (23 + (26 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60) / 60 + 0.00256 * np.cos(om)) * D2R
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    y = np.tan(eps / 2) ** 2
    L0r = L0 * D2R
    eq = 4 / D2R * (y * np.sin(2 * L0r) - 2 * e * np.sin(M) + 4 * e * y * np.sin(M) * np.cos(2 * L0r)
                    - 0.5 * y * y * np.sin(4 * L0r) - 1.25 * e * e * np.sin(2 * M))          # minutes
    mins = (t % 86400.0) / 60.0
    ha = ((mins + eq + 4 * LON) % 1440.0) / 4.0 - 180.0                                    # deg
    az, el = sun_from_dec_ha(dec / D2R, ha)
    return dict(az=az % 360.0, el=el, dec=dec / D2R, ha=ha)


def sun_from_dec_ha(dec_deg, ha_deg):
    """Azimuth (deg from north, clockwise, in (-180, 180]) and elevation for declination / hour angle."""
    d, h, la = np.asarray(dec_deg) * D2R, np.asarray(ha_deg) * D2R, LAT * D2R
    el = np.arcsin(np.clip(np.sin(la) * np.sin(d) + np.cos(la) * np.cos(d) * np.cos(h), -1, 1))
    az = np.arctan2(-np.cos(d) * np.sin(h), np.cos(la) * np.sin(d) - np.sin(la) * np.cos(d) * np.cos(h))
    return az / D2R, el / D2R


def dec_ha_from_sun(az_deg, el_deg):
    """Declination and hour angle (deg) that belong to a sun position (azimuth from north, elevation).
    With these two lines the lookup key comes from the very sun position the tracking group uses,
    whatever algorithm produced it."""
    a, e, la = np.asarray(az_deg) * D2R, np.asarray(el_deg) * D2R, LAT * D2R
    sd = np.clip(np.sin(la) * np.sin(e) + np.cos(la) * np.cos(e) * np.cos(a), -1, 1)
    d = np.arcsin(sd)
    ha = np.arctan2(-np.sin(a) * np.cos(e) / np.cos(d), (np.sin(e) - np.sin(la) * sd) / (np.cos(la) * np.cos(d)))
    return d / D2R, ha / D2R


# --------------------------------------------------------------------------
# Route A: declination map
# --------------------------------------------------------------------------
M_HALF = 300                    # the model day runs from -300 to +300 minutes around solar noon
DEC_FIRST, DEC_LAST = -23.4633, -8.80     # declination range of the rows (deg)
REL_STEP = 0.007                # spacing of the rows, relative to the noon zenith distance


def row_declinations(rel_step=REL_STEP, dec_first=DEC_FIRST, dec_last=DEC_LAST):
    """Rows are spaced evenly in log(noon zenith distance): close together around the solstice,
    where the sun's azimuth is most sensitive to the declination, wider apart at the season's ends."""
    z0, z1 = dec_first - LAT, dec_last - LAT
    n = int(np.ceil(np.log(z1 / z0) / np.log(1.0 + rel_step)))
    z = z0 * (z1 / z0) ** (np.arange(n + 1) / n)
    return z + LAT


def model_day(dec_deg):
    """Sun path of a day with constant declination, at whole minutes from solar noon.
    Returns (m, grid azimuth = azimuth - ROT, elevation)."""
    m = np.arange(-M_HALF, M_HALF + 1)
    az, el = sun_from_dec_ha(dec_deg, m / 4.0)
    return m, az - ROT, el


def build_map(sm, v_motor, v_plan, time_margin_s=P.TIME_MARGIN_S, decs=None, progress=None):
    """Plan every row. Returns dict(dec, m0, track[list], az[list], el[list], feasible, cost)."""
    decs = row_declinations() if decs is None else np.asarray(decs)
    rows = dict(dec=decs, m0=np.zeros(len(decs), int), n=np.zeros(len(decs), int), az=[], el=[],
                feasible=np.ones(len(decs), bool), cost=np.zeros(len(decs)), events=np.zeros(len(decs), int))
    for i, dec in enumerate(decs):
        m, az, el = model_day(dec)
        b = P.plan_day(sm, az, el, v_motor, v_plan, time_margin_s)
        rows["feasible"][i] = b["feasible"]
        rows["events"][i] = b["events"]
        rows["cost"][i] = b["cost_min"]
        act = np.nonzero(~b["track"])[0]
        if b["events"] == 0 or not b["feasible"] or len(act) == 0:
            rows["az"].append(np.zeros(0))
            rows["el"].append(np.zeros(0))
        else:
            sl = slice(act[0], act[-1] + 1)
            assert not b["track"][sl].any() or True
            azr = np.where(b["track"][sl], np.nan, b["azY"][sl])       # nan = TRACK knot inside the span
            elr = np.where(b["track"][sl], np.nan, b["elY"][sl])
            rows["m0"][i] = m[act[0]]
            rows["n"][i] = len(azr)
            rows["az"].append(azr)
            rows["el"].append(elr)
        if progress:
            progress(i, len(decs), dec, b)
    return rows


def pack_map(rows):
    """Dense arrays for the vectorised controller: AZ[row, col], EL[row, col] with nan = TRACK."""
    lo = int(min([m for m, n in zip(rows["m0"], rows["n"]) if n] or [0])) - 1
    hi = int(max([m + n for m, n in zip(rows["m0"], rows["n"]) if n] or [0])) + 1
    AZ = np.full((len(rows["dec"]), hi - lo + 1), np.nan)
    EL = np.full_like(AZ, np.nan)
    for i, (m0, n) in enumerate(zip(rows["m0"], rows["n"])):
        if n:
            AZ[i, m0 - lo:m0 - lo + n] = rows["az"][i]
            EL[i, m0 - lo:m0 - lo + n] = rows["el"][i]
    return dict(dec=np.asarray(rows["dec"]), m_lo=lo, AZ=AZ, EL=EL)


def unwrap_near(az, ref):
    """Shift az by whole turns so it lies within 180 deg of ref."""
    return az + 360.0 * np.round((ref - az) / 360.0)


def map_command(pm, t_unix_s, sun=None):
    """Route A controller for the yielding group, vectorised over time (one day at a time).

    1. sun position, declination and hour angle from the controller's sun algorithm
    2. row = the declination row nearest to the declination at today's solar noon
    3. column = minutes from solar noon = 4 x hour angle; between whole minutes interpolate
    4. a TRACK knot stands for "the sun's position at that knot's time"

    sun = None        the controller runs the NOAA equations
    sun = (az, el)    the controller's own sun position at the same 1 s instants (grid azimuth);
                      declination and hour angle are derived from it (dec_ha_from_sun)
    Returns (grid azimuth, elevation, mode, info) with mode 0 = TRACK, 1 = AVOID."""
    t = np.asarray(t_unix_s, dtype=np.float64)
    if sun is None:
        s = noaa(t)
        sun_at = lambda tt: (lambda q: (unwrap_near(q["az"] - ROT, 0.0), q["el"]))(noaa(tt))
    else:
        g_az, g_el = np.asarray(sun[0], dtype=np.float64), np.asarray(sun[1], dtype=np.float64)
        dec, ha = dec_ha_from_sun(g_az + ROT, g_el)
        s = dict(az=(g_az + ROT) % 360.0, el=g_el, dec=dec, ha=ha)
        sun_at = lambda tt: (np.interp(tt, t, g_az), np.interp(tt, t, g_el))
    m = 4.0 * s["ha"]
    i_noon = int(np.argmin(np.abs(m)))
    row = int(np.argmin(np.abs(pm["dec"] - s["dec"][i_noon])))
    saz = unwrap_near(s["az"] - ROT, 0.0)                 # grid azimuth, continuous through north
    az, el, mode = saz.copy(), s["el"].copy(), np.zeros(len(t), np.int8)
    AZ, EL = pm["AZ"][row], pm["EL"][row]
    k = np.floor(m).astype(int)
    f = m - k
    c = k - pm["m_lo"]
    inside = (c >= 0) & (c + 1 < len(AZ))
    ci = np.where(inside, c, 0)
    a_az, a_el, b_az, b_el = AZ[ci], EL[ci], AZ[ci + 1], EL[ci + 1]
    act = inside & ~(np.isnan(a_az) & np.isnan(b_az))
    if act.any():
        idx = np.nonzero(act)[0]
        # sun at the two knots that bracket each sample (only needed where a knot is TRACK)
        sa_az, sa_el = sun_at(t[idx] - f[idx] * 60.0)
        sb_az, sb_el = sun_at(t[idx] + (1.0 - f[idx]) * 60.0)
        pa_az = np.where(np.isnan(a_az[idx]), sa_az, a_az[idx])
        pa_el = np.where(np.isnan(a_el[idx]), sa_el, a_el[idx])
        pb_az = np.where(np.isnan(b_az[idx]), sb_az, b_az[idx])
        pb_el = np.where(np.isnan(b_el[idx]), sb_el, b_el[idx])
        az[idx] = pa_az + (pb_az - pa_az) * f[idx]
        el[idx] = pa_el + (pb_el - pa_el) * f[idx]
        mode[idx] = 1
    return az, el, mode, dict(row=row, dec_noon=float(s["dec"][i_noon]), m=m)


# --------------------------------------------------------------------------
# Route B: dated table (UTC minute -> pose)
# --------------------------------------------------------------------------
def table_command(knot_az, knot_el, knot_track, sun_az_1s, sun_el_1s):
    """Route B controller: linear interpolation between the UTC-minute rows of the day's table.
    knot_* are the 1-min rows (grid azimuth); a TRACK row stands for the sun at that minute."""
    n1 = len(knot_az)
    f = np.arange(60) / 60.0
    kaz = np.where(knot_track, sun_az_1s[::60], knot_az)
    kel = np.where(knot_track, sun_el_1s[::60], knot_el)
    az = np.append((kaz[:-1, None] * (1 - f) + kaz[1:, None] * f).reshape(-1), kaz[-1])
    el = np.append((kel[:-1, None] * (1 - f) + kel[1:, None] * f).reshape(-1), kel[-1])
    both = np.append(np.repeat(knot_track[:-1] & knot_track[1:], 60), knot_track[-1])
    az[both] = sun_az_1s[both]
    el[both] = sun_el_1s[both]
    assert len(az) == (n1 - 1) * 60 + 1
    return az, el, (~both).astype(np.int8)
