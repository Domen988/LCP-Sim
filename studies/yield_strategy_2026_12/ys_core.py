"""
Core geometry for the yield-strategy study: fast clash test for two NON-parallel panels.

The desktop app tests non-parallel boxes with CollisionDetector._check_sat (separating
axis theorem, 15 axes, each box grown by tolerance/2 per side, box centre at
pivot + R @ pivot_offset). This module re-implements exactly that rule in numba so that
hundreds of millions of cases can be evaluated; tests/core_test.py checks it against the
app's own function and against an independent LP feasibility test.

Angles in degrees. Frame: X = plant east-ish, Y = plant north-ish, Z = up; azimuth is the
LOCAL azimuth (sun azimuth minus plant rotation), clockwise from +Y.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

D2R = np.pi / 180.0


@njit(cache=True)
def axes_of(az, el, out):
    """Rows of out = right, up, normal (same construction as lcp.physics.kinematics.AzElRig)."""
    a = az * D2R
    e = el * D2R
    ce = np.cos(e)
    se = np.sin(e)
    sa = np.sin(a)
    ca = np.cos(a)
    nx = ce * sa
    ny = ce * ca
    nz = se
    if abs(nz) > 0.9999:            # the app's zenith special case
        rx = 1.0
        ry = 0.0
    else:
        rx = ca
        ry = -sa
    rz = 0.0
    out[0, 0] = rx
    out[0, 1] = ry
    out[0, 2] = rz
    out[1, 0] = ny * rz - nz * ry   # up = normal x right
    out[1, 1] = nz * rx - nx * rz
    out[1, 2] = nx * ry - ny * rx
    out[2, 0] = nx
    out[2, 1] = ny
    out[2, 2] = nz


@njit(cache=True)
def _sat(A, B, tx, ty, tz, e0, e1, e2):
    """True if the two boxes (axes rows of A / B, half extents e0, e1, e2) are NOT separated."""
    # 6 face normals
    for which in range(2):
        for i in range(3):
            if which == 0:
                ax0 = A[i, 0]
                ax1 = A[i, 1]
                ax2 = A[i, 2]
            else:
                ax0 = B[i, 0]
                ax1 = B[i, 1]
                ax2 = B[i, 2]
            tp = abs(tx * ax0 + ty * ax1 + tz * ax2)
            ra = (e0 * abs(A[0, 0] * ax0 + A[0, 1] * ax1 + A[0, 2] * ax2)
                  + e1 * abs(A[1, 0] * ax0 + A[1, 1] * ax1 + A[1, 2] * ax2)
                  + e2 * abs(A[2, 0] * ax0 + A[2, 1] * ax1 + A[2, 2] * ax2))
            rb = (e0 * abs(B[0, 0] * ax0 + B[0, 1] * ax1 + B[0, 2] * ax2)
                  + e1 * abs(B[1, 0] * ax0 + B[1, 1] * ax1 + B[1, 2] * ax2)
                  + e2 * abs(B[2, 0] * ax0 + B[2, 1] * ax1 + B[2, 2] * ax2))
            if tp > ra + rb:
                return False
    # 9 edge-edge axes
    for i in range(3):
        for j in range(3):
            c0 = A[i, 1] * B[j, 2] - A[i, 2] * B[j, 1]
            c1 = A[i, 2] * B[j, 0] - A[i, 0] * B[j, 2]
            c2 = A[i, 0] * B[j, 1] - A[i, 1] * B[j, 0]
            nrm = np.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
            if nrm <= 1e-6:
                continue
            c0 /= nrm
            c1 /= nrm
            c2 /= nrm
            tp = abs(tx * c0 + ty * c1 + tz * c2)
            ra = (e0 * abs(A[0, 0] * c0 + A[0, 1] * c1 + A[0, 2] * c2)
                  + e1 * abs(A[1, 0] * c0 + A[1, 1] * c1 + A[1, 2] * c2)
                  + e2 * abs(A[2, 0] * c0 + A[2, 1] * c1 + A[2, 2] * c2))
            rb = (e0 * abs(B[0, 0] * c0 + B[0, 1] * c1 + B[0, 2] * c2)
                  + e1 * abs(B[1, 0] * c0 + B[1, 1] * c1 + B[1, 2] * c2)
                  + e2 * abs(B[2, 0] * c0 + B[2, 1] * c1 + B[2, 2] * c2))
            if tp > ra + rb:
                return False
    return True


@njit(cache=True)
def clash_pair(azA, elA, azB, elB, vx, vy, vz, hw, ht, off, min_el, A, B):
    """Panel A at the origin pivot, panel B at pivot (vx, vy, vz). True = closer than the clearance.

    hw = W/2 + clearance/2, ht = depth/2 + clearance/2, off = pivot depth - depth/2
    (distance from the pivot to the box centre along the panel normal).
    A, B: 3x3 work arrays.
    """
    axes_of(azA, max(min_el, elA), A)
    axes_of(azB, max(min_el, elB), B)
    tx = vx + off * (B[2, 0] - A[2, 0])
    ty = vy + off * (B[2, 1] - A[2, 1])
    tz = vz + off * (B[2, 2] - A[2, 2])
    return _sat(A, B, tx, ty, tz, hw, hw, ht)


@njit(cache=True)
def clash_any4(azT, elT, azY, elY, p, hw, ht, off, min_el, A, B):
    """Tracker at the origin against yielders at its four neighbours (+-p along X and Y)."""
    if clash_pair(azT, elT, azY, elY, p, 0.0, 0.0, hw, ht, off, min_el, A, B):
        return True
    if clash_pair(azT, elT, azY, elY, -p, 0.0, 0.0, hw, ht, off, min_el, A, B):
        return True
    if clash_pair(azT, elT, azY, elY, 0.0, p, 0.0, hw, ht, off, min_el, A, B):
        return True
    if clash_pair(azT, elT, azY, elY, 0.0, -p, 0.0, hw, ht, off, min_el, A, B):
        return True
    return False


@njit(parallel=True, cache=True)
def clash_any4_many(azT, elT, azY, elY, p, hw, ht, off, min_el):
    """Vector version of clash_any4 for arrays of orientations."""
    n = len(azT)
    out = np.zeros(n, dtype=np.bool_)
    for i in prange(n):
        A = np.empty((3, 3))
        B = np.empty((3, 3))
        out[i] = clash_any4(azT[i], elT[i], azY[i], elY[i], p, hw, ht, off, min_el, A, B)
    return out


@njit(parallel=True, cache=True)
def build_unsafe_map(az_grid, elT_grid, elY_grid, daz, p, hw, ht, off, min_el):
    """unsafe[ia, iT, iY] = True if a yielder at (az + d, elY) for ANY d in daz is closer than
    the clearance to a tracker at (az, elT), for any of the four neighbour directions."""
    na, nT, nY, nd = len(az_grid), len(elT_grid), len(elY_grid), len(daz)
    out = np.zeros((na, nT, nY), dtype=np.bool_)
    for ia in prange(na):
        A = np.empty((3, 3))
        B = np.empty((3, 3))
        az = az_grid[ia]
        for iT in range(nT):
            eT = elT_grid[iT]
            for iY in range(nY):
                eY = elY_grid[iY]
                hit = False
                for k in range(nd):
                    if clash_any4(az, eT, az + daz[k], eY, p, hw, ht, off, min_el, A, B):
                        hit = True
                        break
                out[ia, iT, iY] = hit
    return out


class Geometry:
    """Panel and layout numbers in one place (defaults = desktop app)."""

    def __init__(self, width=1.46, depth=0.15, pivot_depth=0.38, pitch=1.70, clearance=0.05, min_el=15.0):
        self.width, self.depth, self.pivot_depth = width, depth, pivot_depth
        self.pitch, self.clearance, self.min_el = pitch, clearance, min_el

    @property
    def hw(self):
        return self.width / 2 + self.clearance / 2

    @property
    def ht(self):
        return self.depth / 2 + self.clearance / 2

    @property
    def off(self):
        return self.pivot_depth - self.depth / 2

    def args(self):
        return (self.pitch, self.hw, self.ht, self.off, self.min_el)

    def label(self):
        return f"depth{self.depth:.2f}_clr{int(round(self.clearance*100)):02d}"
