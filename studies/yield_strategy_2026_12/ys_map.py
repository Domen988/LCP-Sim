"""
4D safety map for the yield strategy.

unsafe[azT, elT, azY, elY] = True when a yielding panel at (azY, elY) is closer than the
clearance to a tracking neighbour at (azT, elT), for any of the four neighbour directions.

The square grid repeats every 90 deg, so the tracker azimuth is stored for [0, 90) only and
the yielder azimuth is shifted by the same multiple of 90 deg on lookup.

Planning margin: the unsafe set is grown by 1 deg in every dimension (box dilation), which
covers grid rounding plus +-0.5 deg of pointing error on either panel.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

import ys_core as C

D_AZT, D_ELT, D_AZY, D_ELY = 1.0, 0.5, 1.0, 1.0
ELY_LO = 15.0


@njit(parallel=True, cache=True)
def _build(azT, elT, azY, elY, p, hw, ht, off, min_el):
    out = np.zeros((len(azT), len(elT), len(azY), len(elY)), dtype=np.uint8)
    for i in prange(len(azT)):
        A = np.empty((3, 3))
        B = np.empty((3, 3))
        for j in range(len(elT)):
            for k in range(len(azY)):
                for m in range(len(elY)):
                    if C.clash_any4(azT[i], elT[j], azY[k], elY[m], p, hw, ht, off, min_el, A, B):
                        out[i, j, k, m] = 1
    return out


def _dilate(a, axis, wrap):
    """OR with the two neighbours along one axis."""
    if wrap:
        return a | np.roll(a, 1, axis=axis) | np.roll(a, -1, axis=axis)
    out = a.copy()
    sl = [slice(None)] * a.ndim
    s1, s2 = list(sl), list(sl)
    s1[axis], s2[axis] = slice(1, None), slice(None, -1)
    out[tuple(s1)] |= a[tuple(s2)]
    out[tuple(s2)] |= a[tuple(s1)]
    return out


class SafeMap:
    def __init__(self, geom: C.Geometry, elT_lo: float = 60.0, dilate: bool = True):
        self.geom = geom
        self.elT_lo = float(elT_lo)
        self.azT = np.arange(-1.0, 90.0 + 1e-9, D_AZT)                 # padded by one cell each side
        self.elT = np.arange(self.elT_lo, 90.0 + 1e-9, D_ELT)
        self.azY = np.arange(0.0, 360.0, D_AZY)
        self.elY = np.arange(ELY_LO, 90.0 + 1e-9, D_ELY)
        raw = _build(self.azT, self.elT, self.azY, self.elY, *geom.args())
        self.raw = raw[1:-1].copy()                                    # azT 0..89, exact (no margin)
        if dilate:
            u = _dilate(raw, 0, False)                # tracker azimuth  +-1 deg
            u = _dilate(_dilate(u, 1, False), 1, False)   # tracker elevation +-1 deg (two 0.5 deg cells)
            u = _dilate(u, 2, True)                   # yielder azimuth  +-1 deg
            u = _dilate(u, 3, False)                  # yielder elevation +-1 deg
            self.unsafe = np.ascontiguousarray(u[1:-1])
        else:
            self.unsafe = self.raw
        self.azT = self.azT[1:-1]


@njit(cache=True)
def lookup(unsafe, elT_lo, azT, elT, azY, elY):
    """Nearest-cell lookup with the 90-deg periodicity. Angles in degrees, azimuths arbitrary.
    Returns 1 (unsafe), 0 (safe) or 2 (outside the mapped ranges)."""
    a = azT % 360.0
    k = int(np.floor(a / 90.0))
    iT = int(np.round((a - 90.0 * k) / D_AZT))
    if iT >= unsafe.shape[0]:
        iT = 0
        k += 1
    jT = int(np.round((elT - elT_lo) / D_ELT))
    if jT < 0 or jT >= unsafe.shape[1]:
        return 2
    iY = int(np.round(((azY - 90.0 * k) % 360.0) / D_AZY)) % unsafe.shape[2]
    jY = int(np.round((elY - ELY_LO) / D_ELY))
    if jY < 0 or jY >= unsafe.shape[3]:
        return 2
    return unsafe[iT, jT, iY, jY]
