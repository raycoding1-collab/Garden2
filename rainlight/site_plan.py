"""Rainlight - master plan. Polar layout around the Calyx (origin). Angles in radians, CCW from +X (east)."""
import numpy as np
from .core import *

D = np.radians
LEVELS = [6.0, 11.2, 16.4, 21.6, 26.6]
FALL_PHI = D(150)
TERR = (D(-24), D(214))          # planted terraces sweep the northern arc, the glass facade closes the south


def R(phi):
    """Building perimeter."""
    return 33.0 * (1 + 0.16 * np.cos(phi - D(195)) + 0.09 * np.cos(2 * phi) + 0.025 * np.cos(3 * phi + 0.8))


def Zr(phi):
    """Height of the roof edge beam."""
    return 32.6 + 1.7 * np.cos(phi - D(100)) + 0.9 * np.cos(2 * phi + 0.4)


def depth(l, phi):
    """Terrace depth at level l (0..4): every storey drifts out of phase so the edges flow like strata."""
    env = smoothstep(TERR[0], TERR[0] + D(30), phi) * smoothstep(TERR[1], TERR[1] - D(26), phi)
    base = [9.6, 8.5, 7.6, 6.9, 6.2][l]
    return env * (base + 1.7 * np.sin(2.0 * phi + 0.95 * l + 0.4) + 0.8 * np.sin(4.3 * phi + 1.7 * l))


def edge(l, phi):
    return R(phi) - depth(l, phi)


def pol(r, phi, z=None):
    r, phi = np.broadcast_arrays(np.asarray(r, float), np.asarray(phi, float))
    if z is None:
        return np.stack([r * np.cos(phi), r * np.sin(phi)], -1)
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.broadcast_to(np.asarray(z, float), r.shape)], -1)


# ------------------------------------------------------------- the Calyx: one surface from roof edge to lagoon
_K = np.array([(4.1, -0.4), (3.0, 3.5), (2.45, 8.0), (2.3, 13.0), (2.7, 18.5), (4.2, 24.0), (7.4, 29.4), (12.4, 34.2),
               (18.6, 37.4), (25.6, 37.4), (33.0, 32.6)])
_MER = catmull(_K, 600)
_ds = np.r_[0, np.linalg.norm(np.diff(_MER, axis=0), axis=1)]
_W = np.cumsum(_ds / _MER[:, 0])        # conformal coordinate: equal steps give self-similar diamonds
WMAX = _W[-1]


def w_at_z(z):
    k = np.argmax(_MER[:, 1])
    return np.interp(z, _MER[:k, 1], _W[:k])


def w_at_r(r):
    k = np.argmin(_MER[:, 0])
    return np.interp(r, _MER[k:, 0], _W[k:])


def shell(w, phi):
    """Point on the calyx / roof surface."""
    r = np.interp(w, _W, _MER[:, 0])
    z = np.interp(w, _W, _MER[:, 1])
    b = smoothstep(3.5, 33.0, r)
    return pol(r * (1 + b * (R(phi) / 33.0 - 1)), phi, z + b * (Zr(phi) - 32.6))


def shell_normal(w, phi, e=1e-3):
    a = shell(w + e, phi) - shell(w - e, phi)
    b = shell(w, phi + e) - shell(w, phi - e)
    return nrm(np.cross(b, a))      # points up / outward


def roof_z(x, y):
    """Roof height above a plan position (outside the trunk)."""
    r0, phi = np.hypot(x, y), np.arctan2(y, x)
    w = np.linspace(w_at_z(20.0), WMAX, 400)
    P = shell(w, np.full_like(w, phi))
    return np.interp(r0, np.hypot(P[:, 0], P[:, 1]), P[:, 2])


# ------------------------------------------------------------- lagoon + paths
LAGOON = catmull([(8.2, -2.5), (8.6, 4.0), (3.5, 8.8), (-5.5, 9.6), (-12.5, 13.0), (-19.0, 19.0), (-27.0, 17.5), (-29.5, 10.0), (-25.5, 3.0),
                  (-19.0, -2.5), (-15.0, -9.5), (-7.5, -13.8), (0.5, -13.0), (5.8, -8.5)], 260, closed=True)
WATER_Z = -0.32

PROMENADE = catmull([(6.0, -29.0), (1.0, -21.5), (-9.0, -18.6), (-18.5, -13.6), (-23.0, -6.0), (-29.6, -1.2), (-36.0, 1.5)], 200)
EAST_WALK = catmull([(1.0, -21.5), (8.5, -16.0), (12.2, -7.0), (13.2, 2.5), (9.5, 11.0), (1.5, 14.5), (-5.0, 16.2), (-9.5, 20.5)], 200)
DISCS = [(-4.2, -15.4, 1.75), (-6.2, -11.6, 1.95), (-9.4, -8.2, 1.55), (-9.0, -4.0, 2.25), (-11.8, 0.2, 1.6), (-10.6, 4.4, 1.9), (-7.2, 7.6, 1.5), (-5.4, 11.3, 2.0)]

# spiral skywalk: ground -> level 2, one and a fifth turns round the Calyx
_t = np.linspace(0, 1, 160)
_ph = D(-62) + _t * D(432)
_rr = 11.0 + 1.7 * np.cos(_ph - D(205)) + 2.2 * (1 - smoothstep(0, 0.22, _t))
_end = float(edge(1, _ph[-1] - TAU)) + 1.3
_rr = _rr + (_end - _rr[-1]) * smoothstep(0.68, 1.02, _t) / smoothstep(0.68, 1.02, 1.0)
_zz = LEVELS[1] * np.clip((_t - 0.02) / 0.93, 0, 1)
SKYWALK = resample(pol(_rr, _ph, _zz), 420)

PODS = [(16.2, D(63), LEVELS[2] + 0.1), (25.5, D(188), LEVELS[1] + 0.1), (15.6, D(112), LEVELS[3] - 0.2)]
SAUCERS = [(-8.5, 11.0, 17.0, 2.6), (-28.5, 0.5, 19.0, 2.1), (-3.5, 16.0, 23.5, 2.2), (-25.0, -6.5, 14.0, 2.0), (12.5, 8.5, 22.0, 2.2),
           (15.5, -4.0, 16.0, 1.9), (3.5, 14.0, 19.0, 1.7), (-20.5, -10.0, 23.0, 1.8)]


def wrap(phi):
    """Map to the terrace angle range (-90 deg .. 270 deg)."""
    return (np.asarray(phi) + np.pi / 2) % TAU - np.pi / 2


def ground_z(x, y):
    """Planted topography: level at paths and water edge, soft berms in between."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    q = np.stack([x, y], -1).reshape(-1, 2)
    d_l = poly_sdf(q, LAGOON)
    d_p = np.minimum(line_dist(q, PROMENADE), line_dist(q, EAST_WALK))
    n = fbm(np.c_[q * 0.13, np.full(len(q), 3.3)], 3)
    berm = smoothstep(1.7, 5.5, d_p) * smoothstep(0.4, 5.0, d_l)
    phi = wrap(np.arctan2(q[:, 1], q[:, 0]))
    r = np.hypot(q[:, 0], q[:, 1])
    berm = berm * smoothstep(0.0, 3.0, R(phi) - np.maximum(depth(0, phi), 0) + 0.6 - r)
    z = 0.02 + berm * (0.9 + 1.5 * n)
    bed = -0.32 - 1.0 * smoothstep(0.0, 2.6, -d_l)
    z = np.where(d_l < 0, np.minimum(bed, -0.45), z)
    return z.reshape(x.shape)
