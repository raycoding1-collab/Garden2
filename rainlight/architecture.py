"""Rainlight - architecture: calyx gridshell, terraces, facade, skywalk, pods, suspended gardens."""
import numpy as np
from .core import *
from .palette import MID
from .site_plan import *


# ================================================================= CALYX
KTW = 0.56          # twist: rib angle per unit of conformal length


def _rib(phi0, sgn, w0, w1, wid, dep, m, taper=0.0, n=None):
    n = n or max(int((w1 - w0) * 26), 24)
    w = np.linspace(w0, w1, n)
    ph = phi0 + sgn * KTW * w
    P = shell(w, ph)
    N = shell_normal(w, ph)
    t = nrm(np.gradient(P, axis=0))
    side = np.cross(t, N)
    r = np.hypot(P[:, 0], P[:, 1])
    g = 0.50 + 0.50 * smoothstep(3.0, 16.0, r)
    if taper:
        g = g * (0.25 + 0.75 * smoothstep(0, taper, w - w0))
    return sweep(P, rect(wid, dep), sides=side, m=m, scale=np.stack([g, g], -1))


def calyx():
    solid, glass = [], []
    T, S = MID["timber"], MID["steel"]
    n1 = 16
    w_top = WMAX
    for i in range(n1):
        for s in (-1, 1):
            solid.append(_rib(TAU * i / n1, s, 0, w_top, 0.27, 0.66, T))

    def crossings(phi_off, w_min):
        """first node after w_min where a bisecting rib meets a rib of the opposite family"""
        # +rib: a + k w ; -rib: b - k w ; b in multiples of 2pi/n  -> w = (b - a) / 2k
        step = (TAU / n1) / (2 * KTW)
        base = (TAU / n1) * phi_off / (2 * KTW)
        return base % step + step * np.ceil((w_min - base % step) / step)

    w2 = crossings(0.5, w_at_r(5.5))
    w3 = crossings(0.25, w_at_r(14.0))
    for i in range(n1):
        for s in (-1, 1):
            solid.append(_rib(TAU * (i + 0.5) / n1, s, w2, w_top, 0.17, 0.42, T, 0.5))
            for o in (0.25, 0.75):
                solid.append(_rib(TAU * (i + o) / n1, s, crossings(o, w_at_r(14.0)), w_top, 0.10, 0.26, MID["white"], 0.3))
    # hoops through the fine nodes, and glazing triangulated on the same lattice
    n3 = n1 * 4
    dw = (TAU / n3) / (2 * KTW)
    j0 = int(np.ceil(w_at_z(23.0) / dw))
    j1 = int(np.floor(WMAX / dw))
    rows = np.arange(j0, j1 + 1) * dw
    rows[-1] = WMAX
    off = lambda w, ph, d: shell(w, ph) + shell_normal(w, ph) * d
    V = []
    for k, w in enumerate(rows):
        ph = (np.arange(n3) + ((j0 + k) % 2) * 0.5) * TAU / n3
        d = 0.10 + 0.26 * smoothstep(3.0, 16.0, np.hypot(*shell(np.array([w]), np.array([0.0]))[0, :2]))
        V.append(off(np.full(n3, w), ph, d))
        if w > w_at_r(14.0) and k % 2 == 0:
            a = np.linspace(0, TAU, 260, endpoint=False)
            solid.append(tube(shell(np.full(260, w), a), 0.045, 6, closed=True, m=S))
    f = []
    for k in range(len(rows) - 1):
        i = np.arange(n3)
        a, b = k * n3, (k + 1) * n3
        if (j0 + k) % 2 == 0:
            f += [np.stack([a + i, a + (i + 1) % n3, b + i], -1), np.stack([a + (i + 1) % n3, b + (i + 1) % n3, b + i], -1)]
        else:
            f += [np.stack([a + i, b + (i + 1) % n3, b + i], -1), np.stack([a + i, a + (i + 1) % n3, b + (i + 1) % n3], -1)]
    f = np.concatenate(f)
    V = np.concatenate(V)
    glass.append(Mesh(V[f].reshape(-1, 3), np.arange(len(f) * 3).reshape(-1, 3), m=MID["glass_roof"], smooth=False))
    # edge beam, collar and foot ring
    a = np.linspace(0, TAU, 360, endpoint=False)
    e = np.linspace(0, TAU, 20, endpoint=False)
    prof = np.stack([0.62 * np.cos(e), 0.80 * np.sin(e)], -1)
    solid.append(sweep(pol(R(a), a, Zr(a) - 0.1), prof, closed=True, m=MID["white"], smooth=True))
    solid.append(revolve([(4.75, -1.2), (4.75, 0.12), (4.62, 0.24), (4.40, 0.26), (4.25, 0.18), (4.22, 0.0)], 96, MID["white"]))
    solid.append(revolve([(3.45, 0.0), (3.40, 0.35), (3.15, 0.5), (2.9, 0.42), (2.8, -0.6)], 96, MID["white"]))
    solid.append(tube(pol(np.full(160, 2.10), np.linspace(0, TAU, 160, endpoint=False), 22.8), 0.10, 10, closed=True, m=MID["bronze"]))
    led = [tube(pol(np.full(160, 4.80), np.linspace(0, TAU, 160, endpoint=False), -0.16), 0.022, 6, closed=True, m=MID["led_pool"]),
           tube(pol(np.full(160, 1.98), np.linspace(0, TAU, 160, endpoint=False), 22.68), 0.022, 6, closed=True, m=MID["led_warm"])]
    return merge(solid), merge(glass), merge(led)


# ================================================================= TERRACES
FASCIA = catmull([(1.00, -0.64), (0.30, -0.67), (-0.14, -0.60), (-0.38, -0.28), (-0.43, 0.10), (-0.40, 0.42), (-0.30, 0.62), (-0.16, 0.655),
                  (-0.05, 0.60), (-0.03, 0.36)], 34)


def _arc(l, step=0.6, lo=None, hi=None):
    a = np.arange(TERR[0] if lo is None else lo, TERR[1] if hi is None else hi, D(step))
    return a[depth(l, a) > 0.25]


def _radial_sheet(a, r0, r1, z, m, flip=False, nr=2, uvm=1.0):
    t = np.linspace(0, 1, nr)
    P = np.stack([pol(r0 + (r1 - r0) * k, a, z) for k in t], 1)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, 0], axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(L[:, None], np.hypot(P[..., 0], P[..., 1])), -1)
    return grid(P, uv=uv, m=m, flip=flip)


def living_wall(storey, phi):
    """True where the gallery wall is planted rather than glazed."""
    phi = np.asarray(phi, float)
    f = fbm(np.stack([phi * 2.6, np.full(phi.shape, storey * 5.3), np.zeros(phi.shape)], -1), 2)
    return (f > -0.06) & (np.abs(phi - FALL_PHI) > D(12))


def terraces():
    solid, glass, led = [], [], []
    fascia = FASCIA if LOD["seg"] >= 1 else resample(FASCIA, 13)
    dstep = 0.6 if LOD["seg"] >= 1 else 1.2
    for l, z in enumerate(LEVELS):
        a = _arc(l, dstep)
        r = edge(l, a)
        path = pol(r, a, z)
        solid.append(sweep(path, fascia, closed_prof=False, m=MID["white"], smooth=True))
        led.append(sweep(path, rect(0.035, 0.030) + np.array([-0.345, -0.385]), m=MID["led_line"], cap=False))
        led.append(sweep(path, rect(0.05, 0.02) + np.array([0.62, -0.665]), m=MID["led_warm"], cap=False))
        a = a[depth(l, a) > 2.4]
        r, Ra = edge(l, a), R(a)
        path = pol(r, a, z)
        solid.append(_radial_sheet(a, r - 0.05, r + 1.10, z + 0.47, MID["soil"], nr=4))
        solid.append(sweep(path, rect(0.09, 0.56, 0.0) + np.array([1.12, 0]), m=MID["white"]))
        solid.append(_radial_sheet(a, r + 1.05, Ra, z + 0.0, MID["terrazzo"], nr=5))
        solid.append(_radial_sheet(a, r + 0.9, Ra, z - 0.60, MID["ceiling"], flip=True))
        # balustrade
        g = pol(r + 1.24, a, z)
        glass.append(grid(np.stack([g + [0, 0, 0.04], g + [0, 0, 1.10]], 1), m=MID["glass_rail"]))
        solid.append(tube(pol(r + 1.24, a, z + 1.13), 0.026, 8, m=MID["bronze"]))
        # timber battens under the slab
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        q = np.interp(np.arange(0.3, L[-1], 0.42), L, a)
        r0, r1 = edge(l, q) + 0.72, R(q) - 0.2
        mid = pol((r0 + r1) / 2, q, z - 0.70)
        ln = (r1 - r0)
        b = box(0.075, 1, 0.13, m=MID["timber"])
        b.uv = b.uv * np.array([0.2, 4.0], np.float32)
        solid.append(stamp(b, basis(pol(np.ones_like(q), q, 0), (0, 0, 1.0)), mid, np.stack([np.ones_like(ln), ln, np.ones_like(ln)], -1)))
        # slender timber columns down to the floor below
        zb = 0.0 if l == 0 else LEVELS[l - 1]
        q = np.interp(np.arange(3.5, L[-1] - 2, 7.6), L, a)
        q = q[(np.abs(q - FALL_PHI) > D(17))]
        if l:
            q = q[depth(l - 1, q) > 3.6]
        rc = np.maximum(edge(l, q), edge(l - 1, q) if l else 0) + 2.3
        zz = np.linspace(0, 1, 14)
        prof = 0.115 + 0.075 * (2 * zz - 1) ** 2
        c = tube(np.c_[zz * 0, zz * 0, zz], prof, 16, cap=False, m=MID["timber"])
        c.uv = c.uv * np.array([1.0, 4.0], np.float32)
        h = (z - 0.62) - zb
        solid.append(stamp(c, rotz(q), pol(rc, q, zb), np.stack([np.ones_like(q), np.ones_like(q), np.full_like(q, h)], -1)))
    # inhabited gallery wall behind the terraces
    a = np.arange(TERR[0] + D(4), TERR[1] - D(3), D(0.6))
    for i, zb in enumerate([0.0] + LEVELS):
        zt = (LEVELS[i] - 0.6) if i < 5 else None
        top = np.full(len(a), zt) if zt else Zr(a) - 0.6
        b, t = pol(R(a) - 0.12, a, zb), pol(R(a) - 0.12, a, top)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(b, axis=0), axis=1))]
        uv = np.stack([np.stack([L, 0 * L], -1), np.stack([L, top - zb], -1)], 1)
        solid.append(grid(np.stack([b, t], 1), uv=uv, m=MID["glow_wall"], flip=False))
        q = np.interp(np.arange(0.5, L[-1], 1.6), L, a)
        hh = (np.full(len(q), zt) if zt else Zr(q) - 0.6) - zb
        fin = box(0.10, 0.42, 1, (0, 0, 0.5), m=MID["timber_dark"])
        solid.append(stamp(fin, basis(pol(np.ones_like(q), q, 0), (0, 0, 1.0)), pol(R(q) - 0.34, q, zb), np.stack([np.ones_like(q), np.ones_like(q), hh], -1)))
        solid.append(sweep(b + [0, 0, 0.0], rect(0.5, 0.16, 0) + np.array([-0.2, 0]), m=MID["bronze"]))
        g = living_wall(i, a)
        k = np.where(g[:-1] & g[1:])[0]
        if len(k):
            pb, pt = pol(R(a) - 0.22, a, zb), pol(R(a) - 0.22, a, top)
            Q = np.stack([pb[k], pb[k + 1], pt[k + 1], pt[k]], 1)
            solid.append(Mesh(Q.reshape(-1, 3), np.arange(len(k) * 4).reshape(-1, 4), m=MID["moss"], c=(0.75, 0.9, 0.8)))
    # ground gallery floor
    a = np.arange(TERR[0], TERR[1], D(0.6))
    a = a[depth(0, a) > 0.6]
    solid.append(_radial_sheet(a, edge(0, a) + 0.4, R(a), 0.03, MID["paver"], nr=4))
    solid.append(sweep(pol(edge(0, a) + 0.4, a, 0), rect(0.22, 0.30, -0.08), m=MID["coping"]))
    return merge(solid), merge(glass), merge(led)


# ================================================================= FACADE (south)
def facade():
    solid, glass = [], []
    a = np.arange(TERR[1] - D(16), TERR[0] + TAU + D(18), D(0.5))
    P = pol(R(a), a, 0)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = np.interp(np.arange(0, L[-1], 2.35), L, a)
    for ph in q:
        z = np.linspace(0, Zr(ph) - 0.4, 16)
        base = pol(np.full(16, R(ph) - 0.30), np.full(16, ph), z)
        # each fin twists a little as it climbs, echoing the calyx
        tw = 0.55 * (z / z[-1]) ** 1.5 * (1 if int(round((ph - q[0]) * 100)) % 2 else 1)
        rad = pol(np.ones(16), ph + tw, 0.0)
        tan = np.cross(np.array([0, 0, 1.0]), rad)
        solid.append(sweep(base, rect(0.10, 0.62), sides=tan, m=MID["timber"]))
    for z in np.arange(4.2, 34, 4.2):
        k = a[Zr(a) - 0.8 > z]
        if len(k) > 4:
            solid.append(sweep(pol(R(k), k, z), rect(0.10, 0.10), m=MID["steel"]))
    b, t = pol(R(a) + 0.05, a, 0), pol(R(a) + 0.05, a, Zr(a) - 0.3)
    glass.append(grid(np.stack([b, t], 1), m=MID["glass_roof"], smooth=False))
    solid.append(sweep(P, rect(0.6, 0.5, -0.1), m=MID["coping"]))
    # outer skin of the planted half: a dark backing wall behind flowing horizontal blades
    b2 = np.arange(TERR[0] + D(3), TERR[1] - D(2), D(0.8))
    solid.append(grid(np.stack([pol(R(b2) + 0.06, b2, -0.2), pol(R(b2) + 0.06, b2, Zr(b2) - 0.4)], 1), m=MID["ceiling"], flip=True))
    for i, z in enumerate(np.arange(0.6, 32.5, 1.25)):
        k = b2[Zr(b2) - 1.0 > z]
        off = 0.55 + 0.42 * np.sin(3 * k + 0.33 * i) * np.sin(0.21 * i + 1.3 * k)
        solid.append(sweep(pol(R(k) + off, k, z), rect(0.62, 0.13), m=MID["white"]))
        led_z = i % 6 == 3
        if led_z:
            solid.append(sweep(pol(R(k) + off + 0.29, k, z - 0.08), rect(0.03, 0.025), m=MID["led_line"], cap=False))
    # entrance portal at the head of the promenade
    ph = np.arctan2(-29.0, 6.0) + TAU
    for s in (-1, 1):
        c = pol(R(ph) - 0.2, ph + s * 0.075, 0)
        solid.append(box(0.35, 1.6, 4.4, (0, 0, 2.2), MID["bronze"]).moved(c, rotz(np.array(ph - np.pi / 2 + np.pi / 2))))
    solid.append(box(1.6, 5.4, 0.35, (0, 0, 4.5), MID["bronze"]).moved(pol(R(ph) - 0.2, ph, 0), rotz(np.array(ph))))
    return merge(solid), merge(glass)


# ================================================================= SKYWALK
def skywalk():
    solid, glass, led = [], [], []
    p = SKYWALK
    hull = catmull([(-1.42, 0.10), (-1.47, 0.0), (-1.36, -0.13), (-0.85, -0.33), (0.0, -0.46), (0.85, -0.33), (1.36, -0.13), (1.47, 0.0), (1.42, 0.10)], 40 if LOD["seg"] >= 1 else 15)
    solid.append(sweep(p, hull, closed_prof=False, m=MID["white"], smooth=True))
    n = len(p)
    solid.append(sweep(p, np.array([(-1.42, 0.10), (1.42, 0.10)])[::-1], closed_prof=False, m=MID["deck"], smooth=True))
    t, s, u = path_frames(p)
    for sg in (-1, 1):
        e = p + s * sg * 1.34
        glass.append(grid(np.stack([e + [0, 0, 0.12], e + [0, 0, 1.16]], 1), m=MID["glass_rail"], smooth=False))
        solid.append(tube(e + [0, 0, 1.19], 0.027, 8, m=MID["bronze"]))
        led.append(tube(p + s * sg * 1.40 + u * -0.135, 0.017, 6, m=MID["led_line"]))
        led.append(tube(p + s * sg * 1.24 + u * 0.125, 0.012, 5, m=MID["led_warm"]))
    # transverse timber ribs under the hull
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    under = hull[(np.abs(hull[:, 0]) < 1.30) & (hull[:, 1] < -0.12)]
    for d in np.arange(0.6, L[-1] - 0.4, 0.62):
        i = min(int(np.searchsorted(L, d)), n - 1)
        q = p[i] + s[i] * under[:, :1] * 0.985 + u[i] * (under[:, 1:] - 0.022)
        solid.append(sweep(q, rect(0.075, 0.07), sides=np.repeat(t[i][None], len(q), 0), m=MID["timber"], cap=False))
    # hangers to the roof
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    for d in np.arange(9, L[-1] - 6, 5.6):
        i = int(np.searchsorted(L, d))
        q = p[i] + s[i] * 1.44 * (1 if (s[i, :2] @ p[i, :2]) > 0 else -1)
        solid.append(tube(np.array([q, [q[0], q[1], roof_z(q[0], q[1]) - 0.2]]), 0.0095, 5, cap=False, m=MID["steel"]))
    return merge(solid), merge(glass), merge(led)


# ================================================================= SEED PODS
def pods():
    solid, glass, led = [], [], []
    for k, (r, ph, z) in enumerate(PODS):
        c = pol(r, ph, z)
        a0, h = 2.35, 5.3
        prof = lambda v: a0 * np.sin(np.pi * np.clip(0.10 + 0.84 * v, 0, 1)) ** 0.62 * (1.06 - 0.35 * v)
        ribs = 22
        face = ph                      # opening looks toward the terrace
        for s in (-1, 1):
            for i in range(ribs):
                v = np.linspace(0, 1, 60)
                an = TAU * i / ribs + s * 1.55 * v
                rr = prof(v)
                q = np.c_[rr * np.cos(an), rr * np.sin(an), v * h - 0.35]
                d = np.abs((an - face + np.pi) % TAU - np.pi)
                op = (d < 0.52) & (q[:, 2] < 2.55) & (q[:, 2] > 0.0)
                idx = np.where(~op)[0]
                for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
                    if len(seg) > 3:
                        rad = np.c_[np.cos(an[seg]), np.sin(an[seg]), 0 * seg]
                        tt = nrm(np.gradient(q[seg], axis=0))
                        solid.append(sweep(q[seg] + c, rect(0.055, 0.13), sides=np.cross(tt, rad), m=MID["timber"]))
        solid.append(revolve([(0.0, -0.36), (1.2, -0.34), (1.9, -0.16), (2.12, 0.0), (0, 0.0)], 48, MID["timber_dark"], smooth=False).moved(c))
        solid.append(revolve([(1.75, 0.0), (1.75, 0.42), (1.30, 0.42), (1.30, 0.0)], 48, MID["cloth"], (0.42, 0.36, 0.28), smooth=False).moved(c))
        led.append(tube(pol(np.full(64, 1.28), np.linspace(0, TAU, 64, endpoint=False), 0.06) + c, 0.02, 6, closed=True, m=MID["led_warm"]))
        led.append(ellipsoid(0.24, 0.24, 0.30, 20, 12, MID["lamp"]).moved(c + [0, 0, 3.2]))
        solid.append(tube(np.array([c + [0, 0, 3.5], c + [0, 0, h - 0.4]]), 0.01, 5, m=MID["bronze"]))
        solid.append(revolve([(0.0, 0.25), (0.34, 0.18), (0.52, 0.0), (0.50, -0.10)], 32, MID["bronze"]).moved(c + [0, 0, h - 0.42]))
        top = roof_z(c[0], c[1])
        for s in (-1, 0, 1):
            q = c + [0.3 * np.cos(s * 2.1), 0.3 * np.sin(s * 2.1), h - 0.4]
            solid.append(tube(np.array([q, [c[0] + 1.2 * np.cos(s * 2.1), c[1] + 1.2 * np.sin(s * 2.1), top - 0.2]]), 0.014, 5, cap=False, m=MID["steel"]))
        # link bridge to the terrace
        lev = int(np.argmin(np.abs(np.array(LEVELS) - z)))
        e = edge(lev, np.array(ph)) + 1.5
        path = pol(np.linspace(r + 1.9, e, 10), np.full(10, ph), np.linspace(z + 0.0, LEVELS[lev] + 0.55 * 0 + 0.02, 10))
        path[:, 2] += 0.62 * np.sin(np.linspace(0, np.pi, 10)) ** 1.0
        solid.append(sweep(path, np.array([(-0.8, 0.0), (-0.7, -0.14), (0.7, -0.14), (0.8, 0.0)]), m=MID["white"]))
        solid.append(sweep(path + [0, 0, 0.012], np.array([(0.8, 0.0), (-0.8, 0.0)]), closed_prof=False, m=MID["deck"], smooth=True))
        sd = np.array([-np.sin(ph), np.cos(ph), 0])
        for s in (-1, 1):
            q = path + sd * s * 0.74
            glass.append(grid(np.stack([q + [0, 0, 0.02], q + [0, 0, 1.08]], 1), m=MID["glass_rail"]))
            solid.append(tube(q + [0, 0, 1.10], 0.022, 8, m=MID["bronze"]))
            led.append(tube(path + sd * s * 0.80 + [0, 0, -0.03], 0.012, 5, m=MID["led_line"]))
    return merge(solid), merge(glass), merge(led)


# ================================================================= SUSPENDED GARDENS + RAIN CHANDELIER
def saucers():
    solid, led = [], []
    for k, (x, y, z, r) in enumerate(SAUCERS):
        prof = catmull([(0.0, -0.80), (0.35 * r, -0.72), (0.78 * r, -0.36), (0.985 * r, -0.02), (1.0 * r, 0.10), (0.965 * r, 0.16), (0.93 * r, 0.10), (0.92 * r, -0.05)], 30)
        solid.append(revolve(prof, 72, MID["white"]).moved((x, y, z)))
        solid.append(revolve([(0, 0.16), (0.5 * r, 0.10), (0.93 * r, 0.0)], 48, MID["moss"]).moved((x, y, z)))
        led.append(tube(pol(np.full(96, 0.80 * r), np.linspace(0, TAU, 96, endpoint=False), -0.375) + [x, y, z], 0.022, 6, closed=True, m=MID["led_line"]))
        top = roof_z(x, y) - 0.2
        for i in range(3):
            a = TAU * i / 3 + k
            solid.append(tube(np.array([[x + 0.95 * r * np.cos(a), y + 0.95 * r * np.sin(a), z + 0.1], [x + 0.25 * r * np.cos(a), y + 0.25 * r * np.sin(a), top]]), 0.010, 5, cap=False, m=MID["steel"]))
    return merge(solid), merge(led)


def rain_chandelier(n=1050):
    """Suspended glass droplets tracing the vortex of the roof - position list for instancing."""
    rng = np.random.default_rng(77)
    arms = 5
    t = rng.uniform(0, 1, n) ** 0.85
    arm = rng.integers(0, arms, n)
    ph = TAU * arm / arms + t * 3.6 + rng.normal(0, 0.10, n)
    r = 3.6 + 10.5 * t ** 1.25 + rng.normal(0, 0.28, n)
    z = 17.5 + 13.5 * t ** 0.62 + rng.normal(0, 0.35, n)
    P = pol(r, ph, z)
    top = np.array([roof_z(p[0], p[1]) for p in P])
    ok = top - P[:, 2] > 0.8
    P, top = P[ok], top[ok]
    s = rng.uniform(0.6, 1.35, len(P))
    pr = catmull([(0.0, -0.075), (0.045, -0.062), (0.062, -0.025), (0.045, 0.03), (0.018, 0.085), (0.004, 0.13)], 18)
    drop = revolve(pr, 18, MID["glass_drop"])
    a = np.linspace(0, TAU, 3, endpoint=False)
    w = []
    for p, h in zip(P, top):
        w.append(np.stack([np.stack([p[0] + 0.0016 * np.cos(a), p[1] + 0.0016 * np.sin(a), np.full(3, zz)], -1) for zz in (p[2] + 0.1, h)], 0))
    wires = merge([grid(q, close_v=True, m=MID["steel"]) for q in w])
    return drop, P, s, wires


# ================================================================= GROUND WORKS
def paths():
    solid, led = [], []
    for ln, w, m in ((PROMENADE, 3.4, "terrazzo"), (EAST_WALK, 2.8, "terrazzo")):
        p = np.c_[ln, np.full(len(ln), 0.0)]
        solid.append(sweep(p, np.array([(w / 2, 0.075), (-w / 2, 0.075)]), closed_prof=False, m=MID[m], smooth=True))
        for s in (-1, 1):
            t, sd, _ = path_frames(p)
            q = p + sd * s * (w / 2 + 0.05)
            solid.append(sweep(q, rect(0.10, 0.34, -0.2), m=MID["bronze"]))
            led.append(sweep(p + sd * s * (w / 2 - 0.10), rect(0.02, 0.006, 0.075), m=MID["led_warm"], cap=False))
    for x, y, r in DISCS:
        pr = [(0, 0.10), (r - 0.05, 0.10), (r, 0.05), (r, -0.03), (r - 0.10, -0.12), (r - 0.55, -0.17), (0, -0.17)]
        solid.append(revolve(pr, 80, MID["terrazzo"], smooth=False).moved((x, y, 0.02)))
        solid.append(tube(np.array([[x, y, -1.6], [x, y, -0.1]]), 0.45, 20, m=MID["rock"]))
        led.append(tube(pol(np.full(96, r - 0.24), np.linspace(0, TAU, 96, endpoint=False), -0.145) + [x, y, 0], 0.02, 6, closed=True, m=MID["led_line"]))
    # lagoon coping
    L = np.c_[LAGOON, np.zeros(len(LAGOON))]
    pr = catmull([(-0.22, -0.9), (-0.24, -0.1), (-0.20, 0.10), (-0.08, 0.16), (0.10, 0.15), (0.20, 0.08), (0.22, -0.2)], 18)
    solid.append(sweep(L, pr, closed=True, closed_prof=False, m=MID["coping"], smooth=True))
    t, sd, _ = path_frames(L, closed=True)
    sg = -1 if poly_sdf((L[:1, :2] + sd[:1, :2] * 0.2), LAGOON)[0] > 0 else 1
    led.append(tube(L + sd * sg * 0.265 + [0, 0, -0.20], 0.016, 6, closed=True, m=MID["led_pool"]))
    # sculpted benches along the promenade
    for c, t0 in ((PROMENADE, 74), (PROMENADE, 122), (EAST_WALK, 92), (EAST_WALK, 52)):
        q = c[t0:t0 + 16]
        q3 = np.c_[q, np.zeros(len(q))]
        t, sd, _ = path_frames(q3)
        s = 1 if poly_sdf(q[8:9] + sd[8:9, :2], LAGOON)[0] > poly_sdf(q[8:9], LAGOON)[0] else -1
        b = q3 + sd * s * 1.95
        k = np.linspace(0, 1, len(b))
        sc = np.stack([np.sin(np.pi * np.clip(k, 0.03, 0.97)) ** 0.25] * 2, -1)
        solid.append(sweep(b, catmull([(-0.30, 0.02), (-0.34, 0.25), (-0.27, 0.44), (0.0, 0.47), (0.27, 0.44), (0.34, 0.25), (0.30, 0.02)], 24), closed_prof=False, m=MID["white"], smooth=True, scale=sc))
        solid.append(sweep(b[1:-1] + [0, 0, 0.476], rect(0.50, 0.03, 0), m=MID["timber"]))
        led.append(tube(b[1:-1] + sd[1:-1] * -s * 0.30 + [0, 0, 0.09], 0.012, 5, m=MID["led_warm"]))
    return merge(solid), merge(led)


ENTRY = float(np.arctan2(-29.0, 6.0) + TAU)
POOL = (D(200), D(346))


def exterior():
    """Reflecting pool, causeway, plaza and a hazy skyline outside the glass."""
    rng = np.random.default_rng(5)
    a = np.linspace(0, TAU, 361)
    rows = [pol(R(a) + 0.3, a, -0.14), pol(R(a) + 5.0, a, -0.14)]
    out = [grid(np.stack(rows, 1), m=MID["paver"])]
    r_out = np.where((a > POOL[0]) & (a < POOL[1]), 31.0, 5.0)
    out.append(grid(np.stack([pol(R(a) + r_out, a, -0.16), pol(np.full(361, 110.0), a, -0.3), pol(np.full(361, 420.0), a, -0.8), pol(np.full(361, 2400.0), a, -4.0)], 1), m=MID["ground_ext"]))
    b = np.linspace(*POOL, 240)
    out.append(grid(np.stack([pol(R(b) + 5.0, b, -0.62), pol(R(b) + 31.0, b, -0.62)], 1), m=MID["soil"]))
    out.append(grid(np.stack([pol(R(b) + 4.9, b, -0.24), pol(R(b) + 31.1, b, -0.24)], 1), m=MID["water"]))
    ring = np.concatenate([pol(R(b) + 5.0, b), pol(R(b[::-1]) + 31.0, b[::-1])])
    out.append(sweep(np.c_[ring, np.full(len(ring), 0.0)], rect(0.55, 0.62, -0.62) + np.array([0, 0.02]), closed=True, m=MID["coping"]))
    # causeway
    q = pol(np.linspace(float(R(ENTRY)) - 1.0, float(R(ENTRY)) + 60, 40), np.full(40, ENTRY), 0.0)
    out.append(sweep(q, np.array([(-2.6, 0.02), (-2.6, -0.30), (2.6, -0.30), (2.6, 0.02)]), m=MID["terrazzo"]))
    for s in (-1, 1):
        sd = np.array([-np.sin(ENTRY), np.cos(ENTRY), 0])
        out.append(sweep(q + sd * s * 2.66, rect(0.05, 0.03, -0.10), m=MID["led_line"]))
    for i in range(120):
        th = rng.uniform(0, TAU)
        d = rng.uniform(620, 1700)
        h = min(rng.gamma(2.4, 34) + 26, 260)
        w = rng.uniform(20, 40)
        n = rng.integers(1, 4)
        yaw = rotz(np.array(rng.uniform(0, 3)))
        z0 = 0.0
        for k in range(n):          # stepped towers
            hk = h / n * rng.uniform(0.8, 1.2)
            f = 1 - 0.20 * k
            out.append(box(w * f, w * f * 0.8, hk, (0, 0, z0 + hk / 2), MID["city"]).moved(pol(d, th, -3), yaw))
            z0 += hk
    return merge(out)
