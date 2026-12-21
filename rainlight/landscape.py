"""Rainlight - geology, water, terrain and visitors."""
import numpy as np
from .core import *
from .palette import MID
from .site_plan import *

# ledge steps of the cliff: (z_low, z_high, protrusion from the perimeter, half width in degrees)
STEPS = [(-1.6, 0.75, 17.6, 19.0), (0.75, 4.2, 15.6, 17.5), (4.2, 8.3, 14.6, 16.0), (8.3, 12.6, 12.6, 14.0), (12.6, 16.6, 11.8, 13.0), (16.6, 21.4, 10.9, 12.0), (21.4, 26.15, 10.2, 11.0)]


def cliff_front(phi, z, k):
    """Inner radius of the rock face for step k."""
    z0, z1, d, w = STEPS[k]
    u = (phi - FALL_PHI) / D(w)
    bell = np.clip(1 - np.abs(u) ** 3.2, 0, 1) ** 0.6
    cove = np.exp(-((phi - FALL_PHI) / D(5.0)) ** 2)
    dd = d * bell
    if k == 0:
        dd = dd - 4.6 * cove
    elif k == 1:
        dd = dd - 1.7 * cove
    return R(phi) - dd


def cliff(res=240, rows=1.0):
    rng = np.random.default_rng(12)
    out = []
    ledges = []         # (phi, r_front, z_top, step) samples for planting
    for k, (z0, z1, d, w) in enumerate(STEPS):
        z = z0
        while z < z1 - 0.05:
            th = min(rng.choice([0.28, 0.42, 0.6, 0.85, 1.2], p=[.2, .25, .25, .2, .1]) * rng.uniform(0.85, 1.15), z1 - z)
            if z1 - z - th < 0.22:
                th = z1 - z
            wj = D(w) * rng.uniform(0.93, 1.03)
            a = np.linspace(FALL_PHI - wj, FALL_PHI + wj, res)
            r = cliff_front(a, z, k) + rng.uniform(-0.12, 0.30)
            arcl = (a - a[0]) * 28
            kn = np.cumsum(rng.uniform(0.5, 2.2, 60))       # faceted joints
            jag = np.interp(arcl, kn, rng.uniform(-0.42, 0.42, 60)) + np.interp(arcl, np.cumsum(rng.uniform(0.2, 0.6, 180)), rng.uniform(-0.09, 0.09, 180))
            calm = 1 - 0.75 * np.exp(-((a - FALL_PHI) / D(4.5)) ** 2) * (k >= 5 or k == 2)
            r = r + jag * calm
            t = np.array([0.0, 0.06, 0.3, 0.6, 0.86, 0.97, 1.0])
            inset = np.array([0.22, 0.05, 0.0, 0.02, 0.0, 0.05, 0.16])
            if rows < 1:
                t, inset = t[[0, 1, 4, 6]], inset[[0, 1, 4, 6]]
            zz = z + t * th
            P = np.stack([pol(r + i, a, h) for i, h in zip(inset, zz)], 1)
            nn = fbm(P * np.array([1.1, 1.1, 2.4]), 4)
            P[..., :2] *= (1 + 0.007 * nn)[..., None]
            back = pol(R(a) - 0.6, a, z + th)
            mids = [P[:, -1] * (1 - q) + back * q for q in (0.06, 0.16, 0.32, 0.6, 1.0)]
            top = np.stack(mids, 1)
            top[:, :-1, 2] += 0.10 * fbm(top[:, :-1] * 0.9, 3) * 1.0
            Q = np.concatenate([P, top], 1)
            out.append(grid(Q, m=MID["rock"], flip=True))
            bot = np.stack([P[:, 0], pol(r + 2.2, a, z + 0.02)], 1)
            out.append(grid(bot, m=MID["rock"]))
            z += th
            if z > 0.3:
                ledges.append((a, r + 0.1, z, k, z >= z1 - 0.01))
    return merge(out), ledges


def boulder(seed, r=1.0):
    rng = np.random.default_rng(seed)
    e = ellipsoid(1, 1, 1, 40, 26, MID["rock"])
    v = nrm(e.v)
    planes = nrm(rng.normal(size=(15, 3)))
    off = rng.uniform(0.62, 0.95, 15)
    dist = (off[None] / np.clip(v @ planes.T, 1e-3, None)).min(1)
    rr = np.minimum(1.0, dist)
    rr = rr * (1 + 0.05 * fbm(v * 2.2 + seed, 4))
    e.v = (v * rr[:, None] * np.array([1.0, 0.8, 0.62]) * r).astype(np.float32)
    return e


# ================================================================= WATER
def fall(phi, width, r_lip, z_lip, z_land, v0=2.2, layers=4, seed=0, lead=1.4, spread=1.12, dens=1.0, q=1.0):
    """Ballistic sheets of water leaving a rock lip."""
    rng = np.random.default_rng(seed)
    out = []
    H = z_lip - z_land
    tt = np.sqrt(2 * H / 9.81)
    ns = max(int(width / 0.09 * q), 6)
    nt = max(int(H / 0.16 * q), 12)
    s = np.linspace(-0.5, 0.5, ns)
    rad, tan = pol(1.0, phi), np.array([-np.sin(phi), np.cos(phi)])
    for L in range(layers):
        v = v0 * rng.uniform(0.75, 1.15)
        up = np.linspace(lead, 0.05, 8)
        t = tt * np.linspace(0, 1, nt) ** 0.75
        r = np.r_[r_lip + up, r_lip - v * t]
        z = np.r_[z_lip + 0.05 + 0.02 * up, z_lip + 0.05 - 4.905 * t ** 2]
        dist = np.r_[np.zeros(8), np.cumsum(np.r_[0, np.hypot(np.diff(r[8:]), np.diff(z[8:]))])]
        fr = np.clip((z_lip - z) / H, 0, 1)
        wid = width * (1 + (spread - 1) * fr) * (1 - 0.06 * L)
        S, Q = np.meshgrid(s, fr)
        off = 0.09 * L + Q * 0.30 * L
        n1 = noise3(np.stack([S * width * 1.6 + L * 9, np.broadcast_to(dist[:, None] * 0.10, S.shape), np.full(S.shape, 1.7 + seed)], -1))
        n2 = noise3(np.stack([S * width * 5.0 + L * 5, np.broadcast_to(dist[:, None] * 0.35, S.shape), np.full(S.shape, 4.1 + seed)], -1))
        rr = r[:, None] + (n1 * 0.22 + n2 * 0.16) * (0.12 + Q) + off * (0.1 + Q) - 0.06 * L
        x = S * wid[:, None] + 0.10 * n2 * Q
        P = np.stack([rad[0] * rr + tan[0] * x, rad[1] * rr + tan[1] * x, np.broadcast_to(z[:, None], S.shape) + 0.02 * n2], -1)
        e = np.clip((0.5 - np.abs(S)) / 0.16, 0, 1)
        e = np.clip(e + 0.55 * n1, 0, 1) * smoothstep(0, 0.05, 0.5 - np.abs(S))
        den = dens * e * (1.0 - 0.34 * Q) * (0.72 + 0.28 * smoothstep(0, 0.03, Q))
        uv = np.stack([x + L * 7.3 + seed * 3.1, np.broadcast_to(dist[:, None], S.shape) * (1 - 0.35 * Q) + L * 11], -1)
        out.append(grid(P, uv=uv, m=MID["fall"], c=np.repeat(den[..., None], 3, -1)))
    land = pol(r_lip - v0 * tt, phi, z_land)
    return merge(out), land


def waterfalls(q=1.0, max_layers=9):
    out, impacts = [], []
    Rf = float(R(FALL_PHI))
    spec = [  # dphi(deg), width, step, target z, v0, layers
        (0.0, 6.6, 6, 8.42, 1.35, 6), (0.4, 9.0, 2, WATER_Z, 1.7, 5), (-6.6, 1.5, 6, 16.7, 1.0, 3), (6.9, 1.9, 5, 8.42, 1.1, 3), (-8.6, 1.7, 4, 4.3, 1.5, 3),
        (9.6, 1.5, 3, 4.3, 1.3, 3), (-10.2, 2.2, 1, WATER_Z, 1.4, 3), (10.8, 2.4, 1, WATER_Z, 1.4, 3), (-5.6, 1.4, 5, 8.42, 1.0, 3)]
    for i, (dp, w, k, zl, v, n) in enumerate(spec):
        ph = FALL_PHI + D(dp)
        r = float(cliff_front(np.array(ph), 0, k)) - 0.18
        m, land = fall(ph, w, r, STEPS[k][1], zl, v, min(n, max_layers), seed=i, q=q)
        out.append(m)
        impacts.append((land, w))
    # rain column inside the calyx
    for L in range(3):
        a = np.linspace(0, TAU, int(120 * q) + 1)
        z = np.linspace(22.6, -0.15, int(130 * q))
        A, Z = np.meshgrid(a, z)
        fr = (22.6 - Z) / 22.8
        n1 = noise3(np.stack([np.cos(A) * 2.2 + L * 5, np.sin(A) * 2.2, Z * 0.10], -1))
        r = 1.62 - 0.26 * L - 0.20 * fr + 0.10 * n1 * (0.3 + fr)
        P = np.stack([r * np.cos(A), r * np.sin(A), Z], -1)
        uv = np.stack([A * 1.5 + L * 5, (22.6 - Z) * (1 - 0.3 * fr) + L * 9], -1)
        out.append(grid(P, uv=uv, m=MID["fall"], c=np.clip(0.80 + 0.4 * n1, 0, 1)[..., None].repeat(3, -1) * 0.85))
    return merge(out), impacts


def lagoon(impacts, h=0.13):
    lo, hi = LAGOON.min(0) - 0.3, LAGOON.max(0) + 0.3
    x, y = np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h)
    X, Y = np.meshgrid(x, y, indexing="ij")
    q = np.stack([X, Y], -1).reshape(-1, 2)
    inside = (poly_sdf(q, LAGOON) < 0.14).reshape(X.shape)
    Z = np.zeros(X.shape)
    foam = np.zeros(X.shape)
    for (p, w) in impacts:
        if p[2] > 0.5:
            continue
        ph = np.arctan2(p[1], p[0])
        tan = np.array([-np.sin(ph), np.cos(ph)])
        dx, dy = X - p[0], Y - p[1]
        s = np.clip(dx * tan[0] + dy * tan[1], -w * 0.5, w * 0.5)
        d = np.hypot(dx - s * tan[0], dy - s * tan[1])
        warp = 0.35 * noise3(np.stack([X * 0.5, Y * 0.5, np.full(X.shape, w)], -1))
        Z += 0.045 * np.exp(-d / 5.5) * np.sin((d + warp) * 5.2) + 0.05 * np.exp(-d / 1.2) * noise3(np.stack([X * 2.4, Y * 2.4, np.full(X.shape, 2.0)], -1))
        foam = np.maximum(foam, np.exp(-(d / 1.9) ** 1.5))
    P = np.stack([X, Y, Z + WATER_Z], -1)
    g = grid(P, uv=np.stack([X, Y], -1), m=MID["water"])
    k = inside[:-1, :-1] & inside[1:, :-1] & inside[1:, 1:] & inside[:-1, 1:]
    k = k.reshape(-1)
    g.f, g.m, g.smooth = g.f[k], g.m[k], g.smooth[k]
    fm = grid(P + [0, 0, 0.012], m=MID["foam"], c=np.repeat(foam[..., None], 3, -1))
    kf = k & ((foam[:-1, :-1] > 0.04).reshape(-1))
    fm.f, fm.m, fm.smooth = fm.f[kf], fm.m[kf], fm.smooth[kf]
    pool = revolve([(2.85, -0.12), (0.0, -0.12)], 64, MID["water"])
    return merge([_compact(g), pool]), _compact(fm)


def _compact(m):
    u = np.unique(m.f[m.f >= 0])
    mp = np.full(len(m.v) + 1, -1)
    mp[u] = np.arange(len(u))
    return Mesh(m.v[u], np.where(m.f >= 0, mp[m.f], -1), m.uv[u], m.c[u], m.m, m.smooth)


def terrain(h=0.22):
    X, Y = np.meshgrid(np.arange(-42, 34, h), np.arange(-35, 33, h), indexing="ij")
    ph = np.arctan2(Y, X)
    keep = np.hypot(X, Y) < R(ph) + 0.35
    Z = np.zeros(X.shape)
    Z[keep] = ground_z(X[keep], Y[keep])
    Z += np.where(Z > 0.15, 0.05 * fbm(np.stack([X, Y, 0 * X], -1) * 1.3, 3), 0)
    g = grid(np.stack([X, Y, Z], -1), uv=np.stack([X, Y], -1), m=MID["terrain"])
    k = (keep[:-1, :-1] & keep[1:, :-1] & keep[1:, 1:] & keep[:-1, 1:]).reshape(-1)
    g.f, g.m, g.smooth = g.f[k], g.m[k], g.smooth[k]
    ring = merge([revolve([(4.28, 0.10), (3.9, 0.22), (3.42, 0.12)], 72, MID["moss"])])
    return merge([_compact(g), ring])


# ================================================================= VISITORS
def _q(n):
    """segment count at the current level of detail"""
    return n if LOD["seg"] >= 1 else max(5, int(n * LOD["seg"]))


def _loft(c, rx, ry, seg=14, m=0, col=(1, 1, 1), yaw=0.0):
    c = np.asarray(c, float)
    seg = _q(seg)
    a = np.linspace(0, TAU, seg, endpoint=False)
    x = np.cos(a)[None] * np.asarray(rx)[:, None]
    y = np.sin(a)[None] * np.asarray(ry)[:, None]
    P = np.stack([c[:, :1] + x, c[:, 1:2] + y, np.broadcast_to(c[:, 2:], x.shape)], -1)
    return grid(P, close_v=True, m=m, c=np.asarray(col))


def _shoe(c, sole):
    """Low shoe pointing along +Y with the ankle at the origin: upper plus a separate sole edge."""
    y = np.array([-0.078, -0.070, -0.045, 0.0, 0.05, 0.10, 0.145, 0.170, 0.178])
    w = np.array([0.012, 0.028, 0.035, 0.036, 0.041, 0.045, 0.040, 0.026, 0.010])
    h = np.array([0.040, 0.066, 0.082, 0.086, 0.070, 0.052, 0.042, 0.034, 0.024])
    a = np.linspace(0, TAU, _q(16), endpoint=False)
    sq = lambda x, p: np.sign(x) * np.abs(x) ** p
    def shell(wk, lo, hi, p):
        x = wk[:, None] * sq(np.cos(a), p)
        z = (lo + hi)[:, None] / 2 + (hi - lo)[:, None] / 2 * sq(np.sin(a), p)
        return np.stack([x, np.broadcast_to(y[:, None], x.shape), z], -1)
    up = grid(shell(w, np.full(9, 0.012), h, 0.75), close_v=True, m=MID["cloth"], c=c)
    so = grid(shell(w * 1.07, np.zeros(9), np.full(9, 0.020), 0.35), close_v=True, m=MID["cloth"], c=sole)
    return merge([up, so]).moved((0, 0, -0.08))


def person(seed, stride=0.0, look=0.0, child=False):
    """Clothed figure facing +Y, 1.72 m tall."""
    rng = np.random.default_rng(seed)
    CL, SK = MID["cloth"], MID["skin"]
    tops = [(0.62, 0.60, 0.55), (0.34, 0.10, 0.06), (0.05, 0.075, 0.12), (0.55, 0.44, 0.28), (0.14, 0.19, 0.13), (0.70, 0.66, 0.60), (0.08, 0.08, 0.085), (0.45, 0.22, 0.12)]
    bots = [(0.045, 0.055, 0.085), (0.05, 0.05, 0.05), (0.38, 0.33, 0.26), (0.16, 0.14, 0.12), (0.10, 0.12, 0.16)]
    skin = [(0.56, 0.34, 0.24), (0.42, 0.24, 0.155), (0.22, 0.115, 0.07), (0.62, 0.41, 0.30)][rng.integers(4)]
    hair = [(0.012, 0.009, 0.008), (0.035, 0.02, 0.012), (0.09, 0.05, 0.025)][rng.integers(3)]
    top, bot = tops[seed % 8], bots[rng.integers(5)]
    skirt = seed % 3 == 1
    stride = min(stride, 0.24) if skirt else stride
    pale = rng.uniform() < 0.4
    shoe, sole = ((0.55, 0.53, 0.50), (0.60, 0.58, 0.55)) if pale else ((0.035, 0.03, 0.028), (0.05, 0.045, 0.04))
    out = []
    for sd in (-1, 1):
        ph = stride * sd
        hip = np.array([0.085 * sd, 0, 0.92])
        knee = hip + np.array([0.005 * sd, 0.42 * np.sin(ph) + 0.03 * abs(ph), -0.43 * np.cos(ph)])
        bk = ph - (0.55 * max(-ph, 0) * 2 if stride else 0) - 0.03
        ank = knee + np.array([0, 0.40 * np.sin(bk), -0.41 * np.cos(bk)])
        lp = catmull([hip + [0, 0, 0.01], (hip + knee) / 2, knee, (knee + ank) / 2, ank], 14)
        k = np.linspace(0, 1, 14)
        rr = np.interp(k, [0, 0.25, 0.5, 0.75, 1], [0.078, 0.077, 0.060, 0.056, 0.046] if not skirt else [0.075, 0.066, 0.05, 0.05, 0.034])
        out.append(tube(lp, rr, 12, m=CL if not skirt else SK, c=bot if not skirt else skin))
        out.append(_shoe(shoe, sole).moved(ank, rotz(np.array(-0.14 * sd)) @ rotx(np.array(0.42 * bk))))
    z = np.array([0.84, 0.92, 1.02, 1.14, 1.25, 1.33, 1.385, 1.425, 1.455, 1.485, 1.51])
    rx = np.array([0.182, 0.180, 0.150, 0.150, 0.170, 0.178, 0.166, 0.138, 0.100, 0.066, 0.052])
    ry = np.array([0.132, 0.128, 0.102, 0.102, 0.118, 0.116, 0.104, 0.088, 0.072, 0.056, 0.050])
    if skirt:
        rx[:2] -= 0.03
        ry[:2] -= 0.03
    out.append(_loft(np.c_[0 * z, 0 * z + 0.012 * np.sin(z * 5), z], rx, ry, 20, CL, top))
    if skirt:
        zs = np.linspace(1.02, rng.uniform(0.38, 0.62), 8)
        g = np.linspace(0, 1, 8)
        a = np.linspace(0, TAU, 36 if LOD["seg"] > 0.4 else 14, endpoint=False)
        rrx = 0.150 + 0.13 * g ** 0.8
        P = np.stack([(rrx[:, None] * (1 + 0.10 * g[:, None] * np.cos(a * 7))) * np.cos(a), (rrx[:, None] * 0.82 * (1 + 0.10 * g[:, None] * np.cos(a * 7))) * np.sin(a), np.broadcast_to(zs[:, None], (8, len(a)))], -1)
        out.append(grid(P, close_v=True, m=CL, c=np.array(top if seed % 2 else bot)))
    out.append(tube(np.array([[0, 0, 1.45], [0, 0.012, 1.56]]), 0.048, 12, m=SK, c=skin))
    hc = np.array([0, 0.022 - 0.03 * look, 1.635])
    rh = rotx(np.array(look))
    out.append(ellipsoid(0.074, 0.092, 0.112, _q(20), _q(14), SK, skin).moved(hc, rh))
    hr = ellipsoid(0.083, 0.099, 0.118, _q(20), _q(14), CL, hair)
    kp = ~((hr.v[hr.f[:, 0]][:, 1] > 0.028) & (hr.v[hr.f[:, 0]][:, 2] < 0.062))
    hr.f, hr.m, hr.smooth = hr.f[kp], hr.m[kp], hr.smooth[kp]
    out.append(hr.moved(hc + [0, -0.008, 0.008], rh))
    if seed % 2:
        out.append(_loft(np.c_[np.zeros(6), np.full(6, -0.062), np.linspace(1.68, 1.36, 6)], [0.07, 0.085, 0.09, 0.09, 0.08, 0.04], [0.05, 0.055, 0.05, 0.045, 0.035, 0.015], 14, CL, hair))
    for sd in (-1, 1):
        sh = np.array([0.158 * sd, 0, 1.372])
        sw = -stride * sd * 0.8
        if seed % 5 == 2 and sd == 1:          # raising a phone
            el, hd = sh + [0.05, 0.13, -0.24], sh + [-0.06, 0.34, -0.02]
        else:
            el = sh + np.array([0.045 * sd, 0.27 * np.sin(sw), -0.28 * np.cos(sw)])
            hd = el + np.array([0.0, 0.25 * np.sin(sw + 0.28), -0.25 * np.cos(sw + 0.28)])
        out.append(ellipsoid(0.052, 0.054, 0.052, _q(14), _q(10), CL, top).moved(sh + [-0.006 * sd, 0, -0.004]))
        ap = catmull([sh, (sh + el) / 2, el, (el + hd) / 2, hd], 10)
        out.append(tube(ap, np.interp(np.linspace(0, 1, 10), [0, 0.15, 0.5, 1], [0.046, 0.051, 0.041, 0.032]), 10, m=CL, c=top))
        d = nrm(hd - el)
        out.append(tube(np.array([hd - d * 0.01, hd + d * 0.035, hd + d * 0.075, hd + d * 0.12, hd + d * 0.155]) + np.array([[0, 0, 0], [0, 0, 0], [0, .003, 0], [0, .010, 0], [0, .022, 0]]), [0.021, 0.025, 0.029, 0.021, 0.008], 10, m=SK, c=skin))
    o = merge(out)
    o.v[:, 2] -= o.v[:, 2].min()
    if child:
        o = o.moved((0, 0, 0), s=np.array([0.66, 0.66, 0.62]))
    return o


def people_library():
    return [person(1, 0.0, 0.35), person(2, 0.36), person(3, 0.0, 0.2), person(4, 0.42), person(5, 0.0, 0.5), person(6, 0.30), person(7, 0.0, 0.15), person(8, 0.38), person(9, 0.2, 0.3, True), person(10, 0.0, 0.45, True)]
