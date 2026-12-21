"""Rainlight - botanical species library. Every leaf is real geometry (no alpha cards)."""
import numpy as np
from .core import *
from .palette import MID

LEAF, WAXY, PETAL, BARK, STEM, MOSS = (MID[k] for k in ("leaf", "leaf_waxy", "petal", "bark", "stem", "moss"))

DEEP = np.array([0.022, 0.085, 0.016])
MIDG = np.array([0.050, 0.170, 0.024])
FRESH = np.array([0.095, 0.270, 0.030])
LIME = np.array([0.200, 0.400, 0.045])
BLUEG = np.array([0.045, 0.130, 0.060])
SILVER = np.array([0.200, 0.300, 0.190])
STEMG = np.array([0.085, 0.170, 0.035])
WOOD = np.array([0.115, 0.080, 0.055])

PROF = {
    "lance": lambda t: np.sin(np.pi * np.clip(t, 0, 1) ** 0.75) ** 0.9,
    "oval": lambda t: np.sin(np.pi * t ** 0.85) ** 0.62,
    "paddle": lambda t: np.clip(np.sin(np.pi * np.clip(t, 0, 1) ** 0.9), 0, 1) ** 0.42,
    "strap": lambda t: np.clip(0.38 + 0.9 * t, 0, 1) * (1 - smoothstep(0.72, 1.0, t)) ** 0.7,
    "grass": lambda t: (1 - t ** 1.6) * (0.55 + 0.45 * smoothstep(0, 0.2, t)),
    "heart": lambda t: np.clip(np.sin(np.pi * np.clip(0.16 + 0.84 * t, 0, 1) ** 1.0), 0, 1) ** 0.8 * (1.12 - 0.25 * t),
}


def cnt(n, lo=4):
    """organ count under the current level of detail"""
    return n if LOD["count"] >= 1 else max(int(round(n * LOD["count"])), min(lo, n))


def blade(L=1.0, W=0.2, nl=8, nw=2, prof="lance", fold=0.25, droop=0.6, start=0.0, wave=0.0, wavef=4.0, phase=0.0,
          cup=0.0, c0=MIDG, c1=None, m=LEAF, stalk=0.0):
    """One leaf along +Y, face up +Z. uv.x across (0.5 = midrib), uv.y along."""
    if LOD["seg"] < 1:
        nl = max(int(round(nl * LOD["seg"])), 2 if nl > 2 else nl)
        nw = 2 if nw > 1 and LOD["seg"] > 0.22 else 1
        if nw == 1:
            fold = 0.0
    t = np.linspace(0, 1, nl + 1)
    s = np.linspace(-1, 1, nw + 1)
    w = W / 2 * PROF[prof](t)
    w[-1] *= 0.15 if prof not in ("grass",) else 1
    a = start - droop * t ** 1.25
    d = np.stack([np.cos(a), np.sin(a)], -1)
    yz = np.vstack([[0, 0], np.cumsum((d[1:] + d[:-1]) / 2 * L / nl, 0)])
    up = np.stack([-np.sin(a), np.cos(a)], -1)
    S, T = np.meshgrid(s, t)
    X = S * w[:, None] * np.cos(fold)
    lift = np.abs(S) * w[:, None] * np.sin(fold) - cup * S ** 2 * w[:, None]
    lift = lift + wave * np.abs(S) ** 1.5 * np.sin(wavef * TAU * T + phase + (S > 0) * 1.7) * PROF["lance"](t)[:, None]
    P = np.stack([X, stalk + yz[:, :1] + up[:, :1] * lift, yz[:, 1:] + up[:, 1:] * lift], -1)
    c1 = c0 if c1 is None else c1
    C = np.asarray(c0)[None, None] * (1 - T[..., None]) + np.asarray(c1)[None, None] * T[..., None]
    uv = np.stack([S * 0.5 + 0.5, T], -1)
    return grid(P, uv=uv, m=m, c=C)


def arc(L, start, bend, n, power=1.3, az=0.0, sway=0.0):
    """Curve leaving the origin in direction az, pitched `start`, bending down by `bend` radians."""
    t = np.linspace(0, 1, n)
    a = start - bend * t ** power
    h = np.r_[0, np.cumsum((np.cos(a[1:]) + np.cos(a[:-1])) / 2)] * L / (n - 1)
    z = np.r_[0, np.cumsum((np.sin(a[1:]) + np.sin(a[:-1])) / 2)] * L / (n - 1)
    z2 = az + sway * t ** 2
    return np.stack([np.cos(z2) * h, np.sin(z2) * h, z], -1)


def frond(rng, L=3.0, start=1.0, bend=1.6, az=0.0, pairs=26, leaflet=None, lmax=0.6, rr=0.018, bare=0.12, a0=1.35, a1=0.55,
          vdroop=0.12, jitter=0.06, col=FRESH, stemc=STEMG, shape=None, sway=None, twist=0.0):
    """Pinnate frond. `leaflet` is a unit-length blade stamped along both sides of an arching rachis."""
    sway = rng.normal(0, 0.12) if sway is None else sway
    p = arc(L, start, bend, 22, az=az, sway=sway)
    T, S, N = path_frames(p)
    tt = np.linspace(0, 1, len(p))
    st = tube(p, rr * (1 - 0.8 * tt), 5, cap=False, m=STEM, c=stemc)
    q = np.linspace(bare, 0.995, pairs)
    pos = np.stack([np.interp(q, tt, p[:, k]) for k in range(3)], -1)
    I = lambda A: nrm(np.stack([np.interp(q, tt, A[:, k]) for k in range(3)], -1))
    T, S, N = I(T), I(S), I(N)
    x = (q - bare) / (1 - bare)
    prof = (np.sin(np.pi * np.clip(0.12 + 0.86 * x, 0, 1) ** 0.8) ** 0.75) if shape is None else shape(x)
    ang = a0 + (a1 - a0) * x
    Rs, ps, ss, cs = [], [], [], []
    for sg in (-1, 1):
        an = ang + rng.normal(0, jitter, pairs)
        d = T * np.cos(an)[:, None] + sg * S * np.sin(an)[:, None] - N * (vdroop + rng.normal(0, jitter, pairs))[:, None]
        up = N + sg * S * twist
        Rs.append(basis(d, up))
        ps.append(pos)
        ss.append(lmax * prof * rng.uniform(0.92, 1.06, pairs))
        cs.append(np.asarray(col)[None] * rng.uniform(0.82, 1.18, (pairs, 1)) * (1 + 0.25 * x[:, None]))
    l1 = leaflet.copy()
    l1.c[:] = np.clip(l1.c / np.maximum(l1.c.max(), 1e-6), 0, 1)
    lv = stamp(l1, np.concatenate(Rs), np.concatenate(ps), np.concatenate(ss), np.concatenate(cs))
    return merge([st, lv])


# ---------------------------------------------------------------- understory
def tree_fern(rng, H=4.0, n=24, L=2.9):
    n = cnt(n, 9)
    pn = max(int(17 * LOD["seg"] ** 1.3), 1)
    # one pinna: narrow double row of pinnules, unit length along Y
    q = np.linspace(0.05, 0.97, pn)
    w = 0.115 * (1 - q ** 1.8) + 0.018
    if pn < 3:                      # far LOD: the whole pinna is one tapering blade
        q, w = np.array([0.42]), np.array([0.085])
    vs, fs, uvs = [], [], []
    drop = -0.16 * q ** 2
    dq = q[1] - q[0] if len(q) > 1 else 1.0
    for sg in (-1, 1):
        a = np.stack([np.zeros(pn), q - dq * 0.42, drop], -1)
        b = np.stack([sg * w * 0.62, q - dq * 0.12, drop - 0.006], -1)
        c = np.stack([sg * w, q + dq * 0.62, drop - 0.03 * w / 0.1], -1)
        d = np.stack([np.zeros(pn), q + dq * 0.36, drop], -1)
        k = len(np.concatenate(vs)) if vs else 0
        vs.append(np.stack([a, b, c, d], 1).reshape(-1, 3))
        i = np.arange(pn)[:, None] * 4 + k + np.arange(4)[None]
        fs.append(i if sg > 0 else i[:, ::-1])
        uvs.append(np.tile([[0.5, 0], [0.9, 0.3], [1, 1], [0.5, 0.6]], (pn, 1)))
    pinna = Mesh(np.concatenate(vs), np.concatenate(fs), np.concatenate(uvs), np.ones(3), LEAF)
    out = []
    ga = 2.39996
    for i in range(n):
        k = i / n
        young = k > 0.86
        out.append(frond(rng, L * (0.62 if young else rng.uniform(0.88, 1.08)), 1.32 - 1.02 * (1 - k) ** 0.8 + rng.normal(0, 0.05),
                         1.05 + 0.65 * (1 - k) + rng.normal(0, 0.08), i * ga, 30, pinna, 0.62 * L / 2.9, 0.02, 0.13, 1.42, 0.75, 0.10, 0.05,
                         FRESH * (1.25 if young else 1.0) * np.array([1.0, 1.0, 0.9]), np.array([0.10, 0.10, 0.03])).moved((0, 0, H)))
    z = np.linspace(0, H + 0.05, 26)
    wob = np.c_[0.10 * np.sin(z * 0.9), 0.08 * np.sin(z * 0.7 + 1), z]
    wob[:, :2] -= wob[-1, :2]
    seg = 18
    a = np.linspace(0, TAU, seg, endpoint=False)
    rad = (0.14 + 0.10 * np.exp(-z / 0.5) + 0.03 * smoothstep(H - 0.8, H, z))[:, None] * (1 + 0.16 * noise3(np.stack(np.broadcast_arrays(a[None] * 2.4, z[:, None] * 6, 1.3), -1)))
    P = np.stack([wob[:, :1] + rad * np.cos(a), wob[:, 1:2] + rad * np.sin(a), np.broadcast_to(z[:, None], rad.shape)], -1)
    out.append(grid(P, close_v=True, uv=np.stack(np.broadcast_arrays(a[None] / TAU, z[:, None]), -1), m=BARK, c=WOOD * 0.55))
    # skirt of fibres / old stipes hugging the crown
    st = blade(0.5, 0.03, 4, 1, "grass", 0, 1.1, 0.7, c0=WOOD * 1.1, m=BARK)
    k = 46
    az = rng.uniform(0, TAU, k)
    out.append(stamp(st, rotz(az), np.c_[0.12 * np.cos(az + np.pi / 2), 0.12 * np.sin(az + np.pi / 2), H - rng.uniform(0, 0.7, k)], rng.uniform(0.6, 1.2, k)))
    return merge(out)


def palm(rng, H=8.0, n=15, L=3.4, lean=0.35, col=MIDG):
    lf = blade(1, 0.062, 5, 2, "lance", 0.5, 0.75, 0.10, c0=np.ones(3))
    out = []
    for i in range(n):
        k = i / (n - 1)
        out.append(frond(rng, L * rng.uniform(0.9, 1.05) * (0.8 + 0.2 * np.sin(np.pi * min(1, 1.2 - k))), 0.35 + 1.05 * k, 1.35 + 0.35 * (1 - k), i * 2.39996, 46, lf,
                         0.78 * L / 3.4, 0.026, 0.2, 1.2, 0.35, 0.20, 0.05, col * rng.uniform(0.9, 1.2), STEMG * 1.3, twist=0.25))
    z = np.linspace(0, 1, 34)
    ld = rng.uniform(0, TAU)
    x = lean * H * 0.25 * (z ** 2)
    p = np.stack([np.cos(ld) * x, np.sin(ld) * x, z * H], -1)
    out = [o.moved(p[-1]) for o in out]
    r = 0.075 + 0.10 * np.exp(-z * H / 0.35) + 0.018 * (1 - z)
    r = r * (1 + 0.05 * (np.arange(len(z)) % 2))
    out.append(tube(p, r, 12, m=BARK, c=np.array([0.20, 0.175, 0.13]), vscale=1))
    out.append(tube(p[-1] + np.array([[0, 0, -0.9], [0, 0, -0.5], [0, 0, 0.0], [0, 0, 0.25]]), [0.085, 0.115, 0.10, 0.03], 12, m=STEM, c=FRESH * 0.9))
    return merge(out)


def fan_palm(rng, n=15, H=1.4):
    """Licuala grandis - pleated circular leaves."""
    n = cnt(n, 7)
    seg, rr = (60, np.array([0.04, 0.35, 0.7, 0.93, 1.0])) if LOD["seg"] >= 1 else (max(int(40 * LOD["seg"]) * 2, 10), np.array([0.04, 1.0]))
    a = np.linspace(-2.75, 2.75, seg + 1)
    out = []
    for i in range(n):
        R0 = rng.uniform(0.42, 0.62)
        k = i / n
        zz = (np.arange(seg + 1) % 2) * 2 - 1
        A, Rr = np.meshgrid(a, rr)
        edge = np.where(np.arange(len(rr))[:, None] == len(rr) - 1, 1 + 0.045 * zz[None], 1)
        X = np.sin(A) * Rr * edge
        Y = np.cos(A) * Rr * edge
        Z = 0.028 * zz[None] * (Rr * 1.1) - 0.10 * Rr ** 2 + 0.07 * Rr * np.sin(A * 2 + i)
        c = (MIDG * 1.15)[None, None] * (0.85 + 0.3 * Rr[..., None])
        lf = grid(np.stack([X, Y, Z], -1) * R0, uv=np.stack([A / 5.5 + 0.5, Rr], -1), m=WAXY, c=c, smooth=False)
        az = i * 2.39996
        p = arc(H * rng.uniform(0.75, 1.1), 1.45 - 0.75 * (1 - k), 0.35, 8, az=az)
        out.append(tube(p, 0.011, 5, cap=False, m=STEM, c=STEMG))
        fw = np.array([np.cos(az), np.sin(az), 0])
        d = nrm(fw * np.cos(-0.35 + k * 0.5) + np.array([0, 0, np.sin(-0.35 + k * 0.5)]))
        out.append(lf.moved(p[-1], basis(d, np.array([0, 0, 1.0]) + fw * 0.35)))
    return merge(out)


def banana(rng, n=9, H=2.6, L=2.3, W=0.62, col=FRESH, flowers=False):
    """Giant strelitzia / banana: paddle leaves with wind-torn margins."""
    out = []
    for i in range(n):
        k = i / max(n - 1, 1)
        az = (i % 2) * np.pi + rng.normal(0, 0.45) + (0 if H > 2 else i * 2.4)
        h = H * rng.uniform(0.75, 1.1) * (0.7 + 0.3 * k)
        p = arc(h, 1.5 - 0.42 * (1 - k), 0.28, 10, az=az)
        p += np.array([np.cos(az) * 0.05, np.sin(az) * 0.05, 0])
        out.append(tube(p, np.linspace(0.05, 0.018, 10), 7, cap=False, m=STEM, c=STEMG * 1.2))
        l, w = L * rng.uniform(0.8, 1.05), W * rng.uniform(0.85, 1.1)
        lf = blade(l, w, 34, 6, "paddle", 0.30, 0.85 + rng.uniform(0, 0.4), 1.15 - 0.5 * (1 - k), 0.035, 5, rng.uniform(0, 6), 0.05, col * rng.uniform(0.85, 1.15), col * 1.2, WAXY)
        # tears: drop some rows from one half of the blade
        full = LOD["seg"] >= 1
        keep = np.ones(len(lf.f), bool)
        rows = np.arange(34)[:, None].repeat(6, 1).ravel()
        cols = np.tile(np.arange(6), 34)
        for _ in range(rng.integers(2, 6) if full else 0):
            r, sd = rng.integers(6, 30), rng.integers(0, 2)
            depth = rng.integers(1, 3)
            keep &= ~((rows == r) & ((cols < depth) if sd else (cols >= 6 - depth)))
        lf.f, lf.m, lf.smooth = lf.f[keep], lf.m[keep], lf.smooth[keep]
        fw = np.array([np.cos(az), np.sin(az), 0])
        out.append(lf.moved(p[-1], basis(fw, (0, 0, 1))))
        t, s = np.linspace(0, 1, 12), None
        a = (1.15 - 0.5 * (1 - k)) - (0.95) * t ** 1.25
        rib = np.vstack([[0, 0], np.cumsum(np.stack([np.cos(a), np.sin(a)], -1)[1:] * l / 11, 0)])
        out.append(tube(p[-1] + fw[None] * rib[:, :1] + np.array([0, 0, 1.0]) * rib[:, 1:] - np.array([0, 0, 0.006]), 0.013 * (1 - 0.85 * t), 5, cap=False, m=STEM, c=LIME * 0.9))
    return merge(out)


def monstera_leaf(L=0.5):
    """Fenestrated leaf from a solid heart core plus curved finger lobes."""
    if LOD["count"] < 0.7:
        return blade(L * 0.98, L * 0.85, 4, 2, "heart", 0.18, 0.55, 0.0, c0=np.ones(3), m=WAXY)
    ms = [blade(L * 0.98, L * 0.42, 14, 4, "heart", 0.18, 0.55, 0.0, c0=np.ones(3), m=WAXY)]
    n = 8
    for sg in (-1, 1):
        for i in range(n):
            t = i / (n - 1)
            y0 = L * (0.04 + 0.78 * t)
            ang = 1.95 - 1.45 * t
            ll = L * (0.50 * np.sin(np.pi * (0.24 + 0.66 * t)) + 0.05)
            w = L * 0.115 * (1.12 - 0.45 * t)
            s = np.linspace(0, 1, 7)
            a = ang - 0.55 * s ** 1.4
            x = np.r_[0, np.cumsum(np.sin(a[1:]))] * ll / 6
            y = y0 + np.r_[0, np.cumsum(np.cos(a[1:]))] * ll / 6
            tw = np.array([0.55, 0.85, 1.0, 1.04, 1.0, 0.78, 0.22]) * w * 0.5
            nx, ny = np.cos(a), -np.sin(a)
            z = lambda xx, yy: 0.20 * xx - 0.55 * (yy / L) ** 2 * L * 0.42 - 0.55 * xx ** 2 / L
            q = [np.stack([sg * (x + nx * tw * k), y + ny * tw * k, z(x + nx * tw * k, np.maximum(y + ny * tw * k, 0))], -1) for k in (-1, 0, 1)]
            uv = np.stack(np.broadcast_arrays(np.array([0.0, 0.5, 1.0])[None], s[:, None]), -1)
            ms.append(grid(np.stack(q, 1), uv=uv, m=WAXY, c=np.ones(3), flip=sg > 0))
    return merge(ms)


def rosette(rng, leaf, n, H, spread=(0.35, 1.35), tilt=(-0.45, 0.35), scale=(0.7, 1.1), col=MIDG, stem_r=0.006, base=0.05, stemc=STEMG, var=0.15, bend=0.5, lift=0.0):
    """Stalked leaves radiating from a crown (monstera, alocasia, calathea, philodendron ...)."""
    n = cnt(n, 5)
    out, R, P, S, C = [], [], [], [], []
    for i in range(n):
        k = i / max(n - 1, 1)
        az = i * 2.39996 + rng.normal(0, 0.15)
        pitch = spread[0] + (spread[1] - spread[0]) * k ** 0.8 + rng.normal(0, 0.06)
        h = H * rng.uniform(0.8, 1.12) * (0.75 + 0.25 * k)
        p = arc(h, pitch, bend, 7, az=az) + np.array([np.cos(az) * base, np.sin(az) * base, lift])
        out.append(tube(p, np.linspace(stem_r * 1.5, stem_r, 7), 5, cap=False, m=STEM, c=stemc))
        fw = np.array([np.cos(az), np.sin(az), 0])
        e = tilt[0] + (tilt[1] - tilt[0]) * k + rng.normal(0, 0.1)
        R.append(basis(fw * np.cos(e) + np.array([0, 0, np.sin(e)]), np.array([0, 0, 1.0]) + rng.normal(0, 0.12, 3)))
        P.append(p[-1])
        S.append(rng.uniform(*scale))
        C.append(np.asarray(col) * rng.uniform(1 - var, 1 + var) * (1 + 0.25 * k))
    out.append(stamp(leaf, np.array(R), np.array(P), np.array(S), np.array(C)))
    return merge(out)


def monstera(rng, n=15, H=0.95, L=0.62):
    return rosette(rng, monstera_leaf(L), n, H, (0.45, 1.35), (-0.75, 0.05), (0.7, 1.15), MIDG * 0.85, 0.010, 0.06)


def alocasia(rng, n=9, H=1.35, L=0.95, col=MIDG * 1.1):
    b = blade(L, L * 0.74, 16, 8, "heart", 0.30, 0.65, 0.05, 0.035, 5, 0, 0.10, np.ones(3), m=WAXY)
    ears = []
    for sg in (-1, 1):
        e = blade(L * 0.42, L * 0.36, 8, 4, "oval", 0.12, 0.35, 0.1, c0=np.ones(3), m=WAXY)
        ears.append(e.moved((sg * L * 0.055, L * 0.10, 0.012), rotz(np.array(np.pi + sg * 0.42))))
    lf = merge([b] + ears).moved((0, -L * 0.12, 0))
    return rosette(rng, lf, n, H, (0.75, 1.5), (-0.95, -0.25), (0.7, 1.12), col, 0.016, 0.07, STEMG * 1.3, bend=0.3)


def birdnest(rng, n=34, L=1.0, col=LIME * 0.85):
    n = cnt(n, 10)
    out = []
    for i in range(n):
        k = i / (n - 1)
        b = blade(L * rng.uniform(0.75, 1.08) * (1 - 0.35 * k), 0.17 * L, 18, 4, "strap", 0.32, 0.95 - 0.35 * k + rng.normal(0, 0.08), 0.55 + 0.85 * k, 0.020, 6, rng.uniform(0, 6), c0=col * rng.uniform(0.85, 1.1), c1=col * 1.1, m=WAXY)
        az = i * 2.39996
        out.append(b.moved((0.04 * np.cos(az), 0.04 * np.sin(az), 0), rotz(np.array(az - np.pi / 2))))
    return merge(out)


def fern(rng, n=26, L=0.85, col=FRESH):
    n = cnt(n, 8)
    lf = blade(1, 0.30, 3, 2, "oval", 0.15, 0.3, c0=np.ones(3))
    out = [frond(rng, L * rng.uniform(0.75, 1.1), 0.45 + 0.95 * (i / n), 1.35 + rng.normal(0, 0.15), i * 2.39996, 26, lf, 0.085 * L / 0.85, 0.004, 0.08, 1.45, 0.9, 0.12, 0.08,
                 col * rng.uniform(0.85, 1.2), STEMG, shape=lambda x: np.clip(np.sin(np.pi * np.clip(0.2 + 0.8 * x, 0, 1) ** 0.75), 0.06, 1)) for i in range(n)]
    return merge(out)


def calathea(rng, n=22, H=0.42, L=0.34, col=MIDG, ratio=0.46):
    lf = blade(L, L * ratio, 8, 4, "oval", 0.22, 0.55, 0.1, 0.012, 3, 0, 0.05, np.ones(3), m=WAXY)
    return rosette(rng, lf, n, H, (0.45, 1.45), (-0.35, 0.55), (0.7, 1.15), col, 0.004, 0.04, bend=0.35)


def groundcover(rng, n=190, R=0.42, L=0.105, col=FRESH, H=0.17):
    """Low dense cushion of small leaves (fittonia / selaginella-like)."""
    lf = blade(L, L * 0.62, 3, 2, "oval", 0.2, 0.5, 0.15, c0=np.ones(3))
    r = R * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, TAU, n)
    z = H * (1 - (r / R) ** 2) * rng.uniform(0.6, 1.05, n) + 0.02
    out_dir = np.stack([np.cos(a), np.sin(a), 0 * a], -1)
    yaw = rng.uniform(0, TAU, n)
    d = np.stack([np.cos(yaw), np.sin(yaw), rng.uniform(-0.1, 0.5, n)], -1) + out_dir * 0.8
    return stamp(lf, basis(d, np.array([0, 0, 1.0]) + out_dir * 0.4), np.c_[r * np.cos(a), r * np.sin(a), z], rng.uniform(0.7, 1.3, n),
                 col[None] * rng.uniform(0.75, 1.3, (n, 1)))


def grass(rng, n=60, L=0.45, W=0.012, col=MIDG, spread=0.10, droop=1.7):
    W, n = W * (n / cnt(n, 24)) ** 0.7, cnt(n, 24)
    out = []
    for i in range(6):
        out.append(blade(1, W / L, 6, 1, "grass", 0.0, droop + rng.uniform(-0.4, 0.4), 1.35, c0=np.ones(3)))
    ms = []
    for i, b in enumerate(out):
        k = n // 6
        az = rng.uniform(0, TAU, k)
        r = spread * np.sqrt(rng.uniform(0, 1, k))
        ms.append(stamp(b, rotz(az), np.c_[r * np.cos(az), r * np.sin(az), 0 * r], L * rng.uniform(0.6, 1.15, k), col[None] * rng.uniform(0.7, 1.35, (k, 1))))
    return merge(ms)


# ------------------------------------------------------------------ flowers
def orchid(rng, n=5, col=(0.85, 0.80, 0.82), lip=(0.55, 0.03, 0.18)):
    n = cnt(n, 3)
    pet = blade(0.055, 0.058, 4, 4, "oval", 0.10, 0.25, 0.05, c0=np.array(col), m=PETAL)
    sep = blade(0.052, 0.030, 4, 2, "oval", 0.10, 0.25, 0.0, c0=np.array(col) * 0.96, m=PETAL)
    lp = blade(0.026, 0.024, 3, 2, "oval", 0.7, -0.8, 0.4, c0=np.array(lip), m=PETAL)
    fl = [pet.moved((0, 0, 0.002), rotz(np.array(a))) for a in (1.45, -1.45)] + [sep.moved((0, 0, 0), rotz(np.array(a))) for a in (0, 2.25, -2.25)] + [lp.moved((0, 0, 0.004), rotz(np.array(np.pi)))]
    flower = merge(fl)
    out = [blade(0.26, 0.075, 7, 2, "strap", 0.3, 0.9, 0.5, c0=MIDG * 0.8, m=WAXY).moved((0, 0, 0), rotz(np.array(i * 2.4))) for i in range(7)]
    for i in range(n):
        az = rng.uniform(0, TAU)
        p = arc(rng.uniform(0.55, 0.8), 1.45, 1.75, 16, 2.0, az=az)
        out.append(tube(p, 0.003, 4, cap=False, m=STEM, c=STEMG * 0.8))
        k = rng.integers(7, 11)
        idx = np.linspace(7, 15, k)
        pos = np.stack([np.interp(idx, np.arange(16), p[:, j]) for j in range(3)], -1)
        fw = np.array([np.cos(az), np.sin(az), 0])
        sd = np.array([-np.sin(az), np.cos(az), 0])
        nn = nrm(fw[None] + sd[None] * (np.arange(k) % 2 * 2 - 1)[:, None] * 0.7 + rng.normal(0, 0.12, (k, 3)) + np.array([0, 0, -0.1]))
        out.append(stamp(flower, basis(np.array([[0, 0, 1.0]]) - nn * nn[:, 2:], nn), pos + nn * 0.02, rng.uniform(0.85, 1.15, k)))
    return merge(out)


def anthurium(rng, n=16, col=(0.62, 0.02, 0.03)):
    n = cnt(n, 6)
    g = rosette(rng, blade(0.30, 0.20, 9, 4, "heart", 0.2, 0.5, 0, c0=np.ones(3), m=WAXY), n, 0.42, (0.5, 1.4), (-0.7, 0.0), (0.7, 1.1), DEEP * 1.6, 0.004, 0.03)
    sp = merge([blade(0.13, 0.11, 7, 4, "heart", 0.15, 0.2, 0.1, c0=np.array(col), m=PETAL),
                tube(np.array([[0, 0.03, 0.004], [0, 0.045, 0.03], [0, 0.05, 0.075]]), [0.005, 0.006, 0.003], 6, m=PETAL, c=(0.75, 0.6, 0.15))])
    f = rosette(rng, sp, 8, 0.56, (0.95, 1.5), (0.1, 0.7), (0.8, 1.2), np.ones(3), 0.003, 0.03, var=0.08)
    return merge([g, f])


def heliconia(rng, n=6, col=(0.72, 0.05, 0.015), tip=(0.8, 0.42, 0.03)):
    out = [banana(rng, 8, 1.1, 1.05, 0.27, MIDG * 1.1)]
    br = blade(0.17, 0.075, 5, 2, "lance", 0.95, -0.35, 0.25, c0=np.array(col), c1=np.array(tip), m=PETAL)
    for i in range(n):
        az = rng.uniform(0, TAU)
        p = arc(rng.uniform(1.25, 1.65), 1.45, 0.25, 12, az=az)
        out.append(tube(p, 0.008, 5, cap=False, m=STEM, c=np.array(col) * 0.7))
        k = 7
        for j in range(k):
            q = p[-1] + (p[-1] - p[-2]) * (j - k + 2) * 0.55
            a2 = az + np.pi / 2 + (j % 2) * np.pi
            out.append(br.moved(q, basis(np.array([np.cos(a2), np.sin(a2), 0.55]), (0, 0, 1)), 1.15 - 0.09 * j))
    return merge(out)


def bromeliad(rng, col=(0.70, 0.03, 0.10), leafc=MIDG):
    out = []
    for i in range(30):
        k = i / 29
        inner = smoothstep(0.62, 0.8, k)
        cc = leafc * (1 - inner) + np.array(col) * inner
        b = blade(0.42 * (1 - 0.55 * k), 0.052, 9, 2, "strap", 0.35, 1.0 - 0.3 * k, 0.5 + 0.8 * k, c0=cc, c1=cc * 1.1, m=PETAL if inner > 0.5 else WAXY)
        out.append(b.moved((0, 0, 0.02 + 0.05 * k), rotz(np.array(i * 2.39996))))
    return merge(out)


# ------------------------------------------------------------------ hanging
def vine(rng, L=2.5, n=7, spread=0.35, leaf=0.075, col=FRESH, dens=17):
    lf = blade(1, 0.82, 4, 2, "heart", 0.2, 0.7, 0.0, c0=np.ones(3))
    leaf, n = leaf * (n / cnt(n, 5)) ** 0.45, cnt(n, 5)
    out, R, P, S, C = [], [], [], [], []
    for i in range(n):
        l = L * rng.uniform(0.45, 1.05)
        k = max(int(l * 6), 4)
        z = np.linspace(0, -l, k)
        x0 = rng.uniform(-spread, spread)
        p = np.stack([x0 + 0.05 * np.sin(z * 2.1 + i) + rng.normal(0, 0.008, k), -0.06 * (1 - np.exp(z * 3)) + 0.04 * np.cos(z * 1.7 + i * 2) + rng.uniform(-0.07, 0.07), z], -1)
        out.append(tube(p, 0.0035, 4, cap=False, m=STEM, c=STEMG * 0.8))
        q = np.arange(0.02, l, 1 / dens)
        az = np.arange(len(q)) * 2.4 + rng.uniform(0, 6)
        d = np.stack([np.cos(az), np.sin(az) - 0.35, rng.uniform(-1.1, -0.5, len(q))], -1)
        R.append(basis(d, np.stack([np.cos(az), np.sin(az) - 0.6, np.full(len(q), 0.9)], -1)))
        P.append(np.stack([np.interp(q, -z, p[:, 0]), np.interp(q, -z, p[:, 1]), -q], -1))
        S.append(leaf * rng.uniform(0.65, 1.2, len(q)) * (1 - 0.45 * q / l))
        C.append(col[None] * rng.uniform(0.75, 1.3, (len(q), 1)) * (1 + 0.35 * (q / l)[:, None]))
    out.append(stamp(lf, np.concatenate(R), np.concatenate(P), np.concatenate(S), np.concatenate(C)))
    return merge(out)


def tillandsia(rng, L=1.8, n=60, spread=0.18):
    out = []
    w0, n = 0.0055 * (n / cnt(n, 14)) ** 0.6, cnt(n, 14)
    for i in range(n):
        l = L * rng.uniform(0.35, 1.05)
        k = 9
        z = np.linspace(0.05, -l, k)
        w = np.cumsum(rng.normal(0, 0.012, (k, 2)), 0)
        a, r = rng.uniform(0, TAU), spread * np.sqrt(rng.uniform())
        r2 = r * (1 - 0.55 * np.linspace(0, 1, k))
        p = np.stack([np.cos(a) * r2 + w[:, 0], np.sin(a) * r2 + w[:, 1], z], -1)
        out.append(tube(p, w0 * np.linspace(1, 0.4, k), 3, cap=False, m=LEAF, c=SILVER * rng.uniform(0.75, 1.1)))
    return merge(out)


# ------------------------------------------------------------------ water plants
def lily_pad(rng, R=0.8, col=np.array([0.075, 0.20, 0.035])):
    a = np.linspace(0.10, TAU - 0.10, 56 if LOD["count"] >= 1 else cnt(40, 16))
    rr = np.array([0.02, 0.3, 0.6, 0.85, 0.97, 1.0, 1.02])
    zz = np.array([0.0, 0.0, 0.0, 0.004, 0.02, 0.075, 0.125]) * 0.9
    A, Q = np.meshgrid(a, rr)
    X = np.stack([np.cos(A) * Q * R, np.sin(A) * Q * R, np.broadcast_to(zz[:, None], A.shape) * (0.8 + 0.2 * np.sin(A * 3)) + 0.012], -1)
    c = np.where((np.arange(7) >= 5)[:, None, None], np.array([0.16, 0.10, 0.05]), col)
    c = np.broadcast_to(c, X.shape) * (0.9 + 0.2 * np.sin(A * 9)[..., None] ** 2)
    return grid(X, uv=np.stack([A / TAU, Q], -1), m=WAXY, c=c, flip=True)


def lotus(rng, col=(0.82, 0.42, 0.55)):
    out = []
    for ring, (n, e, l) in enumerate([(9, 0.35, 0.16), (8, 0.8, 0.15), (6, 1.15, 0.12)]):
        b = blade(l, 0.075, 6, 3, "oval", 0.35, -0.55, e - 0.25, c0=np.array([0.88, 0.80, 0.78]), c1=np.array(col), m=PETAL)
        for i in range(n):
            out.append(b.moved((0, 0, 0.10), rotz(np.array(TAU * i / n + ring * 0.35))))
    out.append(ellipsoid(0.025, 0.025, 0.03, 10, 6, PETAL, (0.75, 0.5, 0.08)).moved((0, 0, 0.13)))
    out.append(tube(np.array([[0, 0, -0.3], [0, 0, 0.1]]), 0.008, 5, m=STEM, c=STEMG))
    return merge(out)


# ------------------------------------------------------------------ canopy trees
def canopy_tree(rng, H=14.0, trunk_h=6.0, crown=(4.5, 4.5, 3.6), blobs=9, attractors=1100, trunk_r=0.30, leaf_L=0.24, leaf_W=0.095, per=20,
                col=MIDG, roots=True, aerial=0, leafprof="lance", multi=1):
    """Space-colonisation tree with pipe-model radii and phyllotactic leaf sprays."""
    from scipy.spatial import cKDTree
    cz = H - crown[2]
    A = []
    for b in range(blobs):
        u = nrm(rng.normal(size=3))
        ctr = np.array([u[0] * crown[0] * 0.62, u[1] * crown[1] * 0.62, cz + u[2] * crown[2] * 0.52])
        r = rng.uniform(0.32, 0.55) * np.array(crown)
        q = nrm(rng.normal(size=(attractors // blobs, 3))) * rng.uniform(0.35, 1, (attractors // blobs, 1)) ** (1 / 3)
        A.append(ctr + q * r)
    A = np.concatenate(A)
    A = A[A[:, 2] > trunk_h * 0.92]
    step = 0.34
    nodes, par = [], []
    for k in range(multi):
        a = TAU * k / multi + rng.uniform(0, 1)
        n0 = max(int(trunk_h / step), 3)
        t = np.linspace(0, 1, n0)
        off = 0.0 if multi == 1 else 0.35
        lean = np.array([np.cos(a), np.sin(a)]) * (0.06 * trunk_h if multi == 1 else 0.22 * trunk_h)
        w = 0.18 * np.stack([np.sin(t * 4 + a), np.cos(t * 3.3 + a)], -1) * t[:, None]
        p = np.c_[np.cos(a) * off + lean[0] * t ** 1.5 + w[:, 0], np.sin(a) * off + lean[1] * t ** 1.5 + w[:, 1], t * trunk_h]
        base = len(nodes)
        nodes += list(p)
        par += [-1] + list(range(base, base + n0 - 1))
    N, par = np.array(nodes), list(par)
    alive = np.ones(len(A), bool)
    for it in range(110):
        if not alive.any():
            break
        tr = cKDTree(N)
        d, j = tr.query(A[alive], distance_upper_bound=4.5 if it < 25 else 2.4)
        ok = np.isfinite(d)
        if not ok.any():
            break
        idx = np.where(alive)[0][ok]
        j, d = j[ok], d[ok]
        dirs = nrm(A[idx] - N[j])
        acc = np.zeros((len(N), 3))
        np.add.at(acc, j, dirs)
        gj = np.unique(j)
        g = nrm(acc[gj] + rng.normal(0, 0.18, (len(gj), 3)) + np.array([0, 0, 0.12]))
        new = N[gj] + g * step
        dd, _ = tr.query(new)
        kp = dd > step * 0.45
        if not kp.any():
            break
        N = np.vstack([N, new[kp]])
        par += list(gj[kp])
        dk, _ = cKDTree(new[kp]).query(A)
        alive &= dk > step * 1.35
    par = np.array(par)
    n = len(N)
    kids = [[] for _ in range(n)]
    for i, q in enumerate(par):
        if q >= 0:
            kids[q].append(i)
    r = np.zeros(n)
    e = 2.35
    for i in range(n - 1, -1, -1):
        r[i] = 0.011 if not kids[i] else (sum(r[k] ** e for k in kids[i])) ** (1 / e)
    raw = r.copy()
    r = 0.008 + (trunk_r - 0.008) * np.clip((raw - 0.011) / max(raw[0] - 0.011, 1e-6), 0, 1) ** 1.45
    out = []
    # chains
    stack = [i for i in range(n) if par[i] < 0]
    bc = WOOD * np.array([1.25, 1.2, 1.15])
    while stack:
        s = stack.pop()
        ch = [par[s]] if par[s] >= 0 else []
        i = s
        while True:
            ch.append(i)
            if not kids[i]:
                break
            ks = sorted(kids[i], key=lambda k: -r[k])
            stack += ks[1:]
            i = ks[0]
        p, rr = N[ch].copy(), r[ch].copy()
        if par[s] >= 0:
            rr[0] = rr[1]
        if len(p) > 4:
            p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        if LOD["seg"] < 1 and rr[0] < 0.022 / LOD["seg"] ** 0.75 and par[s] >= 0:
            continue
        sg = 14 if rr[0] > 0.12 else (8 if rr[0] > 0.04 else 4)
        if par[s] < 0 and roots:
            z = p[:, 2]
            a = np.linspace(0, TAU, 28, endpoint=False)
            nb = rng.integers(5, 8)
            ph = rng.uniform(0, 6)
            z2 = np.r_[-0.2, 0, 0.1, 0.25, 0.45, 0.75, 1.1, 1.6, z[z > 2.0]]
            px, py, pr = np.interp(z2, z, p[:, 0]), np.interp(z2, z, p[:, 1]), np.interp(z2, z, rr)
            fl = np.exp(-np.clip(z2, 0, None) / 0.55)[:, None]
            lob = np.abs(np.cos(a * nb / 2 + ph + 0.4 * np.sin(a)))[None] ** 2.2
            R = pr[:, None] * (1 + fl * (0.35 + 2.4 * lob)) * (1 + 0.07 * noise3(np.stack(np.broadcast_arrays(np.cos(a)[None] * 2, np.sin(a)[None] * 2, z2[:, None] * 0.8), -1)))
            P = np.stack([px[:, None] + R * np.cos(a), py[:, None] + R * np.sin(a), np.broadcast_to(z2[:, None], R.shape)], -1)
            out.append(grid(P, close_v=True, uv=np.stack(np.broadcast_arrays(a[None] / TAU, z2[:, None]), -1), m=BARK, c=bc))
        else:
            out.append(tube(p, rr, sg, cap=False, m=BARK, c=bc))
    # leaves
    tips = np.array([i for i in range(n) if raw[i] < 0.0195 and N[i, 2] > trunk_h * 0.9], int)
    d = nrm(N[tips] - N[par[tips]])
    lf = blade(1, leaf_W / leaf_L, 4, 2, leafprof, 0.28, 0.65, 0.0, c0=np.ones(3))
    k = per
    T = np.repeat(d, k, 0)
    B = np.repeat(N[tips], k, 0)
    m = len(T)
    off = rng.uniform(-0.5, 0.55, m)
    az = np.tile(np.arange(k), len(tips)) * 2.39996 + np.repeat(rng.uniform(0, TAU, len(tips)), k)
    ref = nrm(np.cross(T, np.array([0.3, 0.2, 1.0])))
    ref2 = np.cross(T, ref)
    rad = ref * np.cos(az)[:, None] + ref2 * np.sin(az)[:, None]
    dirn = nrm(T * rng.uniform(0.2, 0.9, (m, 1)) + rad + np.array([0, 0, -0.35]) + rng.normal(0, 0.15, (m, 3)))
    pos = B + T * (off * step)[:, None] + rad * rng.uniform(0.0, 0.10, (m, 1))
    hgt = np.clip((pos[:, 2] - trunk_h) / (H - trunk_h), 0, 1)
    tint = np.asarray(col)[None] * rng.uniform(0.7, 1.3, (m, 1)) * (0.8 + 0.5 * hgt[:, None])
    young = rng.uniform(size=m) < 0.10
    tint[young] = tint[young] * np.array([1.9, 1.5, 1.0])
    out.append(stamp(lf, basis(dirn, np.array([0, 0, 1.0]) + rad * 0.5), pos, leaf_L * rng.uniform(0.7, 1.2, m), tint))
    if aerial:
        lowb = np.array([i for i in range(n) if 0.02 < r[i] < 0.12 and trunk_h * 1.0 < N[i, 2] < trunk_h + 3])
        for i in rng.choice(lowb, min(aerial, len(lowb)), replace=False):
            z = np.linspace(N[i, 2], rng.uniform(0, N[i, 2] * 0.55), 12)
            w = np.cumsum(rng.normal(0, 0.025, (12, 2)), 0)
            out.append(tube(np.c_[N[i, 0] + w[:, 0], N[i, 1] + w[:, 1], z], rng.uniform(0.006, 0.022), 5, cap=False, m=BARK, c=WOOD * 1.4))
    return merge(out)


def bamboo(rng, n=16, H=8.5, R=0.7):
    out, Rm, P, S, C = [], [], [], [], []
    for i in range(n):
        h = H * rng.uniform(0.7, 1.05)
        a, rr = rng.uniform(0, TAU), R * np.sqrt(rng.uniform())
        p = arc(h, 1.53, rng.uniform(0.25, 0.7), 30, 2.4, az=a) + np.array([rr * np.cos(a), rr * np.sin(a), 0])
        tt = np.linspace(0, 1, 30)
        rad = 0.036 * (1 - 0.75 * tt) * (1 + 0.10 * (np.arange(30) % 2 == 0))
        out.append(tube(p, rad, 8, cap=False, m=STEM, c=np.array([0.13, 0.22, 0.045]) * rng.uniform(0.8, 1.25)))
        for j in range(9, 30):
            for b in range(2):
                az = rng.uniform(0, TAU)
                bl = rng.uniform(0.5, 1.1) * (1.15 - 0.5 * tt[j])
                q = arc(bl, 0.6, 1.1, 6, az=az) + p[j]
                out.append(tube(q, 0.003, 3, cap=False, m=STEM, c=STEMG))
                k = 11
                u = np.linspace(0.25, 1, k)
                P.append(np.stack([np.interp(u, np.linspace(0, 1, 6), q[:, c]) for c in range(3)], -1))
                aa = az + rng.normal(0, 0.7, k)
                Rm.append(basis(np.stack([np.cos(aa), np.sin(aa), rng.uniform(-0.9, -0.1, k)], -1), (0, 0, 1.0)))
                S.append(rng.uniform(0.15, 0.26, k))
                C.append(FRESH[None] * rng.uniform(0.8, 1.35, (k, 1)))
    lf = blade(1, 0.13, 3, 2, "lance", 0.2, 0.5, c0=np.ones(3))
    out.append(stamp(lf, np.concatenate(Rm), np.concatenate(P), np.concatenate(S), np.concatenate(C)))
    return merge(out)


def library(only=None):
    """name -> list of variants."""
    r = np.random.default_rng
    L = {}
    if only == "tree":
        return {"tree": _trees(r)}
    L["tree_fern"] = [tree_fern(r(1), 4.2, 24, 2.9), tree_fern(r(2), 2.4, 22, 2.6)]
    L["palm"] = [palm(r(3), 9.0), palm(r(4), 6.2, 13, 3.0, 0.6), palm(r(5), 2.2, 13, 2.6, 0.3, FRESH * 0.8)]
    L["fan_palm"] = [fan_palm(r(6)), fan_palm(r(7), 11, 1.0)]
    L["banana"] = [banana(r(8)), banana(r(9), 8, 2.0, 1.9, 0.52, MIDG * 1.3)]
    L["monstera"] = [monstera(r(10)), monstera(r(11), 12, 0.7, 0.5)]
    L["alocasia"] = [alocasia(r(12)), alocasia(r(13), 7, 0.95, 0.7, LIME * 0.75)]
    L["birdnest"] = [birdnest(r(14)), birdnest(r(15), 26, 0.75, FRESH * 1.2)]
    L["fern"] = [fern(r(16)), fern(r(17), 22, 0.65, LIME * 0.7)]
    L["calathea"] = [calathea(r(18)), calathea(r(19), 26, 0.3, 0.26, LIME * 0.9, 0.55), calathea(r(20), 20, 0.5, 0.42, DEEP * 1.5, 0.36)]
    L["groundcover"] = [groundcover(r(21)), groundcover(r(22), 230, 0.45, 0.085, LIME * 0.7), groundcover(r(23), 150, 0.42, 0.13, BLUEG * 1.3)]
    L["grass"] = [grass(r(24), 110, spread=0.15), grass(r(25), 84, 0.7, 0.014, FRESH, 0.16, 1.9)]
    L["orchid"] = [orchid(r(26)), orchid(r(27), 4, (0.72, 0.16, 0.42), (0.75, 0.55, 0.1))]
    L["anthurium"] = [anthurium(r(28)), anthurium(r(29), 14, (0.80, 0.52, 0.46))]
    L["heliconia"] = [heliconia(r(30))]
    L["bromeliad"] = [bromeliad(r(31)), bromeliad(r(32), (0.85, 0.28, 0.02), FRESH)]
    L["vine"] = [vine(r(33), 2.4, 16, 0.55, 0.08), vine(r(34), 1.3, 18, 0.55, 0.062, LIME * 0.7, 20), vine(r(35), 4.4, 13, 0.55, 0.09, MIDG * 1.1, 15)]
    L["tillandsia"] = [tillandsia(r(36), 1.8, 110, 0.2)]
    L["lily_pad"] = [lily_pad(r(37)), lily_pad(r(38), 0.5, FRESH * 0.8)]
    L["lotus"] = [lotus(r(39)), lotus(r(40), (0.85, 0.80, 0.70))]
    L["bamboo"] = [bamboo(r(41))]
    L["tree"] = _trees(r)
    return L


def _trees(r):
    return [canopy_tree(r(42), 15, 6.0, (5.4, 5.4, 4.2), 13, 2600, 0.30, 0.25, 0.10, 24, aerial=30),
                 canopy_tree(r(43), 11.5, 4.2, (4.1, 4.1, 3.4), 11, 1900, 0.20, 0.18, 0.09, 26, FRESH * 0.75, leafprof="oval"),
                 canopy_tree(r(44), 7.5, 2.6, (2.9, 2.9, 2.4), 9, 1300, 0.105, 0.15, 0.075, 26, FRESH * 0.95, multi=3, roots=False, leafprof="oval")]
