"""Rainlight - planting design. Species are laid out in drifts, by storey, light and moisture."""
import numpy as np
from .core import *
from .site_plan import *
from . import landscape

# clearance radius used against paths and water (metres)
RAD = dict(tree=0.5, palm=0.5, tree_fern=0.45, bamboo=1.0, banana=0.9, fan_palm=1.0, monstera=0.9, alocasia=0.85, birdnest=0.7, fern=0.55, calathea=0.5,
           groundcover=0.40, grass=0.25, orchid=0.3, anthurium=0.45, heliconia=0.8, bromeliad=0.33, vine=0.2, tillandsia=0.2, lily_pad=0.8, lotus=0.2)


class Plan:
    def __init__(self):
        self.d = {}

    def put(self, name, pos, yaw=None, scale=1.0, vid=0, R=None, rng=None):
        pos = np.atleast_2d(np.asarray(pos, float))
        n = len(pos)
        if n == 0:
            return
        if R is None:
            R = rotz(np.broadcast_to(np.asarray(yaw, float), (n,)))
        self.d.setdefault(name, []).append((pos, np.broadcast_to(R, (n, 3, 3)).copy(), np.broadcast_to(np.asarray(scale, float), (n,)).copy(), np.broadcast_to(np.asarray(vid, int), (n,)).copy()))

    def done(self):
        return {k: tuple(np.concatenate([x[i] for x in v]) for i in range(4)) for k, v in self.d.items()}


def poisson(P, rad, seed=0):
    """Greedy blue-noise thinning."""
    from scipy.spatial import cKDTree
    P = np.asarray(P, float)
    t = cKDTree(P)
    rad = np.broadcast_to(rad, (len(P),))
    alive = np.ones(len(P), bool)
    nb = t.query_ball_point(P, rad)
    for i in range(len(P)):
        if alive[i]:
            for j in nb[i]:
                if j > i:
                    alive[j] = False
    return alive


def tilt(yaw, rng, amt=0.08):
    n = len(yaw)
    up = nrm(np.c_[rng.normal(0, amt, (n, 2)), np.ones(n)])
    f = np.stack([-np.sin(yaw), np.cos(yaw), 0 * yaw], -1)
    f = nrm(f - up * (f * up).sum(1, keepdims=True))
    return basis(f, up)


# hand placed heroes: x, y, variant, scale
TREES = [(-25.5, -12.0, 0, 1.02), (18.6, -8.5, 0, 1.12), (4.6, 17.6, 1, 1.02), (-15.0, 23.0, 1, 0.92), (13.5, -19.5, 1, 1.05), (-13.8, -24.5, 1, 0.95), (20.5, 6.0, 1, 1.15),
         (-33.5, 3.8, 2, 1.0), (13.4, 14.2, 2, 1.0), (8.6, -23.8, 2, 1.0), (-31.0, -8.0, 2, 1.1), (23.0, -1.0, 2, 1.15), (-3.0, 20.6, 2, 0.95)]
PALMS = [(-20.5, -8.4, 0, 1.0), (-29.5, -5.4, 0, 1.25), (15.0, -11.5, 0, 1.15), (17.2, 1.5, 0, 1.3), (11.6, 7.0, 1, 1.1), (-10.8, 17.5, 1, 1.0), (-2.4, -23.6, 1, 0.95), (10.4, -14.6, 1, 1.1), (-22.5, -14.2, 1, 1.1),
         (1.0, 18.2, 0, 1.0), (22.6, -7.0, 0, 1.1), (-17.0, -19.0, 0, 1.0), (16.0, 9.5, 0, 1.1), (-31.5, 6.0, 0, 1.1), (21.5, -13.0, 1, 1.2), (4.5, -26.2, 2, 1.0), (-28.0, -14.5, 0, 1.1)]
FERNS = [(-18.6, -7.0, 0, 1.0), (-21.6, -1.4, 1, 1.0), (-27.8, 1.4, 0, 0.58), (-30.8, 8.0, 1, 1.05), (-16.5, 21.0, 0, 1.05), (-8.2, 15.0, 1, 1.0), (0.4, 11.2, 1, 0.95), (6.2, 9.4, 0, 0.95), (10.4, 4.8, 1, 0.9),
         (10.3, -3.4, 1, 1.0), (9.0, -9.8, 0, 1.0), (3.6, -15.8, 1, 0.85), (-12.6, -13.9, 1, 0.9), (-24.0, -9.4, 0, 1.1), (15.6, -3.2, 0, 1.1), (17.8, -14.6, 0, 1.15), (6.6, 13.5, 1, 1.0), (-33.6, -3.8, 0, 1.0), (-16.4, -21.6, 0, 1.0), (13.0, -24.0, 0, 1.0)]


def plan(cams=(), views=()):
    rng = np.random.default_rng(2024)
    P = Plan()
    cams = np.asarray(cams, float).reshape(-1, 3)

    def clear(q, r):
        """keep camera positions free"""
        q = np.atleast_2d(q)
        ok = np.ones(len(q), bool)
        for c in cams:
            ok &= ~((np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]) < r + 0.9) & (q[:, 2] < c[2] + 0.6) & (q[:, 2] > c[2] - 6.5))
        if r > 0.65:                    # nothing tall straight in front of the lens
            for c, d in zip(cams, views):
                d = np.asarray(d, float)[:2] / np.hypot(d[0], d[1])
                v = q[:, :2] - c[:2]
                f, s = v @ d, np.abs(v[:, 0] * d[1] - v[:, 1] * d[0])
                ok &= ~((f > 0) & (f < 7.0) & (s < 0.55 * f + r) & (np.abs(q[:, 2] - c[2]) < 5.0))
        return ok

    # ------------------------------------------------ ground: heroes
    for name, lst in (("tree", TREES), ("palm", PALMS), ("tree_fern", FERNS)):
        a = np.array(lst)
        z = ground_z(a[:, 0], a[:, 1]) - 0.06
        P.put(name, np.c_[a[:, :2], z], rng.uniform(0, TAU, len(a)), a[:, 3], a[:, 2].astype(int))
    solids = np.array([t[:2] for t in TREES] + [t[:2] for t in PALMS] + [t[:2] for t in FERNS])

    # ------------------------------------------------ ground: drifts
    n = 60000
    q = np.c_[rng.uniform(-42, 34, n), rng.uniform(-34, 32, n)]
    ph = wrap(np.arctan2(q[:, 1], q[:, 0]))
    r = np.hypot(q[:, 0], q[:, 1])
    q = q[(r < R(ph) - np.maximum(depth(0, ph), 0) + 0.15 - 0.5 * (depth(0, ph) < 0.4))]
    dl = poly_sdf(q, LAGOON)
    q, dl = q[dl > 0.35], dl[dl > 0.35]
    dp = np.minimum(line_dist(q, PROMENADE) - 1.75, line_dist(q, EAST_WALK) - 1.45)
    ph = np.arctan2(q[:, 1], q[:, 0])
    k = (dp > 0.12)
    # rock footprint
    rk = (np.abs(ph - FALL_PHI) < D(19)) & (np.hypot(*q.T) > R(ph) - 17.6)
    k &= ~rk
    q, dl, dp = q[k], dl[k], dp[k]
    ds = line_dist(q, solids)
    f1 = fbm(np.c_[q * 0.16, np.zeros(len(q))], 3)
    f2 = fbm(np.c_[q * 0.22 + 40, np.zeros(len(q))], 3)
    f3 = rng.uniform(size=len(q))
    edge_d = np.minimum(dp, dl)

    def layer(species, cond, spacing, scale=(0.85, 1.2), seed=0, sink=0.03, am=0.07):
        idx = np.where(cond)[0]
        if len(idx) == 0:
            return
        idx = idx[poisson(q[idx], spacing)]
        names = species(idx)
        for nm in sorted(set(x[0] for x in names)):
            j = np.array([i for i, x in zip(idx, names) if x[0] == nm])
            v = np.array([x[1] for x in names if x[0] == nm])
            ok = edge_d[j] > RAD[nm] * 0.72
            j, v = j[ok], v[ok]
            pos = np.c_[q[j], ground_z(q[j, 0], q[j, 1]) - sink] if len(j) else np.zeros((0, 3))
            ok = clear(pos, RAD[nm]) if len(j) else np.zeros(0, bool)
            pos, v = pos[ok], v[ok]
            P.put(nm, pos, scale=rng.uniform(*scale, len(pos)), vid=v, R=tilt(rng.uniform(0, TAU, len(pos)), rng, am))

    def tall(idx):
        o = []
        for i in idx:
            a, b = f1[i], f3[i]
            if a > 0.12:
                o.append(("banana", int(b < 0.4)))
            elif a < -0.16:
                o.append(("heliconia", 0) if b < 0.35 else ("fan_palm", int(b < 0.6)))
            else:
                o.append(("fan_palm", 0) if b < 0.25 else (("palm", 2) if b < 0.50 else ("alocasia", int(b < 0.62))))
        return o

    def mid(idx):
        o = []
        for i in idx:
            a, b, c = f1[i], f2[i], f3[i]
            if b > 0.14:
                o.append(("monstera", int(c < 0.5)))
            elif b < -0.18:
                o.append(("birdnest", int(c < 0.5)))
            elif a > 0.05:
                o.append(("alocasia", int(c < 0.45)))
            else:
                o.append(("fern", int(c < 0.3)) if c < 0.7 else ("calathea", 2))
        return o

    def low(idx):
        o = []
        for i in idx:
            a, b, c = f1[i], f2[i], f3[i]
            if c < 0.055:
                o.append(("orchid", int(a > 0)))
            elif c < 0.10:
                o.append(("bromeliad", int(b > 0)))
            elif b > 0.12:
                o.append(("calathea", 0 if c < 0.7 else 1))
            elif b < -0.12:
                o.append(("fern", int(c < 0.6)))
            elif a > 0.16:
                o.append(("anthurium", int(c < 0.35)))
            else:
                o.append(("calathea", 1 if c < 0.6 else 2) if c < 0.75 else ("birdnest", 1))
        return o

    def carpet(idx):
        o = []
        for i in idx:
            b, c = f2[i], f3[i]
            if c < 0.24:
                o.append(("grass", int(b > 0)))
            else:
                o.append(("groundcover", 1 if b > 0.12 else (2 if b < -0.12 else 0)))
        return o

    layer(tall, (edge_d > 1.1) & (ds > 1.1), 2.5, (0.85, 1.2))
    layer(mid, (edge_d > 0.55) & (ds > 0.5), 1.18, (0.85, 1.3))
    layer(low, (edge_d > 0.28) & (ds > 0.35), 0.66, (0.85, 1.35))
    layer(carpet, (edge_d > 0.15) & (ds > 0.2), 0.36, (0.85, 1.4), am=0.12)

    # ------------------------------------------------ terraces
    for l, z in enumerate(LEVELS):
        a = np.arange(TERR[0], TERR[1], 0.0002)
        a = a[depth(l, a) > 2.6]
        L = np.r_[0, np.cumsum(np.hypot(np.diff(edge(l, a) * np.cos(a)), np.diff(edge(l, a) * np.sin(a))))]
        rock = lambda ph: np.abs(ph - FALL_PHI) < D(STEPS_W[min(l + 1, 6)] - 1.0)

        def along(step, jit=0.3):
            s = np.arange(0.4, L[-1] - 0.4, step)
            s = s + rng.uniform(-jit, jit, len(s)) * step
            p = np.interp(s, L, a)
            return p[~rock(p)]

        # cascading curtain over the fascia, in long drifts of density
        p = along(0.21)
        g = fbm(np.c_[p * 9, np.full(len(p), l * 3.7), np.zeros(len(p))], 2)
        p, g = p[g > -0.30], g[g > -0.30]
        lng = g > 0.04
        v = np.where(lng, np.where(rng.uniform(size=len(p)) < 0.55, 2, 0), np.where(rng.uniform(size=len(p)) < 0.5, 1, 0))
        rr = edge(l, p) - 0.30 - rng.uniform(0, 0.12, len(p))
        P.put("vine", pol(rr, p, z + 0.60), p - np.pi / 2 + rng.normal(0, 0.12, len(p)), rng.uniform(0.7, 1.12, len(p)) * (0.78 + 0.7 * np.clip(g + 0.2, 0, 0.6)), v)
        # planter shrubs
        p = along(0.42)
        g = fbm(np.c_[p * 7, np.full(len(p), l * 2.1 + 9), np.zeros(len(p))], 2)
        c = rng.uniform(size=len(p))
        for nm, v, m, s in (("fern", 0, (g > 0.05) & (c < 0.6), 1.05), ("birdnest", 0, (g > 0.05) & (c >= 0.6), 0.9), ("calathea", 0, (g <= 0.05) & (g > -0.12) & (c < 0.5), 1.2), ("calathea", 1, (g <= 0.05) & (g > -0.12) & (c >= 0.5), 1.3),
                            ("alocasia", 1, (g <= -0.12) & (c < 0.35), 0.85), ("monstera", 1, (g <= -0.12) & (c >= 0.35) & (c < 0.75), 0.95), ("anthurium", int(l % 2), (g <= -0.12) & (c >= 0.75), 1.1)):
            k = m
            P.put(nm, pol(edge(l, p[k]) + rng.uniform(0.25, 0.8, k.sum()), p[k], z + 0.45), scale=s * rng.uniform(0.8, 1.2, k.sum()), vid=v, R=tilt(rng.uniform(0, TAU, k.sum()), rng, 0.15))
        p = along(0.30)
        P.put("groundcover", pol(edge(l, p) + rng.uniform(0.15, 0.95, len(p)), p, z + 0.46), scale=rng.uniform(0.8, 1.15, len(p)), vid=rng.integers(0, 3, len(p)), R=tilt(rng.uniform(0, TAU, len(p)), rng, 0.15))
        # specimen plants in the planter and on the terrace
        p = along(4.3, 0.35)
        c = rng.integers(0, 4, len(p))
        for nm, v, k, s in (("tree_fern", 1, 0, 0.92), ("palm", 2, 1, 0.95), ("banana", 1, 2, 0.95), ("fan_palm", 0, 3, 1.15)):
            j = c == k
            pos = pol(edge(l, p[j]) + 0.55, p[j], z + 0.42)
            P.put(nm, pos, rng.uniform(0, TAU, j.sum()), s * rng.uniform(0.85, 1.1, j.sum()), v)
        if l == 4:
            p = along(8.5, 0.3)
            P.put("tree", pol(edge(l, p) + 2.6, p, z), rng.uniform(0, TAU, len(p)), rng.uniform(0.55, 0.66, len(p)), 2)
        # back-of-terrace planting
        p = along(3.4, 0.4)
        k = depth(l, p) > 5
        p = p[k]
        c = rng.integers(0, 3, len(p))
        for nm, v, k, s in (("banana", 1, 0, 0.9), ("fan_palm", 0, 1, 1.1), ("palm", 2, 2, 0.9)):
            j = c == k
            P.put(nm, pol(R(p[j]) - 1.25, p[j], z), rng.uniform(0, TAU, j.sum()), s * rng.uniform(0.85, 1.1, j.sum()), v)
        # silver moss under the slab edge
        p = along(3.0, 0.45)
        P.put("tillandsia", pol(edge(l, p) + rng.uniform(0.3, 0.9, len(p)), p, z - 0.64), rng.uniform(0, TAU, len(p)), rng.uniform(0.5, 1.0, len(p)), 0)

    # ------------------------------------------------ living walls behind the terraces
    from .architecture import living_wall
    for i, zb in enumerate([0.0] + LEVELS):
        m = 5200
        a = rng.uniform(TERR[0] + D(5), TERR[1] - D(4), m)
        a = a[living_wall(i, a)]
        zt = np.full(len(a), LEVELS[i] - 0.7) if i < 5 else Zr(a) - 0.8
        z = zb + 0.25 + rng.uniform(0, 1, len(a)) * (zt - zb - 0.4)
        k = poisson(np.c_[a * R(a), z], 0.56)
        a, z = a[k], z[k]
        inw = pol(-np.ones(len(a)), a, 0.0)
        face = nrm(inw + np.array([0, 0, 0.35]) + rng.normal(0, 0.12, (len(a), 3)))
        dn = np.cross(np.stack([-np.sin(a), np.cos(a), 0 * a], -1), face)
        Rm = basis(dn, face)
        pos = pol(R(a) - 0.24, a, z)
        f = fbm(np.c_[a * 9, z * 0.45, np.full(len(a), i * 3.0)], 2) + rng.normal(0, 0.08, len(a))
        for nm, v, lo, hi, s in (("groundcover", 1, -9, -0.10, 1.75), ("fern", 0, -0.10, 0.02, 0.95), ("groundcover", 0, 0.02, 0.12, 1.75), ("calathea", 0, 0.12, 0.20, 1.35), ("groundcover", 2, 0.20, 9, 1.8)):
            j = (f >= lo) & (f < hi)
            P.put(nm, pos[j], scale=s * rng.uniform(0.85, 1.2, j.sum()), vid=v, R=Rm[j])

    # ------------------------------------------------ cliff ledges
    _, ledges = landscape.cliff()
    for a, r, z, k, is_top in ledges:
        n = 26 if is_top else 7
        i = rng.integers(4, len(a) - 4, n)
        d = np.abs(a[i] - FALL_PHI) / D(1)
        ok = (d > (6.0 if k in (2, 6) else 4.4)) & (rng.uniform(size=n) < 0.95)
        for dp in (-6.6, 6.9, -8.6, 9.6, -10.2, 10.8, -5.6):
            ok &= np.abs((a[i] - FALL_PHI) / D(1) - dp) > 1.7
        i = i[ok]
        inn = rng.uniform(0.15, 1.3 if is_top else 0.35, len(i))
        pos = pol(r[i] + inn, a[i], z + 0.02)
        c = rng.uniform(size=len(i))
        yaw = a[i] - np.pi / 2
        for nm, v, lo, hi, s in (("fern", 0, 0, 0.34, 1.0), ("birdnest", 0, 0.34, 0.5, 0.9), ("fern", 1, 0.5, 0.62, 1.1), ("calathea", 1, 0.62, 0.70, 1.0), ("groundcover", 0, 0.70, 1.0, 1.2)):
            j = (c >= lo) & (c < hi)
            P.put(nm, pos[j], scale=s * rng.uniform(0.6, 1.15, j.sum()), vid=v, R=tilt(rng.uniform(0, TAU, j.sum()), rng, 0.25))
        j = rng.uniform(size=len(i)) < (0.75 if is_top else 0.4)
        P.put("vine", pol(r[i][j] - 0.22, a[i][j], z + 0.05), yaw[j], rng.uniform(0.6, 1.1, j.sum()), rng.integers(0, 3, j.sum()))
        if is_top and k in (1, 2, 3, 4):
            for s in (-1, 1):
                ph = FALL_PHI + s * D(STEPS_W[k] * 0.72)
                P.put("tree_fern", pol(float(np.interp(ph, a, r)) + 1.3, ph, z - 0.05), rng.uniform(0, TAU), 0.85, 1)

    # ------------------------------------------------ calyx epiphytes
    KT = 0.56
    n1 = 16
    ws, phs = [], []
    for j in range(2, 400):
        w = j * (TAU / n1) / (2 * KT)
        if w > w_at_z(17):
            break
        for i in range(n1):
            ws.append(w)
            phs.append(TAU * i / n1 + (j % 2) * TAU / n1 / 2)
    ws, phs = np.array(ws), np.array(phs)
    X = shell(ws, phs)
    keep = rng.uniform(size=len(X)) < np.interp(X[:, 2], [0.5, 4, 10, 17], [0.9, 0.62, 0.30, 0.08])
    X, phs = X[keep], phs[keep]
    X += shell_normal(ws[keep], phs) * 0.12
    c = rng.uniform(size=len(X))
    outw = pol(np.ones(len(phs)), phs, 0.0)
    up = nrm(np.array([0, 0, 0.75]) + outw * 0.9)
    f = nrm(np.cross(up, np.stack([-np.sin(phs), np.cos(phs), 0 * phs], -1)))
    Rm = basis(f, up)
    for nm, v, lo, hi, s in (("fern", 0, 0, 0.30, 0.85), ("birdnest", 1, 0.30, 0.48, 0.85), ("bromeliad", 0, 0.48, 0.60, 1.0), ("orchid", 0, 0.60, 0.72, 0.95), ("fern", 1, 0.72, 0.88, 1.0), ("orchid", 1, 0.88, 1.0, 0.95)):
        j = (c >= lo) & (c < hi)
        P.put(nm, X[j], scale=s * rng.uniform(0.7, 1.1, j.sum()), vid=v, R=Rm[j])
    j = rng.uniform(size=len(X)) < 0.5
    P.put("vine", X[j] + outw[j] * 0.1, phs[j] + np.pi / 2, rng.uniform(0.5, 0.9, j.sum()), rng.integers(0, 2, j.sum()))
    a = np.linspace(0, TAU, 34, endpoint=False)
    P.put("fern", pol(np.full(34, 3.85), a, 0.16), rng.uniform(0, TAU, 34), rng.uniform(0.7, 1.05, 34), rng.integers(0, 2, 34))
    P.put("groundcover", pol(np.full(48, 3.8), np.linspace(0, TAU, 48), 0.16), rng.uniform(0, TAU, 48), 1.0, rng.integers(0, 3, 48))

    # ------------------------------------------------ suspended gardens
    for i, (x, y, z, r) in enumerate(SAUCERS):
        c = np.array([x, y, z])
        P.put("tree_fern" if i % 2 == 0 else "palm", c + [0, 0, 0.05], rng.uniform(0, TAU), 0.42 + 0.14 * r if i % 2 == 0 else 0.45 + 0.13 * r, 1 if i % 2 == 0 else 2)
        m = int(26 * r)
        a, q0 = rng.uniform(0, TAU, m), 0.86 * r * np.sqrt(rng.uniform(0.05, 1, m))
        pos = c + pol(q0, a, 0.08)
        cc = rng.uniform(size=m)
        for nm, v, lo, hi, s in (("fern", 0, 0, 0.4, 0.95), ("birdnest", 1, 0.4, 0.5, 0.9), ("calathea", 1, 0.5, 0.65, 1.0), ("groundcover", 1, 0.65, 0.9, 1.0), ("orchid", 0, 0.9, 1.0, 1.0)):
            j = (cc >= lo) & (cc < hi)
            P.put(nm, pos[j], scale=s * rng.uniform(0.75, 1.1, j.sum()), vid=v, R=tilt(rng.uniform(0, TAU, j.sum()), rng, 0.15))
        a = np.arange(0, TAU, 0.42 / r)
        a = a + rng.normal(0, 0.05, len(a))
        P.put("vine", c + pol(np.full(len(a), r + 0.02), a, 0.16), a + np.pi / 2, rng.uniform(0.55, 1.15, len(a)), rng.choice([0, 1, 2, 2], len(a)))
        a = rng.uniform(0, TAU, 5)
        P.put("tillandsia", c + pol(rng.uniform(0, 0.45 * r, 5), a, -0.72), rng.uniform(0, TAU, 5), rng.uniform(0.8, 1.4, 5), 0)
    for r, ph, z in PODS:
        a = rng.uniform(0, TAU, 9)
        P.put("tillandsia", pol(r, ph, z - 0.32) + pol(rng.uniform(0.3, 1.5, 9), a, 0.0), a, rng.uniform(0.6, 1.2, 9), 0)

    # ------------------------------------------------ lagoon
    n = 2600
    q2 = np.c_[rng.uniform(-30, 9, n), rng.uniform(-14, 19.5, n)]
    s = poly_sdf(q2, LAGOON)
    f = fbm(np.c_[q2 * 0.14 + 9, np.zeros(n)], 2)
    fallp = pol(24.0, FALL_PHI)
    ok = (s < -0.95) & (f > -0.02) & (np.hypot(*(q2 - fallp).T) > 7.2) & (np.hypot(*q2.T) > 5.9) & (f > 0.06)
    rkp = (np.abs(np.arctan2(q2[:, 1], q2[:, 0]) - FALL_PHI) < D(20)) & (np.hypot(*q2.T) > R(np.arctan2(q2[:, 1], q2[:, 0])) - 18.6)
    ok &= ~rkp
    for x, y, r in DISCS:
        ok &= np.hypot(q2[:, 0] - x, q2[:, 1] - y) > r + 0.85
    q2 = q2[ok]
    sz = np.where(rng.uniform(size=len(q2)) < 0.45, 0, 1)
    k = poisson(q2, np.where(sz == 0, 1.62, 1.25))
    q2, sz = q2[k], sz[k]
    P.put("lily_pad", np.c_[q2, np.full(len(q2), WATER_Z + 0.012)], rng.uniform(0, TAU, len(q2)), rng.uniform(0.72, 1.02, len(q2)), sz)
    m = rng.uniform(size=len(q2)) < 0.30
    a = rng.uniform(0, TAU, m.sum())
    P.put("lotus", np.c_[q2[m] + 0.86 * np.c_[np.cos(a), np.sin(a)], np.full(m.sum(), WATER_Z + 0.05)], a, rng.uniform(0.9, 1.5, m.sum()), rng.integers(0, 2, m.sum()))
    # marginals
    i = rng.integers(0, len(LAGOON), 150)
    e = LAGOON[i]
    t = nrm(np.roll(LAGOON, -1, 0) - LAGOON)[i]
    nn = np.c_[t[:, 1], -t[:, 0]]
    nn *= np.where(poly_sdf(e + nn * 0.3, LAGOON) < 0, 1, -1)[:, None]
    pos = e + nn * rng.uniform(0.35, 0.8, (len(e), 1))
    g = fbm(np.c_[pos * 0.2, np.full(len(pos), 5.0)], 2)
    pos = pos[g > 0.02]
    P.put("grass", np.c_[pos, np.full(len(pos), WATER_Z - 0.1)], rng.uniform(0, TAU, len(pos)), rng.uniform(1.0, 1.7, len(pos)), 1)

    # ------------------------------------------------ park outside the glass
    from .architecture import POOL, ENTRY
    n = 1500
    a = rng.uniform(0, TAU, n)
    inpool = (a > POOL[0] - D(3)) & (a < POOL[1] + D(3))
    r = R(a) + np.where(inpool, 37.0, 9.0) + rng.uniform(0, 1, n) ** 1.3 * 95
    ok = ~((np.abs(a - ENTRY) < 6.5 / r) & (r < 110))
    pos = pol(r, a, -0.25)[ok]
    k = poisson(pos[:, :2], 7.2)
    pos = pos[k]
    P.put("tree", pos, rng.uniform(0, TAU, len(pos)), rng.uniform(0.7, 1.1, len(pos)), rng.integers(0, 2, len(pos)))
    # low hedging and reeds along the pool
    b = rng.uniform(POOL[0], POOL[1], 520)
    b = b[np.abs(b - ENTRY) > D(5.5)]
    P.put("grass", pol(R(b) + 31.8 + rng.uniform(0, 2.2, len(b)), b, -0.2), rng.uniform(0, TAU, len(b)), rng.uniform(1.0, 1.9, len(b)), 1)

    d = P.done()
    # camera clearance for everything free standing
    for nm in list(d):
        p, Rm, s, v = d[nm]
        rad = {"tree": 0.8, "palm": 0.8, "tree_fern": 1.7, "banana": 1.8}.get(nm, RAD[nm])
        ok = clear(p, rad)
        d[nm] = (p[ok], Rm[ok], s[ok], v[ok])
    return d


STEPS_W = [s[3] for s in landscape.STEPS]


def stones():
    """Boulders and shore pebbles: pos, R, scale(3), variant."""
    rng = np.random.default_rng(31)
    pos, sc, vid = [], [], []
    i = np.arange(0, len(LAGOON), 2)
    for k in i:
        for _ in range(3):
            j = rng.normal(0, 0.45, 2)
            p = LAGOON[k] + j
            s = poly_sdf(p[None], LAGOON)[0]
            if abs(s) < 0.30 or min(np.hypot(p[0] - d[0], p[1] - d[1]) - d[2] for d in DISCS) < 0.3:
                continue
            dp = min(line_dist(p[None], PROMENADE)[0] - 1.8, line_dist(p[None], EAST_WALK)[0] - 1.5)
            z = rng.gamma(2.2, 0.11) + 0.08
            if s > 0 and dp < z + 0.1:
                continue
            pos.append([p[0], p[1], (WATER_Z - 0.55 if s < 0 else float(ground_z(p[0], p[1]))) + z * 0.2])
            sc.append(z * (1.7 if s < 0 else 1.0))
            vid.append(rng.integers(0, 6))
    # cliff toe
    for _ in range(130):
        a = FALL_PHI + D(rng.uniform(-21, 21))
        if abs(a - FALL_PHI) < D(6.5):
            continue
        r = float(R(a)) - 17.6 * max(0, 1 - abs((a - FALL_PHI) / D(19)) ** 3.2) ** 0.6 - rng.uniform(-1.2, 1.4)
        if r > R(a) - 1:
            continue
        z = rng.gamma(2.6, 0.22) + 0.15
        pos.append([r * np.cos(a), r * np.sin(a), -0.35 + z * 0.15])
        sc.append(z)
        vid.append(rng.integers(0, 6))
    # berm outcrops
    for _ in range(170):
        p = np.array([rng.uniform(-36, 26), rng.uniform(-30, 24)])
        ph = wrap(np.arctan2(p[1], p[0]))
        if np.hypot(*p) > R(ph) - max(depth(0, ph), 0) - 1.2 or poly_sdf(p[None], LAGOON)[0] < 0.6:
            continue
        z = rng.gamma(2.4, 0.20) + 0.12
        if min(line_dist(p[None], PROMENADE)[0] - 1.9, line_dist(p[None], EAST_WALK)[0] - 1.6) < z:
            continue
        pos.append([p[0], p[1], float(ground_z(p[0], p[1])) + z * 0.12])
        sc.append(z)
        vid.append(rng.integers(0, 6))
    pos, sc = np.array(pos), np.array(sc)
    n = len(pos)
    yaw = rng.uniform(0, TAU, n)
    return pos, tilt(yaw, rng, 0.25), np.c_[sc, sc * rng.uniform(0.8, 1.1, n), sc * rng.uniform(0.7, 1.1, n)], np.array(vid)


def visitors():
    """x, y, z, yaw, variant"""
    rng = np.random.default_rng(8)
    V = []

    def at(p, z, yaw, v):
        V.append((p[0], p[1], z, yaw, v))

    look = lambda p, q: np.arctan2(q[1] - p[1], q[0] - p[0]) - np.pi / 2
    f = pol(24, FALL_PHI)
    c = (0, 0)
    at((-9.4, -4.3), 0.12, look((-9.4, -4.3), f), 0)
    at((-8.4, -3.6), 0.12, look((-8.4, -3.6), f), 6)
    at((-11.9, 0.3), 0.12, look((-11.9, 0.3), f), 2)
    at((-6.0, -11.8), 0.12, look((-6.0, -11.8), (-9.4, -8.2)), 3)
    at((-10.3, 4.2), 0.12, look((-10.3, 4.2), f), 4)
    at((-10.95, 4.6), 0.12, look((-10.95, 4.6), f), 9)
    for i, off, d, v in ((30, 0.6, 1, 1), (33, -0.3, 1, 7), (58, 0.8, -1, 5), (84, -0.9, 1, 3), (86, -0.2, 1, 8), (112, 0.6, -1, 1), (140, -0.5, 1, 7), (166, 0.4, -1, 5)):
        t = nrm(PROMENADE[i + 1] - PROMENADE[i]) * d
        p = PROMENADE[i] + np.array([-t[1], t[0]]) * off
        at(p, 0.075, np.arctan2(t[1], t[0]) - np.pi / 2, v)
    for i, off, d, v in ((50, 0.4, 1, 5), (86, -0.5, -1, 1), (90, 0.3, -1, 3), (132, 0.4, 1, 7), (165, -0.3, 1, 6)):
        t = nrm(EAST_WALK[i + 1] - EAST_WALK[i]) * d
        p = EAST_WALK[i] + np.array([-t[1], t[0]]) * off
        at(p, 0.075, np.arctan2(t[1], t[0]) - np.pi / 2, v)
    t, s, u = path_frames(SKYWALK)
    for i, off, d, v in ((70, 0.4, 1, 1), (96, -0.6, 1, 3), (99, 0.1, 1, 5), (140, 0.9, 0, 0), (178, -0.3, -1, 7), (205, 0.9, 0, 4), (208, 0.9, 0, 6), (236, 0.0, 1, 3), (262, 0.9, 0, 2), (300, 0.3, 1, 1), (304, -0.4, 1, 8), (345, -0.2, -1, 5)):
        p = SKYWALK[i] + s[i] * off * (1 if s[i, :2] @ SKYWALK[i, :2] > 0 else -1)
        yaw = np.arctan2(t[i, 1], t[i, 0]) - np.pi / 2 + (np.pi if d < 0 else 0)
        if d == 0:
            yaw = np.arctan2(p[1], p[0]) - np.pi / 2
        at(p, SKYWALK[i, 2] + 0.10, yaw, v)
    for l, z in enumerate(LEVELS):
        for _ in range(15):
            ph = rng.uniform(D(6), D(196))
            if depth(l, ph) < 4 or abs(ph - FALL_PHI) < D(16):
                continue
            rr = edge(l, ph) + rng.choice([1.62, 1.62, 3.2, 4.0])
            yaw = ph + np.pi / 2 + rng.normal(0, 0.3) if rr < edge(l, ph) + 2 else rng.uniform(0, TAU)
            at(pol(rr, ph), z, yaw, int(rng.integers(0, 9)))
    return np.array(V)
