"""Rainlight - geometry kernel.

Everything in the project is generated as plain numpy meshes first, so the same
geometry can be sent to Blender (path tracing) and to the web explorer.
Units are metres, Z is up.
"""
import numpy as np

TAU = np.pi * 2

# Level of detail for the real-time build: `seg` thins curve/tube resolution, `keep` thins stamped leaves
# (survivors grow so the crown keeps its visual mass). 1/1 = full path-tracing quality.
LOD = {"seg": 1.0, "keep": 1.0, "min_stamp": 60, "count": 1.0}


class lod:
    def __init__(self, seg, keep, min_stamp=60, count=1.0):
        self.new = {"seg": seg, "keep": keep, "min_stamp": min_stamp, "count": count}

    def __enter__(self):
        self.old = dict(LOD)
        LOD.update(self.new)

    def __exit__(self, *a):
        LOD.update(self.old)


class Mesh:
    """Vertices, quad/tri faces (tri = 4th index -1), per-vertex uv + colour, per-face material."""
    __slots__ = ("v", "f", "uv", "c", "m", "smooth")

    def __init__(self, v, f, uv=None, c=None, m=0, smooth=True):
        self.v = np.asarray(v, np.float32).reshape(-1, 3)
        f = np.asarray(f, np.int64)
        if f.size == 0:
            f = np.zeros((0, 4), np.int64)
        if f.shape[1] == 3:
            f = np.c_[f, np.full(len(f), -1)]
        self.f = f
        n = len(self.v)
        self.uv = np.zeros((n, 2), np.float32) if uv is None else np.asarray(uv, np.float32).reshape(-1, 2)
        if c is None:
            self.c = np.ones((n, 3), np.float32)
        else:
            self.c = np.broadcast_to(np.asarray(c, np.float32), (n, 3)).copy()
        self.m = np.full(len(f), m, np.int32) if np.isscalar(m) else np.asarray(m, np.int32)
        self.smooth = np.full(len(f), smooth, bool) if np.isscalar(smooth) else np.asarray(smooth, bool)

    def copy(self):
        return Mesh(self.v.copy(), self.f.copy(), self.uv.copy(), self.c.copy(), self.m.copy(), self.smooth.copy())

    def moved(self, t=(0, 0, 0), R=None, s=1.0):
        o = self.copy()
        v = o.v * np.asarray(s, np.float32)
        if R is not None:
            v = v @ np.asarray(R, np.float32).T
        o.v = (v + np.asarray(t, np.float32)).astype(np.float32)
        return o

    def tint(self, c):
        o = self.copy()
        o.c = o.c * np.asarray(c, np.float32)
        return o

    def mat(self, m):
        o = self.copy()
        o.m[:] = m
        return o

    @property
    def tris(self):
        return int((self.f[:, 3] < 0).sum() + 2 * (self.f[:, 3] >= 0).sum())


def merge(ms):
    ms = [m for m in ms if m is not None and len(m.v)]
    if not ms:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 4)))
    off = np.cumsum([0] + [len(m.v) for m in ms[:-1]])
    f = np.concatenate([np.where(m.f >= 0, m.f + o, -1) for m, o in zip(ms, off)])
    return Mesh(np.concatenate([m.v for m in ms]), f, np.concatenate([m.uv for m in ms]),
                np.concatenate([m.c for m in ms]), np.concatenate([m.m for m in ms]),
                np.concatenate([m.smooth for m in ms]))


def stamp(base, R, t, s=1.0, tint=None):
    """Bake n copies of `base`. R (n,3,3), t (n,3), s scalar|(n,)|(n,3), tint (n,3)."""
    n = len(t)
    if n == 0:
        return merge([])
    s = np.asarray(s, float)
    if LOD["keep"] < 1 and n > LOD["min_stamp"]:
        k = max(int(n * LOD["keep"]), LOD["min_stamp"])
        i = np.sort(np.random.default_rng(n).permutation(n)[:k])
        g = (n / k) ** 0.5
        s = (s if s.ndim == 0 else s[i]) * g
        R, t, n = np.asarray(R)[i], np.asarray(t)[i], k
        tint = None if tint is None else np.asarray(tint)[i]
    if s.ndim == 0:
        s = np.full((n, 3), float(s))
    elif s.ndim == 1:
        s = np.repeat(s[:, None], 3, 1)
    v = base.v[None] * s[:, None, :]
    v = np.einsum("nij,nkj->nki", R, v) + np.asarray(t)[:, None, :]
    k = len(base.v)
    f = np.where(base.f[None] >= 0, base.f[None] + (np.arange(n) * k)[:, None, None], -1).reshape(-1, 4)
    c = np.repeat(base.c[None], n, 0)
    if tint is not None:
        c = c * np.asarray(tint)[:, None, :]
    return Mesh(v.reshape(-1, 3), f, np.tile(base.uv, (n, 1)), c.reshape(-1, 3), np.tile(base.m, n),
                np.tile(base.smooth, n))


# ------------------------------------------------------------------ vectors
def nrm(a, axis=-1):
    a = np.asarray(a, float)
    return a / np.maximum(np.linalg.norm(a, axis=axis, keepdims=True), 1e-9)


def basis(y, z):
    """Rotation matrices whose +Y maps to y and whose +Z is as close as possible to z."""
    y = nrm(y)
    x = nrm(np.cross(y, z))
    zz = np.cross(x, y)
    return np.stack([x, y, zz], -1)


def rotz(a):
    a = np.asarray(a, float)
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, i], -1)], -2)


def rotx(a):
    a = np.asarray(a, float)
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([i, o, o], -1), np.stack([o, c, -s], -1), np.stack([o, s, c], -1)], -2)


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ surfaces
def grid(P, close_u=False, close_v=False, uv=None, m=0, c=None, smooth=True, flip=False):
    """P[u, v, 3] -> quad grid."""
    P = np.asarray(P, float)
    nu, nv = P.shape[:2]
    iu = np.arange(nu if close_u else nu - 1)
    iv = np.arange(nv if close_v else nv - 1)
    a, b = np.meshgrid(iu, iv, indexing="ij")
    a2, b2 = (a + 1) % nu, (b + 1) % nv
    f = np.stack([a * nv + b, a2 * nv + b, a2 * nv + b2, a * nv + b2], -1).reshape(-1, 4)
    if flip:
        f = f[:, ::-1]
    if uv is None:
        U, V = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
        uv = np.stack([V, U], -1)
    return Mesh(P.reshape(-1, 3), f, np.asarray(uv).reshape(-1, 2),
                None if c is None else (c if np.ndim(c) < 3 else np.reshape(c, (-1, 3))), m, smooth)


def path_frames(p, up=(0, 0, 1), closed=False):
    p = np.asarray(p, float)
    if closed:
        t = nrm(np.roll(p, -1, 0) - np.roll(p, 1, 0))
    else:
        t = nrm(np.gradient(p, axis=0))
    up = np.asarray(up, float)
    up = np.broadcast_to(up, p.shape)
    s = np.cross(t, up)
    bad = np.linalg.norm(s, axis=1) < 1e-3
    if bad.any():
        s[bad] = np.cross(t[bad], np.array([1.0, 0.02, 0.0]))
    s = nrm(s)
    for i in range(1, len(s)):      # stop frames flipping
        if s[i] @ s[i - 1] < 0:
            s[i] *= -1
    n = np.cross(s, t)
    return t, s, n


def tube(p, r, seg=8, closed=False, cap=True, m=0, c=None, vscale=1.0, up=(0, 0, 1)):
    p = np.asarray(p, float)
    r = np.broadcast_to(np.asarray(r, float), (len(p),))
    if LOD["seg"] < 1:
        k = max(int(round(len(p) * LOD["seg"])), min(3, len(p)) if LOD["seg"] > 0.3 else 2)
        i = np.unique(np.linspace(0, len(p) - 1, k).round().astype(int))
        p, r = p[i], r[i]
        c = np.asarray(c)[i] if c is not None and np.ndim(c) == 2 else c
        seg = max(int(round(seg * LOD["seg"])), 3)
    t, s, n = path_frames(p, up, closed)
    a = np.linspace(0, TAU, seg, endpoint=False)
    ring = np.cos(a)[None, :, None] * s[:, None] + np.sin(a)[None, :, None] * n[:, None]
    P = p[:, None] + ring * r[:, None, None]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    U = np.stack(np.broadcast_arrays((a / TAU)[None, :], (L * vscale)[:, None]), -1)
    cc = None if c is None else (np.repeat(np.asarray(c)[:, None], seg, 1) if np.ndim(c) == 2 else c)
    g = grid(P, close_u=closed, close_v=True, uv=U, m=m, c=cc)
    if cap and not closed:
        k = len(g.v)
        ends = Mesh(np.array([p[0], p[-1]]), np.zeros((0, 4)), None, None if c is None else (np.asarray(c)[[0, -1]] if np.ndim(c) == 2 else c))
        out = merge([g, ends])
        i = np.arange(seg)
        j = (i + 1) % seg
        b = (len(p) - 1) * seg
        f = np.concatenate([np.stack([j, i, np.full(seg, k), np.full(seg, -1)], -1),
                            np.stack([b + i, b + j, np.full(seg, k + 1), np.full(seg, -1)], -1)])
        out.f = np.concatenate([out.f, f])
        out.m = np.concatenate([out.m, np.full(len(f), m, np.int32)])
        out.smooth = np.concatenate([out.smooth, np.ones(len(f), bool)])
        return out
    return g


def sweep(p, prof, up=(0, 0, 1), closed=False, closed_prof=True, m=0, c=None, scale=None, smooth=False, cap=True,
          sides=None):
    """Sweep a 2D profile [(side, up), ...] along path p. scale (n,2) optional per-station scale."""
    p = np.asarray(p, float)
    prof = np.asarray(prof, float)
    t, s, n = path_frames(p, up, closed)
    if sides is not None:
        s = nrm(sides)
        n = nrm(np.cross(s, t))
    sc = np.ones((len(p), 2)) if scale is None else np.broadcast_to(np.asarray(scale, float), (len(p), 2))
    P = p[:, None] + s[:, None] * (prof[None, :, 0] * sc[:, :1])[..., None] + n[:, None] * (prof[None, :, 1] * sc[:, 1:])[..., None]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if smooth is False and len(prof) <= 8:      # hard edged: duplicate profile verts per side
        k = len(prof)
        ms = []
        acc = 0.0
        for i in range(k if closed_prof else k - 1):
            j = (i + 1) % k
            w = np.linalg.norm(prof[j] - prof[i])
            uv = np.stack(np.broadcast_arrays(np.array([acc, acc + w])[None, :], L[:, None]), -1)
            ms.append(grid(np.stack([P[:, i], P[:, j]], 1), close_u=closed, uv=uv, m=m, c=c))
            acc += w
        if cap and closed_prof and not closed and k == 4:
            for e, o in ((0, [0, 1, 2, 3]), (-1, [3, 2, 1, 0])):
                ms.append(Mesh(P[e], [o], prof - prof.min(0), c, m, False))
        return merge(ms)
    W = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(W[None, :], L[:, None]), -1)
    return grid(P, close_u=closed, close_v=closed_prof, uv=uv, m=m, c=c, smooth=smooth)


def rect(w, h, y0=None):
    y0 = -h / 2 if y0 is None else y0
    return np.array([(-w / 2, y0), (w / 2, y0), (w / 2, y0 + h), (-w / 2, y0 + h)])


def box(sx, sy, sz, at=(0, 0, 0), m=0, c=None):
    x, y, z = sx / 2, sy / 2, sz / 2
    q = np.array([[[-x, -y, -z], [-x, y, -z], [x, y, -z], [x, -y, -z]], [[-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]],
                  [[-x, -y, -z], [x, -y, -z], [x, -y, z], [-x, -y, z]], [[x, -y, -z], [x, y, -z], [x, y, z], [x, -y, z]],
                  [[x, y, -z], [-x, y, -z], [-x, y, z], [x, y, z]], [[-x, y, -z], [-x, -y, -z], [-x, -y, z], [-x, y, z]]])
    uv = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]), (6, 1))
    return Mesh(q.reshape(-1, 3) + np.asarray(at), np.arange(24).reshape(6, 4), uv, c, m, False)


def revolve(prof, seg=48, m=0, c=None, smooth=True):
    """prof [(r, z)] revolved around Z."""
    prof = np.asarray(prof, float)
    a = np.linspace(0, TAU, seg, endpoint=False)
    P = np.stack([np.cos(a)[:, None] * prof[None, :, 0], np.sin(a)[:, None] * prof[None, :, 0],
                  np.broadcast_to(prof[None, :, 1], (seg, len(prof)))], -1)
    return grid(P, close_u=True, m=m, c=c, smooth=smooth)


def ellipsoid(rx, ry, rz, nu=16, nv=10, m=0, c=None):
    v = np.linspace(-np.pi / 2, np.pi / 2, nv)
    g = revolve(np.stack([np.cos(v), np.sin(v)], -1), nu, m, c)
    g.v *= np.array([rx, ry, rz], np.float32)
    return g


def fan(poly, z=0.0, m=0, c=None, center=None):
    """Triangle fan fill of a star-shaped closed polygon."""
    poly = np.asarray(poly, float)
    if poly.shape[1] == 2:
        poly = np.c_[poly, np.full(len(poly), z)]
    ctr = poly.mean(0) if center is None else np.asarray(center, float)
    v = np.vstack([poly, ctr])
    i = np.arange(len(poly))
    f = np.stack([i, (i + 1) % len(poly), np.full(len(poly), len(poly))], -1)
    return Mesh(v, f, v[:, :2], c, m)


# ------------------------------------------------------------------ curves
def catmull(P, n=200, closed=False):
    """Centripetal-ish Catmull-Rom through P, resampled to n equally spaced points."""
    P = np.asarray(P, float)
    Q = np.vstack([P[-1], P, P[0], P[1]]) if closed else np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    segs = len(Q) - 3
    t = np.linspace(0, 1, 40, endpoint=False)[:, None]
    out = []
    for i in range(segs):
        a, b, c, d = Q[i:i + 4]
        out.append(0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (-a + 3 * b - 3 * c + d) * t ** 3))
    out.append(Q[-2][None])
    X = np.vstack(out)
    return resample(X, n, closed)


def resample(X, n, closed=False):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    q = np.linspace(0, L[-1], n, endpoint=not closed)
    return np.stack([np.interp(q, L, X[:, k]) for k in range(X.shape[1])], -1)


def poly_sdf(pts, poly):
    """Signed distance (negative inside) from pts (n,2) to a closed polygon."""
    pts = np.asarray(pts, float)
    d = np.full(len(pts), 1e9)
    inside = np.zeros(len(pts), bool)
    A, B = poly, np.roll(poly, -1, 0)
    for a, b in zip(A, B):
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(pts - (a + t[:, None] * ab), axis=1))
        cond = (a[1] > pts[:, 1]) != (b[1] > pts[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = (b[0] - a[0]) * (pts[:, 1] - a[1]) / (b[1] - a[1]) + a[0]
        inside ^= cond & (pts[:, 0] < xi)
    return np.where(inside, -d, d)


def line_dist(pts, line):
    from scipy.spatial import cKDTree
    return cKDTree(line).query(np.asarray(pts, float))[0]


# ------------------------------------------------------------------ noise
_rng = np.random.default_rng(7)
_perm = np.tile(_rng.permutation(256), 3)
_grad = nrm(_rng.normal(size=(256, 3)))


def noise3(p):
    """Gradient noise, roughly -1..1."""
    p = np.asarray(p, float)
    i = np.floor(p).astype(int)
    f = p - i
    u = f * f * f * (f * (f * 6 - 15) + 10)
    i &= 255
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = _perm[_perm[_perm[i[..., 0] + dx] + i[..., 1] + dy] + i[..., 2] + dz]
                g = _grad[h]
                d = g[..., 0] * (f[..., 0] - dx) + g[..., 1] * (f[..., 1] - dy) + g[..., 2] * (f[..., 2] - dz)
                w = (u[..., 0] if dx else 1 - u[..., 0]) * (u[..., 1] if dy else 1 - u[..., 1]) * (u[..., 2] if dz else 1 - u[..., 2])
                out = out + w * d
    return out * 1.6


def fbm(p, oct=4, gain=0.5, lac=2.03):
    p = np.asarray(p, float)
    a, s, o = 1.0, 0.0, 0.0
    for _ in range(oct):
        o = o + a * noise3(p)
        s += a
        a *= gain
        p = p * lac + 17.3
    return o / s
