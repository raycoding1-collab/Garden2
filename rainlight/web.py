"""Rainlight - real-time build: lighter static meshes, plant LODs, instance tables and the binary container the explorer reads."""
import json

import numpy as np

from . import architecture as A
from . import cameras, landscape, planting, plants
from .core import *
from .palette import MATS, MID
from .site_plan import *

NOBAKE = {"glass_roof", "glass_rail", "glass_drop", "water", "fall", "foam", "led_warm", "led_cool", "led_line", "led_pool", "lamp"}


def static_mesh():
    """All non-instanced geometry merged into one mesh (material per face)."""
    with lod(0.55, 1.0):
        parts = []
        for fn in (A.calyx, A.terraces, A.facade, A.skywalk, A.pods, A.saucers, A.paths):
            r = fn()
            parts += list(r if isinstance(r, tuple) else (r,))
        parts.append(A.exterior())
        parts.append(landscape.terrain(0.55))
        parts.append(landscape.cliff(130, 0.5)[0])
        w, imp = landscape.waterfalls(0.42, 3)
        parts.append(w)
        g, f = landscape.lagoon(imp, 0.42)
        parts += [g, f]
    pos, Rm, sc, vid = planting.stones()
    bs = [_decimate_boulder(i) for i in range(6)]
    parts += [stamp(bs[i], Rm[vid == i], pos[vid == i], sc[vid == i]) for i in range(6)]
    return merge(parts), imp


def _decimate_boulder(seed):
    b = landscape.boulder(seed)
    P = b.v.reshape(40, 26, 3)[::3][:, [0, 4, 8, 12, 16, 20, 25]]
    return grid(P, close_u=True, m=MID["rock"])


# (curve resolution, leaves kept, minimum stamp, organs kept) for near / mid / far
TIERS = [(0.5, 0.40, 40, 1.0), (0.30, 0.13, 12, 0.72), (0.14, 0.03, 5, 0.40)]
TREES = [(0.5, 0.34, 40, 1.0), (0.30, 0.075, 24, 1.0), (0.13, 0.0095, 60, 1.0)]


def species_lods():
    """[near, mid, far] -> species -> variants"""
    out = []
    for t, tt, tp in zip(TIERS, TREES, (1.0, 0.45, 0.2)):
        with lod(*t):
            L = plants.library()
        with lod(tp, 1.0):
            L["person"] = landscape.people_library()
        if not out:         # visitors can stand right under these
            with lod(0.6, 1.0):
                L["tree_fern"] = plants.library(only="tree_fern")["tree_fern"]
        with lod(*tt):
            L["tree"] = plants.library(only="tree")["tree"]
        out.append(L)
    return out


def instances():
    cams = cameras.CAMS.values()
    pl = planting.plan([c["loc"] for c in cams], [np.subtract(c["tgt"], c["loc"]) for c in cams])
    V = planting.visitors()
    rng = np.random.default_rng(4)
    pl["person"] = (V[:, :3], rotz(V[:, 3]), rng.uniform(0.95, 1.05, len(V)), V[:, 4].astype(int))
    return pl


def vertex_normals(m):
    f = m.f
    tri = np.concatenate([f[:, [0, 1, 2]], f[f[:, 3] >= 0][:, [0, 2, 3]]])
    a, b, c = m.v[tri[:, 0]], m.v[tri[:, 1]], m.v[tri[:, 2]]
    n = np.cross(b - a, c - a)
    N = np.zeros((len(m.v), 3))
    for i in range(3):
        for k in range(3):
            N[:, k] += np.bincount(tri[:, i], n[:, k], len(m.v))
    N[np.linalg.norm(N, axis=1) < 1e-12] = (0, 0, 1)       # points on zero-area pole triangles
    return nrm(N)


def triangles(m):
    f = m.f
    q = f[:, 3] >= 0
    mt = np.concatenate([m.m, m.m[q]])
    return np.concatenate([f[:, [0, 1, 2]], f[q][:, [0, 2, 3]]]), mt


def chunks(v, tri, limit=65000):
    """Split a triangle list into compact clusters of at most `limit` vertices (halving along the longest axis)."""
    if len(np.unique(tri)) <= limit and len(tri) <= 45000:
        return [tri]
    c = v[tri].mean(1)
    ax = np.ptp(c, axis=0).argmax()
    s = c[:, ax] <= np.median(c[:, ax])
    if s.all() or not s.any():
        s = np.arange(len(tri)) < len(tri) // 2
    return chunks(v, tri[s], limit) + chunks(v, tri[~s], limit)


PART = 16_000_000       # bytes per downloaded file


class Pack:
    """manifest + aligned binary blob"""

    def __init__(self):
        self.b, self.n, self.man = [], 0, {"meshes": [], "instances": []}

    def add(self, arr):
        raw = np.ascontiguousarray(arr).tobytes()
        off = self.n
        pad = (-len(raw)) % 4
        self.b.append(raw + b"\0" * pad)
        self.n += len(raw) + pad
        return off

    def mesh(self, name, v, n, uv, col, idx, bake=None, night=None, **meta):
        if meta.get("kind") == "static":        # shared grids (1-2 mm around the hall) so neighbouring pieces meet exactly
            r = np.abs(v).max()
            lo, ext = (np.array([-60.0, -60.0, -8.0]), np.array([120.0, 120.0, 72.0])) if r < 60 else (np.full(3, -160.0), np.full(3, 320.0)) if r < 160 else (np.full(3, -2400.0), np.full(3, 4800.0))
        else:
            lo, ext = v.min(0), np.maximum(np.ptp(v, axis=0), 1e-5)
        ulo, uext = uv.min(0), np.maximum(uv.max(0) - uv.min(0), 1e-5)
        e = dict(name=name, nv=len(v), ni=len(idx) * 3, lo=lo.tolist(), ext=ext.tolist(), ulo=ulo.tolist(), uext=uext.tolist(), **meta)
        e["pos"] = self.add(np.c_[np.round((v - lo) / ext * 65535), np.zeros(len(v))].astype(np.uint16))
        e["nor"] = self.add(np.c_[np.round(np.clip(n, -1, 1) * 127), np.zeros(len(v))].astype(np.int8))
        e["uv"] = self.add(np.round((uv - ulo) / uext * 65535).astype(np.uint16))
        e["col"] = self.add(enc(col))
        if bake is not None:
            e["day"] = self.add(enc(bake / DAY_MAX))
            e["night"] = self.add(enc(night / NIGHT_MAX))
        big = len(v) > 65535
        e["idx32"] = bool(big)
        e["idx"] = self.add(idx.astype(np.uint32 if big else np.uint16))
        self.man["meshes"].append(e)

    def inst(self, name, variant, pos, quat, scale, day, night):
        lo, ext = pos.min(0), np.maximum(pos.max(0) - pos.min(0), 1e-5)
        e = dict(name=name, variant=int(variant), n=len(pos), lo=lo.tolist(), ext=ext.tolist(), smax=float(scale.max()))
        e["pos"] = self.add(np.c_[np.round((pos - lo) / ext * 65535), np.round(scale / scale.max() * 65535)].astype(np.uint16))
        e["quat"] = self.add(np.round(quat * 32767).astype(np.int16))
        e["day"] = self.add(enc(day / DAY_MAX))
        e["night"] = self.add(enc(night / NIGHT_MAX))
        self.man["instances"].append(e)

    def save(self, folder):
        raw = b"".join(self.b)
        parts = [raw[i:i + PART] for i in range(0, len(raw), PART)]
        self.man.update(dayMax=DAY_MAX, nightMax=NIGHT_MAX, bytes=self.n, parts=[len(p) for p in parts])
        for i, p in enumerate(parts):
            open(f"{folder}/rainlight-{i}.bin", "wb").write(p)
        json.dump(self.man, open(folder + "/rainlight.json", "w"), separators=(",", ":"))


DAY_MAX, NIGHT_MAX = 12.0, 12.0


def enc(c):
    """square-root encoded 8-bit RGBA"""
    c = np.sqrt(np.clip(c, 0, 1))
    return np.c_[np.round(c * 255), np.full(len(c), 255)].astype(np.uint8)


def quat(R):
    """xyzw quaternions from rotation matrices"""
    m = R
    t = np.stack([1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]], -1)
    k = t.argmax(1)
    q = np.zeros((len(R), 4))
    s = np.sqrt(np.maximum(t[np.arange(len(R)), k], 1e-12)) * 2
    a = np.arange(len(R))
    for i in range(3):
        j, l = (i + 1) % 3, (i + 2) % 3
        r = k == i
        q[r, i] = s[r] / 4
        q[r, j] = (m[r, j, i] + m[r, i, j]) / s[r]
        q[r, l] = (m[r, l, i] + m[r, i, l]) / s[r]
        q[r, 3] = (m[r, l, j] - m[r, j, l]) / s[r]
    r = k == 3
    q[r, 3] = s[r] / 4
    q[r, 0] = (m[r, 2, 1] - m[r, 1, 2]) / s[r]
    q[r, 1] = (m[r, 0, 2] - m[r, 2, 0]) / s[r]
    q[r, 2] = (m[r, 1, 0] - m[r, 0, 1]) / s[r]
    return q
