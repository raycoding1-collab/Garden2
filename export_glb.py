"""Writes a portable glTF binary of the whole garden (plants share their meshes, so the file stays small).

python export_glb.py rainlight.glb
"""
import json
import os
import struct
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from rainlight import web
from rainlight.palette import MATS

# base colour, metalness, roughness, (emission or alpha)
LOOK = dict(
    white=((.78, .76, .72), 0, .35), timber=((.42, .27, .145), 0, .5), timber_dark=((.23, .13, .065), 0, .45), deck=((.29, .18, .095), 0, .5), steel=((.42, .42, .42), .9, .35), bronze=((.60, .40, .215), 1, .28),
    rock=((.13, .12, .10), 0, .6), moss=((.06, .13, .02), 0, .95), terrain=((.05, .09, .02), 0, .95), soil=((.03, .022, .014), 0, .95), terrazzo=((.66, .63, .58), 0, .3), paver=((.46, .43, .38), 0, .4),
    coping=((.67, .65, .61), 0, .35), glow_wall=((.05, .04, .032), 0, .3, (1., .62, .34)), ceiling=((.045, .034, .026), 0, .8), city=((.4, .43, .46), 0, .5), ground_ext=((.05, .09, .02), 0, .95),
    led_warm=((0, 0, 0), 0, .5, (1., .62, .3)), led_line=((0, 0, 0), 0, .5, (1., .74, .46)), led_cool=((0, 0, 0), 0, .5, (.7, .85, 1.)), led_pool=((0, 0, 0), 0, .5, (.2, .85, .8)), lamp=((0, 0, 0), 0, .5, (1., .7, .4)),
    glass_roof=((.85, .95, .92), 0, .05, .10), glass_rail=((.85, .95, .92), 0, .05, .14), glass_drop=((.95, 1., 1.), 0, .03, .35), water=((.02, .08, .07), 0, .05, .82), fall=((.92, .96, .97), 0, .6, .45), foam=((.95, .97, .97), 0, .8, .4))


class Glb:
    def __init__(self):
        self.bin, self.n = [], 0
        self.j = dict(asset=dict(version="2.0", generator="rainlight"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(name="Rainlight", rotation=[-2 ** -.5, 0, 0, 2 ** -.5], children=[])],
                      meshes=[], materials=[], accessors=[], bufferViews=[], buffers=[])
        self.mat = {}

    def acc(self, a, typ, comp, target, norm=False, box=False):
        raw = np.ascontiguousarray(a).tobytes()
        raw += b"\0" * (-len(raw) % 4)
        self.j["bufferViews"].append(dict(buffer=0, byteOffset=self.n, byteLength=len(raw), target=target))
        self.bin.append(raw)
        self.n += len(raw)
        e = dict(bufferView=len(self.j["bufferViews"]) - 1, componentType=comp, count=len(a) if typ != "SCALAR" else a.size, type=typ)
        if norm:
            e["normalized"] = True
        if box:
            e.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        self.j["accessors"].append(e)
        return len(self.j["accessors"]) - 1

    def material(self, name):
        if name not in self.mat:
            c, metal, rough, *x = LOOK.get(name, ((1, 1, 1), 0, .5))
            m = dict(name=name, doubleSided=True, pbrMetallicRoughness=dict(baseColorFactor=[*c, 1], metallicFactor=metal, roughnessFactor=rough))
            if x and isinstance(x[0], tuple):
                m["emissiveFactor"] = list(x[0])
            elif x:
                m["alphaMode"], m["pbrMetallicRoughness"]["baseColorFactor"][3] = "BLEND", x[0]
            self.j["materials"].append(m)
            self.mat[name] = len(self.j["materials"]) - 1
        return self.mat[name]

    def mesh(self, name, prims):
        out = []
        for mat, v, n, c, tri in prims:
            at = dict(POSITION=self.acc(v.astype(np.float32), "VEC3", 5126, 34962, box=True), NORMAL=self.acc(n.astype(np.float32), "VEC3", 5126, 34962))
            if c is not None:
                at["COLOR_0"] = self.acc(np.c_[np.clip(c, 0, 1) * 65535 + .5, np.full(len(c), 65535)].astype(np.uint16), "VEC4", 5123, 34962, True)
            big = len(v) > 65534
            out.append(dict(attributes=at, indices=self.acc(tri.astype(np.uint32 if big else np.uint16).ravel(), "SCALAR", 5125 if big else 5123, 34963), material=self.material(mat)))
        self.j["meshes"].append(dict(name=name, primitives=out))
        return len(self.j["meshes"]) - 1

    def node(self, parent, **kw):
        self.j["nodes"].append(kw)
        self.j["nodes"][parent].setdefault("children", []).append(len(self.j["nodes"]) - 1)
        return len(self.j["nodes"]) - 1

    def save(self, path):
        self.j["buffers"] = [dict(byteLength=self.n)]
        js = json.dumps(self.j, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + self.n) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", self.n, 0x004E4942))
            f.writelines(self.bin)


def main(path):
    g = Glb()
    m, _ = web.static_mesh()
    tri, mt = web.triangles(m)
    nor = web.vertex_normals(m)
    arch = g.node(0, name="Architecture and landscape")
    tinted = {"moss", "fall", "foam", "cloth"}
    total = 0
    for k in np.unique(mt):
        u, inv = np.unique(tri[mt == k], return_inverse=True)
        name = MATS[k]
        t = inv.reshape(-1, 3)
        total += len(t)
        g.node(arch, name=name, mesh=g.mesh(name, [(name, m.v[u], nor[u], m.c[u] if name in tinted else None, t)]))
    from rainlight.architecture import rain_chandelier
    drop, dp, ds, _ = rain_chandelier()
    L = web.species_lods()
    pl = web.instances()
    tris = lambda b: len(b.f) + int((b.f[:, 3] >= 0).sum())
    jobs = [("glass_drop", [drop], dp, np.tile([0, 0, 0, 1.], (len(dp), 1)), ds, np.zeros(len(dp), int))]
    for k in sorted(pl):
        p, R, s, v = pl[k]
        lv = 1 if sum(tris(L[1][k][i]) for i in v) < 450_000 else 2       # finer plants where they are few
        jobs.append((k, L[lv][k], p, web.quat(R), s, v))
    r = lambda a, d: [round(float(x), d) for x in a]
    for k, variants, p, q, s, v in jobs:
        grp = g.node(0, name=k)
        ids = {}
        for i in np.unique(v):
            b = variants[i]
            t, bm = web.triangles(b)
            nn = web.vertex_normals(b)
            pr = []
            for mm in np.unique(bm):
                u, inv = np.unique(t[bm == mm], return_inverse=True)
                pr.append((MATS[mm], b.v[u], nn[u], None if MATS[mm] in LOOK else b.c[u], inv.reshape(-1, 3)))
            ids[i] = g.mesh(f"{k}_{i}", pr)
        for a in range(len(p)):
            g.node(grp, mesh=ids[v[a]], translation=r(p[a], 3), rotation=r(q[a] / np.linalg.norm(q[a]), 5), scale=[round(float(s[a]), 3)] * 3)
            total += tris(variants[v[a]])
    g.save(path)
    print("saved", path, round(os.path.getsize(path) / 1e6, 1), "MB,", len(g.j["nodes"]), "nodes,", round(total / 1e6, 2), "M triangles")


if __name__ == "__main__":
    main(sys.argv[1])
