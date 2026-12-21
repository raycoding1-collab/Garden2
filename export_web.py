"""Bakes Cycles light into the real-time model and writes explorer/data.

python export_web.py bake.npz stage        stages: day | night | env_day | env_night   (each can run on its own)
python export_web.py bake.npz pack OUTDIR
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time

import numpy as np

from rainlight import web
from rainlight.core import *
from rainlight.palette import MATS, MID

store, stage = os.path.abspath(sys.argv[1]), sys.argv[2]
SPP = int(os.environ.get("SPP", 96))


def probes(pl):
    """One tiny triangle per plant, floating just above / in front of it, to catch the light it receives."""
    H = dict(tree=9, palm=7, tree_fern=3.6, bamboo=6, banana=2.6, heliconia=1.5, alocasia=1.2, fan_palm=1.2, monstera=1.0, person=1.75, vine=0.12, tillandsia=0.0, lily_pad=0.12, lotus=0.3)
    V, order = [], []
    for k in sorted(pl):
        p, R, s, v = pl[k]
        up = R[:, :, 2]
        if k in ("vine", "tillandsia"):     # hanging: sample out in front, facing the void
            c = p - R[:, :, 1] * 0.35 + np.array([0, 0, -0.5])
            n = nrm(-R[:, :, 1] + np.array([0, 0, 0.7]))
        else:
            c = p + up * (H.get(k, 0.55) * s)[:, None]
            n = nrm(up + np.array([0, 0, 0.15]))
        a = nrm(np.cross(n, np.array([0.31, 0.95, 0.05])))
        b = np.cross(n, a)
        V.append(np.stack([c + a * 0.03, c + b * 0.03, c - (a + b) * 0.03], 1).reshape(-1, 3))
        order.append((k, len(p)))
    V = np.concatenate(V)
    return Mesh(V, np.arange(len(V)).reshape(-1, 3), m=MID["white"], smooth=False), order


def setup():
    """Scene for baking: web-resolution architecture + real plants as occluders."""
    import bpy
    from rainlight import bl, scene
    bpy.ops.wm.open_mainfile(filepath=os.environ["BLEND"])
    sc = bpy.context.scene
    for n in ("Calyx", "Terraces", "Facade", "Skywalk", "Pods", "Suspended gardens", "Ground", "Exterior"):
        for ob in list(bpy.data.collections[n].objects):
            bpy.data.objects.remove(ob)
    for ob in list(bpy.data.collections["Cliff"].objects):
        if not ob.modifiers:
            bpy.data.objects.remove(ob)
    bpy.data.objects.remove(bpy.data.objects["Boulders"])
    mats = {n: bpy.data.materials.get("RL_" + n) or bpy.data.materials.new("RL_" + n) for n in MATS}
    m, _ = web.static_mesh()
    keep = ~np.isin(m.m, [MID[k] for k in web.NOBAKE])
    from rainlight.landscape import _compact
    m.f, m.m, m.smooth = m.f[keep], m.m[keep], m.smooth[keep]
    m = _compact(m)
    ob = bl.add(m, "WEB_static", mats, sc.collection)
    pr, _ = probes(web.instances())
    po = bl.add(pr, "WEB_probes", mats, sc.collection)
    for a in ("visible_diffuse", "visible_shadow", "visible_glossy", "visible_transmission", "visible_camera"):
        setattr(po, a, False)
    return sc, ob, po, scene


def bake(sc, ob, flt, spp):
    import bpy
    me = ob.data
    at = me.color_attributes.get("Bake") or me.color_attributes.new("Bake", "FLOAT_COLOR", "POINT")
    me.color_attributes.active_color = at
    me.attributes.active_color = at
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.use_adaptive_sampling = spp, False, False
    sc.cycles.sample_clamp_indirect = 8
    t = time.time()
    bpy.ops.object.bake(type="DIFFUSE", pass_filter=flt, target="VERTEX_COLORS")
    a = np.zeros(len(me.vertices) * 4, np.float32)
    me.color_attributes["Bake"].data.foreach_get("color", a)
    print("baked", ob.name, flt, len(a) // 4, "verts", round(time.time() - t, 1), "s", flush=True)
    return a.reshape(-1, 4)[:, :3]


def merge_save(**kw):
    p = store.replace(".npz", f"_{stage}.npz")
    np.savez_compressed(p, **kw)
    print("saved", p)


if stage in ("day", "night"):
    import bpy
    sc, ob, po, scene = setup()
    sun = bpy.data.objects["Sun"]
    out = {}
    if stage == "night":
        scene.night(sc)
        out["static"] = bake(sc, ob, {"DIRECT", "INDIRECT"}, SPP)
        out["probe"] = bake(sc, po, {"DIRECT", "INDIRECT"}, SPP * 2)
    else:       # everything except direct sun, which the explorer renders live with shadows
        a = bake(sc, ob, {"INDIRECT"}, SPP)
        b = bake(sc, po, {"INDIRECT"}, SPP * 2)
        sun.hide_render = True
        out["static"] = a + bake(sc, ob, {"DIRECT"}, SPP // 2)
        out["probe"] = b + bake(sc, po, {"DIRECT"}, SPP)
    merge_save(**out)

elif stage.startswith("env"):
    import bpy
    from rainlight import scene
    bpy.ops.wm.open_mainfile(filepath=os.environ["BLEND"])
    sc = bpy.context.scene
    if stage == "env_night":
        scene.night(sc)
    cam = bpy.data.cameras.new("Env")
    ob = bpy.data.objects.new("Env", cam)
    sc.collection.objects.link(ob)
    cam.type, cam.panorama_type = "PANO", "EQUIRECTANGULAR"
    ob.location, ob.rotation_euler = (-10.5, -6.0, 7.5), (np.pi / 2, 0, 0)
    sc.camera = ob
    sc.render.resolution_x, sc.render.resolution_y = 1024, 512
    sc.cycles.samples = 40
    im = sc.render.image_settings
    im.media_type, im.file_format, im.color_depth = "MULTI_LAYER_IMAGE", "OPEN_EXR_MULTILAYER", "32"
    p = store.replace(".npz", f"_{stage}.exr")
    sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    print("saved", p)

elif stage == "pack":
    from scipy.spatial import cKDTree
    import cv2
    out = sys.argv[3]
    os.makedirs(out, exist_ok=True)
    m, _ = web.static_mesh()
    day, night = np.zeros((len(m.v), 3), np.float32), np.zeros((len(m.v), 3), np.float32)
    keep = ~np.isin(m.m, [MID[k] for k in web.NOBAKE])
    f = m.f[keep]
    used = np.unique(f[f >= 0])
    D_, N_ = np.load(store.replace(".npz", "_day.npz")), np.load(store.replace(".npz", "_night.npz"))
    assert len(used) == len(D_["static"]) == len(N_["static"]), (len(used), len(D_["static"]))
    day[used], night[used] = D_["static"], N_["static"]
    # denoise: average with nearby vertices that face the same way
    nor = web.vertex_normals(m)
    P = np.c_[m.v[used], nor[used] * 0.9]
    d, j = cKDTree(P).query(P, k=14, distance_upper_bound=0.95)
    w = np.where(np.isfinite(d), np.exp(-(np.where(np.isfinite(d), d, 9) / 0.42) ** 2), 0)
    j = np.where(j < len(P), j, 0)
    for a in (day, night):
        s = a[used]
        ok = np.isfinite(s).all(1)      # zero-area pole triangles bake to NaN
        ww = w * ok[j]
        a[used] = (np.where(ok[:, None], s, 0)[j] * ww[..., None]).sum(1) / np.maximum(ww.sum(1, keepdims=True), 1e-9)
    pk = web.Pack()
    tri, mt = web.triangles(m)
    for k in np.unique(mt):
        t = tri[mt == k]
        u, inv = np.unique(t, return_inverse=True)
        pk.mesh(MATS[k], m.v[u], nor[u], m.uv[u], m.c[u], inv.reshape(-1, 3), day[u], night[u], kind="static")
    pl = web.instances()
    _, order = probes(pl)
    pd, pn = D_["probe"].reshape(-1, 3, 3).mean(1), N_["probe"].reshape(-1, 3, 3).mean(1)
    L = web.species_lods()
    i = 0
    for k, n in order:
        p, R, s, v = pl[k]
        a, b = pd[i:i + n], pn[i:i + n]
        i += n
        for var in np.unique(v):
            q = v == var
            pk.inst(k, var, p[q], web.quat(R[q]), s[q], a[q], b[q])
            for lv in range(3):
                g = L[lv][k][var]
                t, mm = web.triangles(g)
                pk.mesh(k, g.v, web.vertex_normals(g), g.uv, g.c, t, kind="plant", variant=int(var), lod=lv, bark=float(np.isin(mm, [MID["bark"]]).mean()))
    d_, dp, ds, _ = __import__("rainlight.architecture", fromlist=["x"]).rain_chandelier()
    pk.man["drops"] = np.round(np.c_[dp, ds], 3).ravel().tolist()
    from rainlight import scene as _s
    pk.man["sun"] = _s.SUN_DIR.tolist()
    from rainlight import cameras
    pk.man["cams"] = {k: dict(loc=list(map(float, c["loc"])), tgt=list(map(float, c["tgt"])), lens=c["lens"]) for k, c in cameras.CAMS.items()}
    pk.save(out)
    from post import load
    for s in ("day", "night"):
        img, _, _ = load(store.replace(".npz", f"_env_{s}.exr"))
        cv2.imwrite(f"{out}/env_{s}.png", (np.sqrt(np.clip(img / 24.0, 0, 1))[..., ::-1] * 255 + .5).astype(np.uint8))
    print("pack", pk.n / 1e6, "MB", len(pk.man["meshes"]), "meshes", os.listdir(out))
