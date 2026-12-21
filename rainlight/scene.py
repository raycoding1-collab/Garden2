"""Rainlight - assembles the full Blender scene."""
import math
import time

import bpy
import numpy as np
from mathutils import Vector

from . import architecture as A
from . import bl, cameras, landscape, materials, planting, plants
from .core import *
from .palette import MID
from .site_plan import *

SUN_AZ, SUN_EL = D(186), D(50)          # direction the light comes FROM
SUN_DIR = np.array([math.cos(SUN_EL) * math.cos(SUN_AZ), math.cos(SUN_EL) * math.sin(SUN_AZ), math.sin(SUN_EL)])


def log(*a):
    print("[rainlight]", *a, flush=True)


def build(only=None):
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    mats = materials.build()
    root = bl.coll("RAINLIGHT")
    C = {k: bl.coll(k, root) for k in ("Calyx", "Terraces", "Facade", "Skywalk", "Pods", "Suspended gardens", "Ground", "Cliff", "Water", "Planting", "Visitors", "Exterior", "Light lines", "Glass")}

    def put(name, res, c):
        if not isinstance(res, tuple):
            res = (res,)
        for m, suf, cc in zip(res, ("", " glass", " light"), (C[c], C["Glass"], C["Light lines"])):
            if len(m.f):
                bl.add(m, name + suf, mats, cc)

    put("Calyx gridshell", A.calyx(), "Calyx")
    put("Terraces", A.terraces(), "Terraces")
    put("Facade", A.facade(), "Facade")
    put("Skywalk", A.skywalk(), "Skywalk")
    put("Seed pods", A.pods(), "Pods")
    s, l = A.saucers()
    put("Suspended gardens", (s,), "Suspended gardens")
    bl.add(l, "Suspended gardens light", mats, C["Light lines"])
    s, l = A.paths()
    put("Paths and discs", (s,), "Ground")
    bl.add(l, "Paths light", mats, C["Light lines"])
    put("Skyline", A.exterior(), "Exterior")
    put("Terrain", landscape.terrain(), "Ground")
    cl, _ = landscape.cliff()
    put("Strata cliff", cl, "Cliff")
    w, imp = landscape.waterfalls()
    put("Waterfalls", w, "Water")
    g, f = landscape.lagoon(imp)
    put("Lagoon", g, "Water")
    put("Foam", f, "Water")
    log("structure", round(time.time() - t0, 1), "s")

    # ---- instanced libraries (kept in excluded collection)
    lib = bpy.data.collections.new("RL_Library")
    sc.collection.children.link(lib)

    def species(name, ms):
        c = bpy.data.collections.new("SP_" + name)
        lib.children.link(c)
        for i, m in enumerate(ms):
            c.objects.link(bpy.data.objects.new(f"{name}_{i}", bl.to_mesh(m, f"{name}_{i}", mats)))
        return c

    L = plants.library()
    cams = [c["loc"] for c in cameras.CAMS.values()]
    pl = planting.plan(cams, [np.subtract(c["tgt"], c["loc"]) for c in cameras.CAMS.values()])
    for k, (p, Rm, s, v) in pl.items():
        bl.scatter("Plants " + k, species(k, L[k]), p, Rm, s, v, C["Planting"])
    p, Rm, s, v = planting.stones()
    bl.scatter("Boulders", species("boulder", [landscape.boulder(i) for i in range(6)]), p, Rm, s, v, C["Cliff"])
    V = planting.visitors()
    ok = np.ones(len(V), bool)
    for c in cams:
        ok &= np.linalg.norm(V[:, :3] + [0, 0, 0.9] - np.array(c), axis=1) > 2.6
    V = V[ok]
    rng = np.random.default_rng(4)
    bl.scatter("Visitors", species("person", landscape.people_library()), V[:, :3], rotz(V[:, 3]), rng.uniform(0.95, 1.05, len(V)), V[:, 4].astype(int), C["Visitors"])
    drop, dp, ds, wires = A.rain_chandelier()
    bl.scatter("Rain chandelier", species("drop", [drop]), dp, rotz(rng.uniform(0, TAU, len(dp))), ds, np.zeros(len(dp), int), C["Glass"])
    bl.add(wires, "Rain chandelier wires", mats, C["Suspended gardens"])
    # falling droplets around the cascades
    n = 34000
    P = []
    for (land, wd) in imp:
        k = int(n * wd / 26)
        ph = math.atan2(land[1], land[0])
        tan = np.array([-math.sin(ph), math.cos(ph)])
        h = 5.5 * rng.uniform(0, 1, k) ** 3.2
        a = rng.normal(0, 1, (k, 2)) * (0.42 + 0.06 * h)[:, None]
        P.append(np.c_[land[0] + tan[0] * rng.uniform(-wd / 1.8, wd / 1.8, k) + a[:, 0], land[1] + tan[1] * rng.uniform(-wd / 1.8, wd / 1.8, k) + a[:, 1], land[2] + h])
    P = np.concatenate(P)
    streak = ellipsoid(0.0028, 0.0028, 0.0085, 6, 4, MID["white"], (1, 1, 1))
    bl.scatter("Spray", species("spray", [streak]), P, np.repeat(np.eye(3)[None], len(P), 0), 0.35 + 1.5 * rng.uniform(0, 1, len(P)) ** 4, np.zeros(len(P), int), C["Water"])
    lc = bpy.context.view_layer.layer_collection.children["RL_Library"]
    lc.exclude = True
    log("instances", sum(len(x[0]) for x in pl.values()), round(time.time() - t0, 1), "s")

    for ob in C["Exterior"].objects:
        ob.visible_shadow = False
    for ob in C["Glass"].objects:       # clear glazing: skip shadow / bounce rays, light passes freely
        ob.visible_shadow = False
        ob.visible_diffuse = False
    lighting(sc)
    accent_rig(sc)
    night_rig(sc)
    for name, c in cameras.CAMS.items():
        cam = bpy.data.cameras.new(name)
        ob = bpy.data.objects.new(name, cam)
        sc.collection.objects.link(ob)
        set_cam(ob, **c)
    sc.camera = bpy.data.objects[next(iter(cameras.CAMS))]
    settings(sc)
    log("done", round(time.time() - t0, 1), "s")
    return sc




def set_cam(ob, loc, tgt, lens, fstop=None, focus=None, shift=0.0, roll=0.0):
    loc, tgt = Vector(loc), Vector(tgt)
    ob.location = loc
    ob.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
    ob.data.lens = lens
    ob.data.shift_y = shift
    ob.data.clip_start, ob.data.clip_end = 0.05, 3000
    ob.data.dof.use_dof = fstop is not None
    if fstop:
        ob.data.dof.aperture_fstop = fstop
        ob.data.dof.focus_distance = (Vector(focus or tgt) - loc).length


def lighting(sc):
    w = bpy.data.worlds.new("Sky")
    sc.world = w
    nt = w.node_tree
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = False
    sky.sun_elevation = SUN_EL
    sky.sun_rotation = math.pi / 2 - SUN_AZ
    sky.air_density, sky.aerosol_density, sky.ozone_density = 1.0, 1.2, 1.5
    bg = [n for n in nt.nodes if n.type == "BACKGROUND"][0]
    n = materials.NT.__new__(materials.NT)
    n.t = nt
    d = n.sep(n.n("ShaderNodeTexCoord").outputs["Generated"])
    zz = n.math("ADD", n.math("MAXIMUM", d[2], 0.0), 0.16)
    pv = n.n("ShaderNodeCombineXYZ", {0: n.math("DIVIDE", d[0], zz), 1: n.math("DIVIDE", d[1], zz), 2: 2.0}).outputs[0]
    cl = n.math("ADD", n.math("MULTIPLY", n.noise(pv, 0.85, 7, 0.58, 0.5), 0.75), n.math("MULTIPLY", n.noise(n.scale(pv, (0.5, 1.6, 1)), 1.7, 6, 0.6), 0.25))
    cov = n.ramp(cl, [(0.46, 0.0), (0.66, 0.85)])
    nt.links.new(n.mix(cov, sky.outputs[0], (9.5, 9.3, 9.0)), bg.inputs[0])
    bg.inputs[1].default_value = 0.155
    s = bpy.data.lights.new("Sun", "SUN")
    s.energy, s.angle, s.color = 18.0, math.radians(0.8), (1.0, 0.87, 0.70)
    ob = bpy.data.objects.new("Sun", s)
    ob.rotation_euler = Vector(-SUN_DIR).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(ob)


def accent_rig(sc):
    """Ceiling-mounted accent light that keeps the shaded cliff and cascades luminous by day."""
    c = bl.coll("Lighting - day accents")
    for r, dp, z, tr, tz, w, ang in ((13.0, -14, 27.5, 26.5, 17.0, 15000, 58), (13.0, 13, 27.5, 26.5, 15.0, 15000, 58), (14.5, 0, 25.0, 22.5, 4.0, 11000, 62)):
        l = bpy.data.lights.new("Accent", "SPOT")
        l.energy, l.color, l.spot_size, l.spot_blend, l.shadow_soft_size = w, (1.0, 0.95, 0.86), math.radians(ang), 0.9, 0.35
        ob = bpy.data.objects.new("Accent", l)
        p, t = pol(r, FALL_PHI + D(dp), z), pol(tr, FALL_PHI, tz)
        ob.location = Vector(p)
        ob.rotation_euler = (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
        c.objects.link(ob)


def night_rig(sc):
    """Blue-hour lighting rig, stored in its own collection and switched on by night()."""
    c = bl.coll("Lighting - blue hour")

    def spot(p, tgt, watts, col, ang=60, blend=0.7, size=0.12):
        l = bpy.data.lights.new("Uplight", "SPOT")
        l.energy, l.color, l.spot_size, l.spot_blend, l.shadow_soft_size = watts * 4.5, col, math.radians(ang), blend, size
        ob = bpy.data.objects.new("Uplight", l)
        ob.location = Vector(p)
        ob.rotation_euler = (Vector(tgt) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
        c.objects.link(ob)

    WARM, NEUT, COOL, TEAL = (1.0, 0.60, 0.30), (1.0, 0.80, 0.58), (0.72, 0.90, 1.0), (0.18, 0.80, 0.78)
    for i in range(10):                                     # calyx lattice, grazing upward
        a = TAU * i / 10
        spot(pol(4.5, a, 0.35), pol(3.6, a + 0.2, 26.0), 1500, WARM, 34)
        spot(pol(3.4, a, 19.0), pol(17.0, a + 0.25, 36.0), 1100, WARM, 75)
    spot((0, 0, 0.1), (0, 0, 20), 2600, COOL, 26)            # rain column from below
    for dp in (-4, -1.4, 1.4, 4):                           # cascades
        spot(pol(19.6, FALL_PHI + D(dp), -0.1), pol(25.5, FALL_PHI + D(dp * 0.6), 13.0), 2600, COOL, 46)
    for dp in (-15, -9, 9, 15):
        spot(pol(18.4, FALL_PHI + D(dp), 0.2), pol(27.0, FALL_PHI + D(dp), 14.0), 1500, NEUT, 62)
    for x, y, v, s in planting.TREES:
        z = float(ground_z(np.array([x]), np.array([y]))[0])
        for k in range(2):
            a = 2.2 * k + x
            spot((x + 1.7 * math.cos(a), y + 1.7 * math.sin(a), z + 0.35), (x, y, z + 9 * s), 900 if v < 2 else 420, NEUT, 80)
    for x, y, v, s in planting.PALMS + planting.FERNS[::2]:
        z = float(ground_z(np.array([x]), np.array([y]))[0])
        spot((x + 0.9, y + 0.5, z + 0.35), (x, y, z + 7), 260, NEUT, 75)
    for i in range(0, len(LAGOON), 13):                     # luminous water
        l = bpy.data.lights.new("Lagoon", "POINT")
        l.energy, l.color, l.shadow_soft_size = 330, TEAL, 0.10
        ob = bpy.data.objects.new("Lagoon", l)
        q = LAGOON[i] * 0.93 + LAGOON.mean(0) * 0.07
        ob.location = (q[0], q[1], WATER_Z - 0.35)
        c.objects.link(ob)
    for l, zl in enumerate(LEVELS):                         # wash along every planted terrace edge
        for ph in np.arange(TERR[0] + D(14), TERR[1] - D(12), D(9)):
            if abs(ph - FALL_PHI) < D(15):
                continue
            e = float(edge(l, ph))
            spot(pol(e - 1.7, ph, zl + 3.6), pol(e + 0.9, ph, zl + 0.2), 95, NEUT, 120, 1.0)
    for x, y, z, r in SAUCERS:
        spot((x, y, z + 7.5), (x, y, z), 260, NEUT, 60)
        spot((x, y, z - 1.6), (x, y, z + 3), 160, WARM, 150)
    c.hide_render = True
    c.hide_viewport = True

    w = bpy.data.worlds.new("Blue hour")
    w.use_fake_user = True
    n = materials.NT.__new__(materials.NT)
    n.t = w.node_tree
    bg = [x for x in n.t.nodes if x.type == "BACKGROUND"][0]
    d = n.sep(n.n("ShaderNodeTexCoord").outputs["Generated"])
    col = n.ramp(n.math("MULTIPLY_ADD", d[2], 0.5, 0.5), [(0.49, (0.02, 0.025, 0.035)), (0.505, (0.85, 0.36, 0.17)), (0.56, (0.36, 0.27, 0.36)), (0.68, (0.070, 0.135, 0.33)), (1.0, (0.018, 0.045, 0.16))])
    n.t.links.new(col, bg.inputs[0])
    bg.inputs[1].default_value = 1.25


def night(sc):
    sc.world = bpy.data.worlds["Blue hour"]
    bpy.data.objects["Sun"].hide_render = True
    for k in ("led_warm", "led_pool"):
        bpy.data.materials["RL_" + k].cycles.emission_sampling = "AUTO"
    bpy.data.collections["Lighting - day accents"].hide_render = True
    c = bpy.data.collections["Lighting - blue hour"]
    c.hide_render = False
    for k, v in {"led_line": 10.0, "led_warm": 24.0, "led_pool": 5.0, "lamp": 45.0}.items():
        for n in bpy.data.materials["RL_" + k].node_tree.nodes:
            if n.type == "EMISSION":
                n.inputs[1].default_value = v
    for n in bpy.data.materials["RL_city"].node_tree.nodes:
        if n.label == "windows":
            n.inputs[1].links[0].from_node.inputs[1].default_value = 0.9
    for n in bpy.data.materials["RL_glow_wall"].node_tree.nodes:
        if n.type == "MATH" and n.operation == "MULTIPLY" and abs(n.inputs[1].default_value - 1.6) < 1e-3:
            n.inputs[1].default_value = 3.6


def settings(sc):
    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.device = "CPU"
    c.samples = 160
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.02
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = 8, 3, 3, 8
    c.transparent_max_bounces = 24
    c.volume_bounces = 0
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect = 6.0
    c.blur_glossy = 0.6
    c.use_light_tree = True
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.denoising_prefilter = "ACCURATE"
    sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = 3840, 2160
    vl = sc.view_layers[0]
    vl.use_pass_position = True
    vl.use_pass_z = True
    vl.pass_alpha_threshold = 0.5
    sc.view_settings.view_transform = "AgX"
    for m in bpy.data.materials:
        if m.name in ("RL_led_line", "RL_led_cool", "RL_led_warm", "RL_led_pool", "RL_city"):
            m.cycles.emission_sampling = "NONE"
