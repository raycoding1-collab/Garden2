"""Rainlight - procedural Cycles materials (no image textures anywhere)."""
import bpy
from .palette import MATS


class NT:
    """Tiny node-tree builder."""

    def __init__(self, mat):
        self.t = mat.node_tree
        self.t.nodes.clear()
        self.out = self.t.nodes.new("ShaderNodeOutputMaterial")

    def n(self, typ, inp=None, **props):
        nd = self.t.nodes.new(typ)
        for k, v in props.items():
            setattr(nd, k, v)
        for k, v in (inp or {}).items():
            s = nd.inputs[k]
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, s)
            elif isinstance(v, bpy.types.Node):
                self.t.links.new(v.outputs[0], s)
            else:
                if hasattr(s.default_value, "__len__") and not isinstance(v, str):
                    v = tuple(v)
                    if len(s.default_value) == 4 and len(v) == 3:
                        v = v + (1.0,)
                s.default_value = v
        return nd

    def math(self, op, a, b=0.0, c=None, clamp=False):
        i = {0: a, 1: b}
        if c is not None:
            i[2] = c
        return self.n("ShaderNodeMath", i, operation=op, use_clamp=clamp).outputs[0]

    def mix(self, f, a, b, mode="MIX"):
        nd = self.n("ShaderNodeMix", None, data_type="RGBA", blend_type=mode)
        for k, v in ((0, f), (6, a), (7, b)):
            s = nd.inputs[k]
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, s)
            else:
                s.default_value = v if k == 0 else (tuple(v) + (1.0,) if len(v) == 3 else v)
        return nd.outputs[2]

    def ramp(self, f, stops):
        nd = self.n("ShaderNodeValToRGB", {0: f})
        e = nd.color_ramp.elements
        while len(e) < len(stops):
            e.new(0.5)
        for x, (p, c) in zip(e, stops):
            x.position = p
            x.color = tuple(c) + (1.0,) if hasattr(c, "__len__") else (c, c, c, 1)
        return nd.outputs[0]

    def noise(self, vec, scale=5.0, detail=4.0, rough=0.55, dist=0.0, out=0):
        return self.n("ShaderNodeTexNoise", {"Vector": vec, "Scale": scale, "Detail": detail, "Roughness": rough, "Distortion": dist}).outputs[out]

    def uv(self):
        return self.n("ShaderNodeUVMap", uv_map="UV").outputs[0]

    def col(self):
        return self.n("ShaderNodeVertexColor", layer_name="Col").outputs[0]

    def pos(self):
        return self.n("ShaderNodeNewGeometry").outputs["Position"]

    def sep(self, v):
        return self.n("ShaderNodeSeparateXYZ", {0: v}).outputs

    def scale(self, v, s):
        return self.n("ShaderNodeVectorMath", {0: v, 1: s}, operation="MULTIPLY").outputs[0]

    def bump(self, h, strength=0.3, dist=0.02, normal=None):
        i = {"Height": h, "Strength": strength, "Distance": dist}
        if normal is not None:
            i["Normal"] = normal
        return self.n("ShaderNodeBump", i).outputs[0]

    def pbr(self, **k):
        names = {"base": "Base Color", "rough": "Roughness", "metal": "Metallic", "spec": "Specular IOR Level", "normal": "Normal",
                 "coat": "Coat Weight", "coat_rough": "Coat Roughness", "trans": "Transmission Weight", "ior": "IOR", "sss": "Subsurface Weight",
                 "sheen": "Sheen Weight"}
        return self.n("ShaderNodeBsdfPrincipled", {names[a]: b for a, b in k.items()}).outputs[0]

    def mixs(self, f, a, b):
        return self.n("ShaderNodeMixShader", {0: f, 1: a, 2: b}).outputs[0]

    def end(self, s):
        self.t.links.new(s, self.out.inputs[0])


def leaf(n, waxy=False, petal=False):
    uv = n.uv()
    s = n.sep(uv)
    info = n.n("ShaderNodeObjectInfo").outputs["Random"]
    across = n.math("ABSOLUTE", n.math("SUBTRACT", s[0], 0.5))
    rib = n.math("SUBTRACT", 1.0, n.math("SMOOTH_MIN", n.math("MULTIPLY", across, 26.0 if waxy else 18.0), 1.0, 0.1), clamp=True)
    side = n.math("SINE", n.math("MULTIPLY", n.math("SUBTRACT", s[1], n.math("MULTIPLY", across, 0.55)), 95.0 if waxy else 60.0))
    side = n.math("POWER", n.math("MULTIPLY_ADD", side, 0.5, 0.5), 5.0)
    veins = n.math("MAXIMUM", rib, n.math("MULTIPLY", side, 0.30 if waxy else 0.18), clamp=True)
    c = n.col()
    if petal:
        base = c
    else:
        hsv = n.n("ShaderNodeHueSaturation", {"Hue": n.math("MULTIPLY_ADD", info, 0.045, 0.4775), "Saturation": 1.0,
                                             "Value": n.math("MULTIPLY_ADD", info, 0.45, 0.80), "Color": c}).outputs[0]
        mott = n.noise(n.n("ShaderNodeTexCoord").outputs["Object"], 7.0, 3)
        hsv = n.mix(n.math("MULTIPLY", mott, 0.45), hsv, n.mix(1.0, hsv, (0.62, 0.70, 0.5), "MULTIPLY"))
        base = n.mix(n.math("MULTIPLY", veins, 0.5), hsv, n.mix(1.0, hsv, (2.0, 1.75, 1.6), "MULTIPLY"))
    nb = n.bump(veins, 0.25, 0.004)
    p = n.pbr(base=base, rough=0.36 if waxy else (0.55 if petal else 0.45), spec=0.5 if waxy else 0.35, normal=nb)
    tr = n.n("ShaderNodeBsdfTranslucent", {"Color": n.mix(1.0, base, (1.9, 1.7, 0.75) if not petal else (1.0, 0.95, 0.95), "MULTIPLY"), "Normal": nb}).outputs[0]
    n.end(n.mixs(0.36 if waxy else (0.45 if petal else 0.44), p, tr))


def build():
    M = {}

    def new(name):
        m = bpy.data.materials.get("RL_" + name) or bpy.data.materials.new("RL_" + name)
        if hasattr(m, "use_nodes") and m.node_tree is None:
            m.use_nodes = True
        m.use_fake_user = True
        M[name] = m
        return NT(m)

    leaf(new("leaf"))
    leaf(new("leaf_waxy"), waxy=True)
    leaf(new("petal"), petal=True)

    n = new("bark")
    uv, c = n.uv(), n.col()
    f = n.noise(n.scale(uv, (22, 2.2, 1)), 1.0, 6, 0.65)
    g = n.noise(n.n("ShaderNodeTexCoord").outputs["Object"], 3.0, 4)
    col = n.mix(f, n.mix(1.0, c, (0.45, 0.42, 0.40), "MULTIPLY"), n.mix(1.0, c, (1.7, 1.65, 1.6), "MULTIPLY"))
    col = n.mix(n.ramp(g, [(0.50, 0.0), (0.66, 0.75)]), col, (0.055, 0.105, 0.022))
    n.end(n.pbr(base=col, rough=0.85, spec=0.2, normal=n.bump(f, 0.8, 0.03)))

    n = new("stem")
    n.end(n.pbr(base=n.col(), rough=0.45, spec=0.4))

    n = new("moss")
    P = n.pos()
    f = n.noise(P, 9.0, 6, 0.7)
    col = n.mix(f, (0.022, 0.055, 0.010), (0.12, 0.22, 0.030))
    n.end(n.pbr(base=n.mix(1.0, col, n.col(), "MULTIPLY"), rough=0.95, spec=0.1, sheen=0.4, normal=n.bump(n.noise(P, 60.0, 4, 0.7), 0.9, 0.03)))

    n = new("soil")
    P = n.pos()
    n.end(n.pbr(base=n.mix(n.noise(P, 12, 5), (0.012, 0.009, 0.006), (0.055, 0.038, 0.024)), rough=0.95, spec=0.15, normal=n.bump(n.noise(P, 30, 5), 0.8, 0.03)))

    def wood(name, a, b, rough):
        """glue-laminated timber: 40 mm lamellas, each with its own tone, long grain and fine pores"""
        n = new(name)
        uv = n.uv()
        s = n.sep(uv)
        lam = n.math("DIVIDE", s[0], 0.042)
        lid = n.math("FLOOR", lam)
        rnd = n.n("ShaderNodeTexWhiteNoise", {"W": lid}, noise_dimensions="1D").outputs[0]
        shifted = n.n("ShaderNodeCombineXYZ", {0: s[0], 1: n.math("ADD", s[1], n.math("MULTIPLY", rnd, 37.0)), 2: rnd}).outputs[0]
        warp = n.noise(n.scale(shifted, (14, 0.5, 1)), 1.0, 4, 0.6, 1.2)
        g = n.noise(n.scale(shifted, (120, 1.6, 1)), 1.0, 5, 0.65, 0.8)
        pores = n.noise(n.scale(shifted, (420, 9.0, 1)), 1.0, 2)
        col = n.mix(n.ramp(n.math("ADD", n.math("MULTIPLY", g, 0.6), n.math("MULTIPLY", warp, 0.4)), [(0.34, 0.0), (0.64, 1.0)]), a, b)
        col = n.mix(1.0, col, n.mix(rnd, (0.78, 0.75, 0.71), (1.12, 1.10, 1.06)), "MULTIPLY")
        col = n.mix(n.ramp(pores, [(0.60, 0.0), (0.74, 0.35)]), col, n.mix(1.0, col, (0.45, 0.38, 0.30), "MULTIPLY"))
        seam = n.math("GREATER_THAN", n.math("FRACT", lam), 0.955)
        col = n.mix(n.math("MULTIPLY", seam, 0.45), col, (0.10, 0.058, 0.030))
        n.end(n.pbr(base=col, rough=n.math("MULTIPLY_ADD", g, 0.15, rough - 0.05), spec=0.35, normal=n.bump(g, 0.18, 0.004)))

    wood("timber", (0.285, 0.165, 0.080), (0.53, 0.355, 0.195), 0.46)
    wood("timber_dark", (0.16, 0.085, 0.042), (0.30, 0.17, 0.085), 0.42)

    n = new("deck")         # transverse planks: uv.y runs along the walk in metres
    uv = n.uv()
    s = n.sep(uv)
    pl = n.math("DIVIDE", s[1], 0.145)
    rnd = n.n("ShaderNodeTexWhiteNoise", {"W": n.math("FLOOR", pl)}, noise_dimensions="1D").outputs[0]
    gap = n.math("GREATER_THAN", n.math("FRACT", pl), 0.055)
    g = n.noise(n.scale(uv, (1.4, 60, 1)), 1.0, 5, 0.6, 0.6)
    col = n.mix(g, (0.21, 0.125, 0.066), (0.34, 0.215, 0.115))
    col = n.mix(1.0, col, n.mix(rnd, (0.72, 0.70, 0.68), (1.18, 1.15, 1.10)), "MULTIPLY")
    col = n.mix(gap, (0.018, 0.012, 0.008), col)
    n.end(n.pbr(base=col, rough=n.math("MULTIPLY_ADD", g, 0.18, 0.38), spec=0.4, normal=n.bump(gap, 0.5, 0.012)))

    n = new("white")
    P = n.pos()
    n.end(n.pbr(base=n.mix(n.noise(P, 0.7, 4), (0.72, 0.70, 0.665), (0.80, 0.785, 0.75)), rough=n.math("MULTIPLY_ADD", n.noise(P, 5, 3), 0.15, 0.30), spec=0.45))

    n = new("steel")
    n.end(n.pbr(base=(0.42, 0.42, 0.41), metal=0.9, rough=0.34))
    n = new("bronze")
    n.end(n.pbr(base=(0.60, 0.40, 0.215), metal=1.0, rough=n.math("MULTIPLY_ADD", n.noise(n.pos(), 14, 3), 0.14, 0.20)))

    def thin_glass(name, tint, rough=0.0, boost=1.0, ior=1.5):
        n = new(name)
        fr = n.math("MULTIPLY", n.n("ShaderNodeFresnel", {"IOR": ior}).outputs[0], boost, clamp=True)
        lp = n.n("ShaderNodeLightPath").outputs
        cam = n.math("MAXIMUM", lp["Is Camera Ray"], lp["Is Glossy Ray"])
        tr = n.n("ShaderNodeBsdfTransparent", {0: tint}).outputs[0]
        gl = n.n("ShaderNodeBsdfAnisotropic", {"Color": (1, 1, 1), "Roughness": rough}).outputs[0]
        n.end(n.mixs(n.math("MULTIPLY", fr, cam), tr, gl))

    thin_glass("glass_roof", (0.90, 0.96, 0.95), 0.02, 0.8)
    thin_glass("glass_rail", (0.93, 0.975, 0.955), 0.0, 0.20)      # low-iron, anti-reflective

    n = new("glass_drop")
    lp = n.n("ShaderNodeLightPath").outputs
    gl = n.n("ShaderNodeBsdfGlass", {"Color": (0.97, 1.0, 1.0), "Roughness": 0.0, "IOR": 1.45}).outputs[0]
    n.end(n.mixs(n.math("MAXIMUM", lp["Is Shadow Ray"], lp["Is Diffuse Ray"]), gl, n.n("ShaderNodeBsdfTransparent", {0: (0.9, 0.95, 0.95)}).outputs[0]))

    def led(name, col, st):
        n = new(name)
        n.end(n.n("ShaderNodeEmission", {0: col, 1: st}).outputs[0])

    led("led_warm", (1.0, 0.62, 0.30), 4.0)
    led("led_cool", (0.45, 0.85, 1.0), 6.0)
    led("led_line", (1.0, 0.74, 0.46), 7.0)
    led("led_pool", (0.20, 0.85, 0.80), 1.6)
    led("lamp", (1.0, 0.70, 0.40), 14.0)

    n = new("rock")
    P = n.pos()
    s = n.sep(P)
    w = n.noise(P, 0.45, 5, 0.6)
    lay = n.noise(n.n("ShaderNodeCombineXYZ", {0: n.math("MULTIPLY", w, 1.4), 1: 0.0, 2: n.math("MULTIPLY", s[2], 2.3)}).outputs[0], 1.0, 7, 0.72)
    col = n.ramp(lay, [(0.28, (0.030, 0.030, 0.029)), (0.45, (0.085, 0.078, 0.068)), (0.56, (0.17, 0.15, 0.125)), (0.72, (0.27, 0.235, 0.19))])
    nz = n.sep(n.n("ShaderNodeNewGeometry").outputs["Normal"])[2]
    mo = n.noise(P, 1.1, 5, 0.65)
    mk = n.math("MULTIPLY", n.ramp(nz, [(0.30, 0.0), (0.75, 1.0)]), n.ramp(mo, [(0.40, 0.0), (0.52, 1.0)]))
    drip = n.ramp(n.noise(n.scale(P, (1.6, 1.6, 0.22)), 1.0, 5), [(0.54, 0.0), (0.66, 0.8)])
    mk = n.math("MAXIMUM", mk, drip, clamp=True)
    fine = n.noise(P, 26, 5, 0.7)
    mossc = n.mix(n.noise(P, 14, 5), (0.022, 0.060, 0.010), (0.105, 0.200, 0.026))
    bp = n.bump(lay, 0.65, 0.10, n.bump(fine, 0.5, 0.02))
    wet = n.math("MULTIPLY_ADD", w, 0.7, 0.10)
    n.end(n.mixs(mk, n.pbr(base=col, rough=wet, spec=0.5, normal=bp), n.pbr(base=mossc, rough=0.95, spec=0.1, sheen=0.3, normal=n.bump(n.noise(P, 70, 4), 0.9, 0.03))))

    n = new("water")
    P = n.pos()
    # concentric ripples from impact points are modelled in the mesh; this adds fine chop
    chop = n.math("ADD", n.noise(n.scale(P, (1, 1, 1)), 2.2, 3, 0.5, 0.6), n.math("MULTIPLY", n.noise(P, 8.0, 2), 0.25))
    nb = n.bump(chop, 0.16, 0.05)
    fr = n.n("ShaderNodeFresnel", {"IOR": 1.33, "Normal": nb}).outputs[0]
    lp = n.n("ShaderNodeLightPath").outputs
    gl = n.n("ShaderNodeBsdfAnisotropic", {"Color": (1, 1, 1), "Roughness": 0.015, "Normal": nb}).outputs[0]
    tr = n.n("ShaderNodeBsdfTransparent", {0: (0.46, 0.70, 0.62)}).outputs[0]
    n.end(n.mixs(n.math("MULTIPLY", fr, n.math("SUBTRACT", 1.0, lp["Is Shadow Ray"])), tr, gl))

    n = new("fall")
    uv = n.uv()
    s = n.sep(uv)
    # uv.x across (m), uv.y fall distance (m): ropes of white water that fray and open up as they drop
    wob = n.math("MULTIPLY_ADD", n.noise(n.scale(uv, (0.9, 0.30, 1)), 1.0, 3), 0.30, 0.0)
    uv2 = n.n("ShaderNodeCombineXYZ", {0: n.math("ADD", s[0], wob), 1: s[1], 2: 0.0}).outputs[0]
    a = n.noise(n.scale(uv2, (7.0, 0.26, 1)), 1.0, 5, 0.62, 0.25)
    b = n.noise(n.scale(uv2, (42.0, 0.85, 1)), 1.0, 5, 0.68)
    c = n.noise(n.scale(uv2, (16.0, 2.6, 1)), 1.0, 5, 0.7)
    d = n.math("ADD", n.math("MULTIPLY", a, 0.50), n.math("ADD", n.math("MULTIPLY", b, 0.34), n.math("MULTIPLY", c, 0.22)))
    den = n.sep(n.col())[0]
    lo = n.math("MULTIPLY_ADD", den, -0.20, 0.64)
    al = n.n("ShaderNodeMapRange", {0: d, 1: lo, 2: n.math("ADD", lo, 0.15), 3: 0.0, 4: 1.0}, interpolation_type="SMOOTHSTEP").outputs[0]
    al = n.math("MULTIPLY", al, n.math("MULTIPLY", den, 1.35, clamp=True), clamp=True)
    geo = n.n("ShaderNodeNewGeometry").outputs
    # aerated water has no surface orientation: shade it with a view/up blend so it never reads as cloth
    nn = n.n("ShaderNodeVectorMath", {0: n.scale(geo["Incoming"], (0.6, 0.6, 0.3)), 1: (0.0, 0.0, 0.75)}, operation="ADD").outputs[0]
    nn = n.n("ShaderNodeVectorMath", {0: nn}, operation="NORMALIZE").outputs[0]
    tone = n.mix(n.ramp(b, [(0.36, 0.0), (0.60, 1.0)]), (0.50, 0.64, 0.68), (0.95, 0.98, 0.98))
    wat = n.mixs(0.45, n.n("ShaderNodeBsdfDiffuse", {0: tone, "Normal": nn}).outputs[0], n.n("ShaderNodeBsdfTranslucent", {0: tone, "Normal": nn}).outputs[0])
    wat = n.mixs(0.10, wat, n.n("ShaderNodeBsdfAnisotropic", {"Color": (1, 1, 1), "Roughness": 0.22, "Normal": n.bump(d, 0.4, 0.05)}).outputs[0])
    lp = n.n("ShaderNodeLightPath").outputs
    al = n.math("MULTIPLY", al, n.math("MULTIPLY_ADD", lp["Is Shadow Ray"], -0.6, 1.0))
    n.end(n.mixs(al, n.n("ShaderNodeBsdfTransparent").outputs[0], wat))

    n = new("foam")
    al = n.math("MULTIPLY", n.ramp(n.noise(n.pos(), 7.0, 6, 0.7), [(0.42, 0.0), (0.66, 0.9)]), n.sep(n.col())[0], clamp=True)
    n.end(n.mixs(al, n.n("ShaderNodeBsdfTransparent").outputs[0], n.n("ShaderNodeBsdfDiffuse", {0: (0.85, 0.92, 0.92)}).outputs[0]))

    def stone(name, a, b, chip, rough, sc=26.0):
        n = new(name)
        P = n.pos()
        v = n.n("ShaderNodeTexVoronoi", {"Vector": P, "Scale": sc})
        k = n.ramp(v.outputs["Distance"], [(0.20, 1.0), (0.32, 0.0)])
        cc = n.mix(0.6, n.mix(n.sep(v.outputs["Color"])[0], chip, (0.75, 0.72, 0.66)), (0.4, 0.37, 0.33))
        base = n.mix(n.noise(P, 1.2, 5), a, b)
        n.end(n.pbr(base=n.mix(n.math("MULTIPLY", k, 0.5), base, cc), rough=n.math("MULTIPLY_ADD", n.noise(P, 3, 4), 0.22, rough), spec=0.45, coat=0.15, coat_rough=0.12))

    stone("terrazzo", (0.60, 0.57, 0.52), (0.70, 0.67, 0.62), (0.18, 0.15, 0.12), 0.16)
    stone("paver", (0.40, 0.37, 0.33), (0.52, 0.485, 0.43), (0.12, 0.11, 0.10), 0.30, 40.0)
    stone("coping", (0.62, 0.60, 0.56), (0.72, 0.70, 0.66), (0.35, 0.33, 0.30), 0.26, 60.0)

    n = new("wall")
    P = n.pos()
    n.end(n.pbr(base=n.mix(n.noise(P, 0.9, 5), (0.30, 0.27, 0.235), (0.42, 0.385, 0.34)), rough=0.7, spec=0.3, normal=n.bump(n.noise(n.scale(P, (1, 1, 8)), 2, 5), 0.2, 0.02)))

    n = new("glow_wall")   # inhabited glazed galleries behind the terraces
    uv = n.uv()
    s = n.sep(uv)
    room = n.math("FLOOR", n.math("DIVIDE", s[0], 4.8))
    rnd = n.n("ShaderNodeTexWhiteNoise", {"W": room}, noise_dimensions="1D").outputs[0]
    hgt = n.math("DIVIDE", s[1], 5.0, clamp=True)
    cove = n.math("POWER", hgt, 2.2)
    mull = n.math("GREATER_THAN", n.math("FRACT", n.math("DIVIDE", s[0], 0.8)), 0.06)
    shelf = n.math("GREATER_THAN", n.math("FRACT", n.math("DIVIDE", s[1], 0.62)), 0.10)
    goods = n.noise(n.scale(uv, (6.0, 1.6, 1)), 1.0, 3)
    goods = n.ramp(goods, [(0.40, 0.18), (0.62, 1.0)])
    v = n.math("MULTIPLY", n.math("MULTIPLY_ADD", rnd, 0.75, 0.25), n.math("MULTIPLY_ADD", cove, 1.0, 0.30))
    v = n.math("MULTIPLY", n.math("MULTIPLY", v, mull), n.math("MULTIPLY", goods, n.math("MULTIPLY_ADD", shelf, 0.75, 0.25)))
    em = n.n("ShaderNodeEmission", {0: n.mix(rnd, (1.0, 0.50, 0.20), (1.0, 0.68, 0.40)), 1: n.math("MULTIPLY", v, 1.6)}).outputs[0]
    n.end(n.n("ShaderNodeAddShader", {0: em, 1: n.pbr(base=(0.050, 0.040, 0.032), rough=0.10, spec=0.5)}).outputs[0])

    n = new("ceiling")
    n.end(n.pbr(base=(0.045, 0.034, 0.026), rough=0.8))
    n = new("cloth")
    n.end(n.pbr(base=n.col(), rough=0.85, spec=0.2, sheen=0.3))
    n = new("skin")
    n.end(n.pbr(base=n.col(), rough=0.5, spec=0.35))

    n = new("terrain")
    P = n.pos()
    big = n.noise(P, 0.55, 5, 0.6)
    fine = n.noise(P, 14, 6, 0.7)
    soil = n.mix(fine, (0.014, 0.010, 0.007), (0.060, 0.042, 0.026))
    mossc = n.mix(fine, (0.020, 0.052, 0.009), (0.110, 0.205, 0.027))
    n.end(n.pbr(base=n.mix(n.ramp(big, [(0.42, 0.0), (0.52, 1.0)]), soil, mossc), rough=0.95, spec=0.12, sheen=0.25, normal=n.bump(n.noise(P, 34, 5, 0.7), 0.9, 0.05)))

    n = new("city")
    P = n.pos()
    s = n.sep(P)
    fl = n.math("GREATER_THAN", n.math("FRACT", n.math("DIVIDE", s[2], 3.9)), 0.30)
    cell = n.n("ShaderNodeVectorMath", {0: n.n("ShaderNodeVectorMath", {0: P, 1: (4.0, 4.0, 3.9)}, operation="DIVIDE").outputs[0]}, operation="FLOOR").outputs[0]
    lit = n.math("GREATER_THAN", n.n("ShaderNodeTexWhiteNoise", {"Vector": cell}).outputs[0], 0.62)
    em = n.n("ShaderNodeEmission", {0: (1.0, 0.70, 0.42), 1: n.math("MULTIPLY", n.math("MULTIPLY", lit, fl), 0.0)}, label="windows").outputs[0]
    pb = n.pbr(base=n.mix(fl, (0.50, 0.53, 0.55), (0.24, 0.30, 0.34)), rough=0.35, spec=0.5)
    n.end(n.n("ShaderNodeAddShader", {0: em, 1: pb}).outputs[0])
    n = new("ground_ext")
    n.end(n.pbr(base=n.mix(n.noise(n.pos(), 0.08, 5), (0.030, 0.065, 0.016), (0.075, 0.125, 0.032)), rough=0.95))
    n = new("pot")
    n.end(n.pbr(base=(0.62, 0.60, 0.565), rough=0.32, spec=0.45))

    missing = [k for k in MATS if k not in M]
    assert not missing, missing
    return M
