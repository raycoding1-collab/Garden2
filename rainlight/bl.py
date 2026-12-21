"""Rainlight - numpy meshes -> Blender datablocks, plus geometry-nodes instancing."""
import bpy
import numpy as np
from .palette import MATS


def to_mesh(M, name, mats):
    used = np.unique(M.m)
    remap = np.zeros(len(MATS), int)
    remap[used] = np.arange(len(used))
    tri = M.f[:, 3] < 0
    cnt = np.where(tri, 3, 4)
    loops = M.f[M.f >= 0]
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(M.v))
    me.vertices.foreach_set("co", M.v.astype(np.float32).ravel())
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops.astype(np.int32))
    me.polygons.add(len(cnt))
    me.polygons.foreach_set("loop_start", start.astype(np.int32))
    me.polygons.foreach_set("material_index", remap[M.m].astype(np.int32))
    me.polygons.foreach_set("use_smooth", M.smooth)
    uv = me.uv_layers.new(name="UV")
    uv.uv.foreach_set("vector", M.uv[loops].astype(np.float32).ravel())
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.c_[M.c, np.ones(len(M.c))].astype(np.float32).ravel())
    for u in used:
        me.materials.append(mats[MATS[u]])
    me.update(calc_edges=True)
    return me


def coll(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def add(M, name, mats, collection):
    ob = bpy.data.objects.new(name, to_mesh(M, name, mats))
    collection.objects.link(ob)
    return ob


def _group():
    g = bpy.data.node_groups.get("RL_Scatter")
    if g:
        return g
    g = bpy.data.node_groups.new("RL_Scatter", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Species", in_out="INPUT", socket_type="NodeSocketCollection")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = g.nodes, g.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    ci = N.new("GeometryNodeCollectionInfo")
    ci.transform_space = "RELATIVE"
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    ip = N.new("GeometryNodeInstanceOnPoints")
    ip.inputs["Pick Instance"].default_value = True

    def attr(name, typ):
        a = N.new("GeometryNodeInputNamedAttribute")
        a.data_type = typ
        a.inputs[0].default_value = name
        return a.outputs[0]

    L.new(gi.outputs[0], ip.inputs["Points"])
    L.new(gi.outputs[1], ci.inputs[0])
    L.new(ci.outputs[0], ip.inputs["Instance"])
    L.new(attr("vid", "INT"), ip.inputs["Instance Index"])
    e = N.new("FunctionNodeEulerToRotation")
    L.new(attr("rot", "FLOAT_VECTOR"), e.inputs[0])
    L.new(e.outputs[0], ip.inputs["Rotation"])
    L.new(attr("scl", "FLOAT_VECTOR"), ip.inputs["Scale"])
    L.new(ip.outputs[0], go.inputs[0])
    return g


def euler_from_R(R):
    """Rotation matrices -> XYZ euler (Blender convention, R = Rz Ry Rx)."""
    sy = np.hypot(R[:, 0, 0], R[:, 1, 0])
    return np.stack([np.arctan2(R[:, 2, 1], R[:, 2, 2]), np.arctan2(-R[:, 2, 0], sy), np.arctan2(R[:, 1, 0], R[:, 0, 0])], -1)


def scatter(name, src_coll, pos, R, scl, vid, collection):
    pos = np.asarray(pos, np.float32)
    n = len(pos)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set("co", pos.ravel())
    scl = np.asarray(scl, np.float32)
    if scl.ndim == 1:
        scl = np.repeat(scl[:, None], 3, 1)
    for k, t, d in (("rot", "FLOAT_VECTOR", euler_from_R(np.asarray(R))), ("scl", "FLOAT_VECTOR", scl)):
        me.attributes.new(k, t, "POINT").data.foreach_set("vector", d.astype(np.float32).ravel())
    me.attributes.new("vid", "INT", "POINT").data.foreach_set("value", np.asarray(vid, np.int32))
    me.update()
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    m = ob.modifiers.new("Scatter", "NODES")
    m.node_group = _group()
    sid = [i.identifier for i in m.node_group.interface.items_tree if i.name == "Species"][0]
    sock = getattr(m.properties.inputs, sid)       # Blender 5.3 modifier inputs are typed property groups
    sock.value = src_coll
    return ob
