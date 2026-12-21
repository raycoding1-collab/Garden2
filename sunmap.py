"""Orthographic depth map of the building as seen from the sun (used by post.py for light shafts)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
from mathutils import Vector

blend, out = sys.argv[1:3]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 3072
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(blend))
from rainlight import scene
sc = bpy.context.scene
sun = scene.SUN_DIR
origin = np.array([-4.0, 0.0, 16.0])
cam = bpy.data.cameras.new("SunCam")
ob = bpy.data.objects.new("SunCam", cam)
sc.collection.objects.link(ob)
cam.type, cam.ortho_scale = "ORTHO", 92.0
cam.clip_end = 400
ob.location = Vector(origin + sun * 120)
ob.rotation_euler = Vector(-sun).to_track_quat("-Z", "Y").to_euler()
bpy.context.view_layer.update()
M = np.array(ob.matrix_world)
sc.camera = ob
bpy.data.collections["Exterior"].hide_render = True
sc.render.resolution_x = sc.render.resolution_y = N
c = sc.cycles
c.samples, c.use_denoising, c.use_adaptive_sampling, c.max_bounces = 1, False, False, 0
c.transparent_max_bounces = 24
c.pixel_filter_type = "BOX"
c.filter_width = 0.01
im = sc.render.image_settings
im.media_type, im.file_format, im.color_depth = "MULTI_LAYER_IMAGE", "OPEN_EXR_MULTILAYER", "32"
p = os.path.abspath(out) + ".exr"
sc.render.filepath = p
bpy.ops.render.render(write_still=True)
from post import load
_, pos, _ = load(p)
h = (pos - origin.astype(np.float32)) @ sun.astype(np.float32)
h[(np.abs(pos).sum(-1) == 0)] = -1e4
np.savez_compressed(out, sm=h[::-1].copy(), sun=sun, origin=origin, ax=M[:3, 0], ay=M[:3, 1], scale=N / 92.0)
os.remove(p)
print("sun map", h.shape, float((h > -1e3).mean()))
