"""Path-trace one view to a linear EXR (+ position pass).
python render.py file.blend CAMERA out.exr --res 3840 2160 --spp 160 [--night] [--loc x y z --tgt x y z --lens mm]"""
import argparse
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("blend"); ap.add_argument("cam"); ap.add_argument("out")
ap.add_argument("--res", nargs=2, type=int, default=[3840, 2160])
ap.add_argument("--spp", type=int, default=160)
ap.add_argument("--thr", type=float, default=0.02)
ap.add_argument("--crop", nargs=4, type=float, help="x0 x1 y0 y1 fractions, y up")
ap.add_argument("--night", action="store_true")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--loc", nargs=3, type=float); ap.add_argument("--tgt", nargs=3, type=float); ap.add_argument("--lens", type=float)
ap.add_argument("--sun", nargs=2, type=float); ap.add_argument("--fstop", type=float); ap.add_argument("--focus", nargs=3, type=float)
a = ap.parse_args()
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
from rainlight import scene, cameras
sc = bpy.context.scene
c = dict(cameras.CAMS.get(a.cam, dict(loc=(0, -25, 3), tgt=(0, 0, 9), lens=18)))
for k in ("loc", "tgt", "lens", "fstop", "focus"):
    if getattr(a, k) is not None:
        c[k] = getattr(a, k)
ob = bpy.data.objects.get(a.cam)
if ob is None:
    ob = bpy.data.objects.new(a.cam, bpy.data.cameras.new(a.cam))
    sc.collection.objects.link(ob)
scene.set_cam(ob, **{k: v for k, v in c.items() if k in ("loc", "tgt", "lens", "fstop", "focus", "shift")})
sc.camera = ob
if a.sun:
    import math
    from mathutils import Vector
    az, el = map(math.radians, a.sun)
    d = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    bpy.data.objects["Sun"].rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
if a.night:
    scene.night(sc)
sc.render.resolution_x, sc.render.resolution_y = a.res
if a.crop:
    sc.render.use_border = sc.render.use_crop_to_border = True
    sc.render.border_min_x, sc.render.border_max_x, sc.render.border_min_y, sc.render.border_max_y = a.crop
sc.cycles.samples, sc.cycles.adaptive_threshold = a.spp, a.thr
if a.threads:
    sc.render.threads_mode, sc.render.threads = "FIXED", a.threads
im = sc.render.image_settings
if hasattr(im, "media_type"):
    im.media_type = "MULTI_LAYER_IMAGE"
im.file_format = "OPEN_EXR_MULTILAYER"
im.color_depth = "32"
im.exr_codec = "ZIP"
sc.render.filepath = os.path.abspath(a.out)
t = time.time()
bpy.ops.render.render(write_still=True)
print("RENDERED", a.out, round(time.time() - t, 1), "s", flush=True)
