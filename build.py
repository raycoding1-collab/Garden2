"""python build.py out.blend  -> generates the whole project from code."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from rainlight import scene

scene.build()
out = os.path.abspath(sys.argv[1])
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
print("saved", out, os.path.getsize(out) / 1e6, "MB")
