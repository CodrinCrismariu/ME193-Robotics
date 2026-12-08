"""Print the world-space bounding box of each large mesh in a saved stage."""
import bpy
from mathutils import Vector
import numpy as np
s=bpy.context.scene
for o in s.objects:
    if o.type!="MESH":continue
    limits=np.stack([o.matrix_world@Vector(p) for p in o.bound_box])
    if np.ptp(limits,axis=0).max()>.96:
        print(o.name,[c.name for c in o.users_collection],limits.min(0).round(3),limits.max(0).round(3),flush=True)

