"""Run in Blender. Make non-overlapping UV charts while preserving the DA3 mesh's original triangle order."""
from pathlib import Path
import sys
import bpy
import numpy as np

folder=Path(sys.argv[sys.argv.index("--")+1]).resolve()
with np.load(folder/"surface-for-uv.npz") as source:
    vertices=source["vertices"]; faces=source["faces"]
bpy.ops.wm.read_factory_settings(use_empty=True)
mesh=bpy.data.meshes.new("DA3 fixed surface")
mesh.from_pydata(vertices.tolist(), [], faces.tolist())
mesh.update()
obj=bpy.data.objects.new("DA3 fixed surface",mesh)
bpy.context.collection.objects.link(obj);bpy.context.view_layer.objects.active=obj;obj.select_set(True)
bpy.ops.object.mode_set(mode="EDIT");bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=1.23,island_margin=.0007,area_weight=.85,correct_aspect=True)
bpy.ops.object.mode_set(mode="OBJECT")
uv=np.empty((len(mesh.loops),2),"f4");mesh.uv_layers.active.data.foreach_get("uv",uv.ravel())
indices=np.empty(len(mesh.loops),"i4");mesh.loops.foreach_get("vertex_index",indices)
assert np.array_equal(indices.reshape(-1,3),faces)
np.savez_compressed(folder/"corner-unwrapping.npz",faces=faces,face_uv=uv.reshape(-1,3,2))
print(f"Unwrapped {len(mesh.polygons):,} original triangles with the same corner order")

