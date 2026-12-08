"""Run in Blender to unwrap the learned triangles without changing their positions."""
import bpy
import numpy as np
from pathlib import Path
import sys
base=Path(sys.argv[sys.argv.index("--")+1]).resolve();src=np.load(base/"surface-for-uv.npz")
bpy.ops.wm.read_factory_settings(use_empty=True)
mesh=bpy.data.meshes.new("Learned geometry");mesh.from_pydata(src["v"].tolist(),[],src["f"].tolist());mesh.update()
obj=bpy.data.objects.new("Head",mesh);bpy.context.collection.objects.link(obj);bpy.context.view_layer.objects.active=obj;obj.select_set(True)
bpy.ops.object.mode_set(mode="EDIT");bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=1.11,island_margin=.004,area_weight=.85,correct_aspect=True)
bpy.ops.object.mode_set(mode="OBJECT")
uv=np.empty(2*len(mesh.loops),"f4");mesh.uv_layers.active.data.foreach_get("uv",uv)
ids=np.empty(len(mesh.loops),"i4");mesh.loops.foreach_get("vertex_index",ids)
assert np.array_equal(ids.reshape(-1,3),src['f'])
np.savez_compressed(base/"learned-uv.npz",uv=uv.reshape(-1,3,2), faces=src["f"])
print(len(mesh.vertices),len(mesh.polygons),"retained; wrote learned-uv.npz")

