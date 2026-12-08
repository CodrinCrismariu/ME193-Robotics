"""Record the actual material graph, rest transforms and available editing controls of the native asset."""
from pathlib import Path
import json
import bpy
import numpy as np
from mathutils import Vector

out=Path(__file__).resolve().parents[1]/"assets/likeness/private/human-base/vincent"
s=bpy.context.scene
def val(x):
    try:return list(x)
    except TypeError:return x
def nodes(m):
    tree=m.node_tree
    if not tree:return []
    return [dict(name=n.name,kind=n.bl_idname,inputs={p.name:val(p.default_value) for p in n.inputs
                      if hasattr(p,"default_value") and p.name in ("Color","Base Color","Roughness","Scale","Strength","Metallic","Value","Fac","Color1","Color2")},
                 image=n.image.name if n.type=="TEX_IMAGE" and n.image else None,
                 group=n.node_tree.name if n.type=="GROUP" and n.node_tree else None)
            for n in tree.nodes]
M={}
for m in bpy.data.materials:
    if not m.name.startswith("vincent"):continue
    M[m.name]=dict(diff=list(m.diffuse_color),nodes=nodes(m),links=[(e.from_node.name,e.from_socket.name,e.to_node.name,e.to_socket.name) for e in m.node_tree.links] if m.node_tree else [])
actual={};deps=bpy.context.evaluated_depsgraph_get()
for o in s.objects:
    if o.type=='MESH' and o.name.startswith('GEO-vincent') and not o.hide_render:
        e=o.evaluated_get(deps)
        bounds=np.array([e.matrix_world@Vector(p) for p in e.bound_box])
        actual[o.name]=dict(bounds=[bounds.min(0).round(5).tolist(),bounds.max(0).round(5).tolist()],
                       matrix=np.array(o.matrix_world).round(6).tolist(),
                       shape_values={key.name:round(key.value,2) for key in o.data.shape_keys.key_blocks if abs(key.value)>.001} if o.data.shape_keys else {},
                       uv=[u.name for u in o.data.uv_layers])
data=dict(scene=s.name,frame=s.frame_current,engine=s.render.engine,render_size=[s.render.resolution_x,s.render.resolution_y],
          world=s.world.name if s.world else None,view=s.view_settings.view_transform,
          mats=M,live=actual,collections=[(c.name,c.hide_render,c.hide_viewport) for c in bpy.data.collections],
          images=[(i.name,list(i.size),i.filepath,bool(i.packed_file)) for i in bpy.data.images],
          lights=[(o.name,o.type) for o in s.objects if o.type in ("CAMERA","LIGHT")])
(out/"material-audit.json").write_text(json.dumps(data,indent=2),encoding="utf8")
print("Inspected",len(M),len(actual))

