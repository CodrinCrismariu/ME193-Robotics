"""Apply Blender Catmull-Clark subdivision to a fitted polo cage with UVs and bone weights."""
from pathlib import Path
import sys

import bpy
import numpy as np


def subdivide(source, output):
    with np.load(source) as data:
        xyz=data["vertices"]
        polygons=np.split(data["corners"],np.cumsum(data["sizes"])[:-1])
        uvs=data["corner_uv"]
        weights=data["weights"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh=bpy.data.meshes.new("Polo pattern")
    mesh.from_pydata(xyz,[],[face.tolist() for face in polygons])
    mesh.update()
    layer=mesh.uv_layers.new(name="Garment UV")
    layer.data.foreach_set("uv",uvs.astype("f4").ravel())
    shirt=bpy.data.objects.new("Fitted polo",mesh)
    bpy.context.scene.collection.objects.link(shirt)
    for i in range(weights.shape[1]):
        group=shirt.vertex_groups.new(name=str(i))
        for v in np.flatnonzero(weights[:,i]>.000001):
            group.add([int(v)],float(weights[v,i]),'REPLACE')
    modifier=shirt.modifiers.new("Smooth sewn panels","SUBSURF")
    modifier.levels=2
    modifier.render_levels=2
    modifier.uv_smooth='PRESERVE_BOUNDARIES'
    modifier.boundary_smooth='PRESERVE_CORNERS'
    evaluated=shirt.evaluated_get(bpy.context.evaluated_depsgraph_get())
    result=evaluated.to_mesh(preserve_all_data_layers=True,depsgraph=bpy.context.evaluated_depsgraph_get())
    result.calc_loop_triangles()
    verts=np.empty(len(result.vertices)*3,"f4")
    result.vertices.foreach_get("co",verts)
    vertices=verts.reshape(-1,3)
    values=np.zeros((len(vertices),weights.shape[1]),"f4")
    for vertex in result.vertices:
        for group in vertex.groups:
            values[vertex.index,group.group]=group.weight
    used=np.maximum(values.sum(axis=1,keepdims=True),1e-9)
    values/=used
    f=np.array([t.vertices[:] for t in result.loop_triangles],"i4")
    loops=np.array([t.loops[:] for t in result.loop_triangles],"i4")
    uv=np.empty(len(result.loops)*2,"f4")
    result.uv_layers.active.data.foreach_get("uv",uv)
    np.savez_compressed(output,vertices=vertices,weights=values,faces=f,uv=uv.reshape(-1,2)[loops])
    evaluated.to_mesh_clear()


if __name__=="__main__":
    paths=sys.argv[sys.argv.index("--")+1:]
    subdivide(*map(Path,paths))

