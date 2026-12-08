"""Render a non-destructive shoulder fitting check and inspect the posed, sewn neck seam in Blender."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector, Matrix
from mathutils.kdtree import KDTree

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from character.clay_portrait.studio import OUT,adjust_studio,camera

scene=bpy.context.scene
folder=OUT/"fitting"
folder.mkdir(exist_ok=True)
rig=next(o for o in scene.objects if o.type=="ARMATURE")
bones=rig.pose.bones
scene.frame_set(4)
adjust_studio(scene)
cam=camera("Shoulder fit",[.10,-2.8,1.18],[0,-.025,1.02],.84)
scene.camera=cam
scene.render.resolution_x=624;scene.render.resolution_y=440
scene.cycles.samples=14;scene.render.threads=3


def render(name):
    scene.render.filepath=str(folder/(name+".png"))
    bpy.ops.render.render(write_still=True)


def vertices(obj):
    evaluated=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh=evaluated.to_mesh()
    coords=np.empty(3*len(mesh.vertices),"f4")
    mesh.vertices.foreach_get("co",coords)
    mat=np.array(evaluated.matrix_world)
    result=coords.reshape(-1,3)@mat[:3,:3].T+mat[:3,3]
    evaluated.to_mesh_clear()
    return result


skin=next(o for o in scene.objects if o.type=='MESH' and o.name.startswith("portrait_") and o.name.lower().endswith("_skin"))
neck=next(o for o in scene.objects if o.name=='neck_to_clavicles')
world=[o for o in scene.objects if o.type=='MESH']
# Discover the two independently skinned sides of the sewn boundary at the first posed frame.
def match():
    vv=vertices(skin);cc=vertices(neck)
    tree=KDTree(len(vv))
    for i,p in enumerate(vv):tree.insert(p,i)
    tree.balance()
    closest=[tree.find(p) for p in cc]
    distances=np.array([r[2] for r in closest])
    ids=np.flatnonzero(distances<.00010)
    if len(ids)<100:raise RuntimeError(f"Only {len(ids)} points of the sewn neck coincide after skinning.")
    return ids,np.array([closest[i][1] for i in ids])

cidx,sidx=match()
gaps=[]
for f in [0,27,53,80,106,134,160,187,214]:
    scene.frame_set(f)
    gap=np.linalg.norm(vertices(skin)[sidx]-vertices(neck)[cidx],axis=1)*1000
    gaps.append(dict(frame=f,max_mm=float(gap.max()),mean_mm=float(gap.mean())))
scene.frame_set(4)
render("recorded-pose")
measure={}
for side,sign in (("left",1),("right",-1)):
    shoulder=bones[side+"_shoulder_roll_link"];elbow=bones[side+"_elbow_link"]
    pos=shoulder.head.copy();old=(elbow.head-pos).normalized()
    target=Vector((sign*.90,-.18,-.39)).normalized()
    # Apply a world-space shoulder rotation, preserving the current pose of the elbow and hand.
    target=(rig.matrix_world.to_3x3().inverted()@target).normalized()
    delta=old.rotation_difference(target).to_matrix().to_4x4()
    shoulder.matrix=(Matrix.Translation(pos)@delta@Matrix.Translation(-pos))@shoulder.matrix
    bpy.context.view_layer.update()
    now=(elbow.head-pos).normalized()
    measure[side]=float(np.degrees(old.angle(now)))
render("raised-arms")
report={"posed_neck_samples":gaps,"coincident_boundary_indices":len(cidx),"shoulder_rotation_from_recorded_degrees":measure,
        "meaning":"Raised shoulders are an isolated fitting test on the same skinned garment. The recorded learned animation in the saved character is untouched."}
(folder/"measurements.json").write_text(json.dumps(report,indent=2),encoding="utf8")
print(report,flush=True)

