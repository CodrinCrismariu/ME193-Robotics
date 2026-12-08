"""Reopen a baked native performance, measure its actual dermal/deform vertices and pose."""
import argparse,json,sys
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
args=argparse.ArgumentParser();args.add_argument('output',type=Path);args.add_argument('--render',action='store_true')
a=args.parse_args(sys.argv[sys.argv.index('--')+1:]);out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
s=bpy.context.scene;rig=bpy.data.objects['RIG-Vincent'];p=rig.pose.bones;head=bpy.data.objects['GEO-vincent_head']
sub=head.modifiers['Subsurf'];vis=sub.show_viewport
sub.show_viewport=False
base=np.array([head.matrix_world@v.co for v in head.data.vertices])
# Same anatomical cross-sections on the native Blender Studio 4308 vertex head.
# The four central/left upper and lower edge vertices continue into mirrored native edge loops.
l=np.array([3657,2837,2834,2830],int);r=np.array([4042,3216,3217,2844],int)
def mirrored(ids):
    xyz=base[ids].copy();xyz[:,0]*=-1
    return np.argmin(np.linalg.norm(base[:,None]-xyz[None],axis=-1),axis=0)
u=np.r_[mirrored(l[1:])[::-1],l];d=np.r_[mirrored(r[1:])[::-1],r]
read=[]
for f in range(s.frame_start,s.frame_end+1):
    s.frame_set(f);dep=bpy.context.evaluated_depsgraph_get()
    obj=head.evaluated_get(dep)
    verts=np.array([obj.matrix_world@obj.data.vertices[i].co for i in np.r_[u,d]])
    # Undo skull rotation to measure vertical gap and true lateral extent independently of head turns.
    M=p['head_fk'].matrix@p['head_fk'].bone.matrix_local.inverted()
    local=(verts-np.array(M.translation))@np.array(M.to_3x3().normalized())
    n=len(u);gap=1000*(local[:n,2]-local[n:,2])
    width=1000*np.linalg.norm(np.array(p['mouth_corner_L'].head)-p['mouth_corner_R'].head)
    points={z:list(p[z].head) for z in ('head_fk','lip_up_1_def_L','lip_low_1_def_L','hand_def_L','hand_def_R','arm_def_L','arm_def_R','foot_fk_L','foot_fk_R','shin_fk_L','shin_fk_R','master_torso')}
    read.append(dict(frame=f,seconds=(f-1)/s.render.fps,vertical_gap_mm=np.round(gap,3).tolist(),inner_width_handle_mm=round(width,3),head_local_lips_mm=np.round(1000*local,3).tolist(),points=points))
sub.show_viewport=vis
def sel(i):return read[min(i,len(read)-1)]
result=dict(vertex_count=len(base),upper_vertex=u.tolist(),lower_vertex=d.tolist(),action=rig.animation_data.action.name,face_shapes=len(head.data.shape_keys.key_blocks),points=read,
        camera_names=[o.name for o in s.objects if o.type=='CAMERA'],packed_voice=[(snd.name,bool(snd.packed_file)) for snd in bpy.data.sounds],
        mat_counts={name:len(bpy.data.objects[name].material_slots) for name in ('GEO-vincent_head','GEO-vincent_body')})
(out/'native-performance.json').write_text(json.dumps(result),encoding='utf8')
if a.render:
    s.render.engine='CYCLES';s.cycles.samples=6;s.cycles.use_denoising=True;s.render.threads_mode='FIXED';s.render.threads=3
    s.render.resolution_x=470;s.render.resolution_y=520;s.render.resolution_percentage=100;s.render.use_sequencer=False
    for index in [4,22,25,min(70,len(read)-1)]:
        s.frame_set(index+1);s.camera=bpy.data.objects['Teaching']
        s.render.filepath=str(out/('teaching-%03d.png'%index));bpy.ops.render.render(write_still=True)
    for index in [4,22,25,min(70,len(read)-1)]:
        s.frame_set(index+1);s.camera=bpy.data.objects['Reference front']
        origin=s.camera.location.copy();scale=s.camera.data.ortho_scale
        # Position the existing proof camera at the actor's own moving lips in this frame.
        center=(p['lip_up_1_def_L'].head+p['lip_low_1_def_L'].head)/2
        s.camera.location=center+Vector((0,-2.55,.065));s.camera.rotation_euler=(center-s.camera.location).to_track_quat('-Z','Y').to_euler()
        s.camera.data.ortho_scale=.173;s.render.resolution_x=450;s.render.resolution_y=270
        s.render.filepath=str(out/('mouth-%03d.png'%index));bpy.ops.render.render(write_still=True)
        s.camera.location=origin;s.camera.data.ortho_scale=scale
print('NATIVE VERIFIED', len(read),len(u),[sel(i)['vertical_gap_mm'][3] for i in (4,22,25,70)])
