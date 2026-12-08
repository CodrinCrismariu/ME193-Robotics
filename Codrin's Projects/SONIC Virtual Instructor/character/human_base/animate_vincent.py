"""Apply a SONIC/SemTalk performance to Vincent's native, intact BlenRig.

Run prepare_take.py with the project Python first, then call this in Blender
with -- SOURCE_TAKE_DIRECTORY CONTROLS.npz DESTINATION.blend [--frames N].
A caller with an open neutral Blender scene can use apply(scene, take, controls).
"""
import argparse,json,sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

B=np.array([[0,1,0],[-1,0,0],[0,0,1.]])
EPS=1e-9
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from character.human_base.vincent_lips import VincentLips
def unit(x):return x/max(float(np.linalg.norm(x)),EPS)
def q(r):return Matrix(np.asarray(r).tolist()).to_quaternion()
def rot(r):return np.array(r.to_matrix())
def frame(along,thumb):
    f=unit(along);t=unit(thumb-f*(f@thumb))
    return np.stack((f,np.cross(t,f),t),axis=1)
def split(r,fraction):
    return rot(Quaternion().slerp(q(r),fraction))
def key(p,channel,f):
    p.keyframe_insert(data_path=channel,frame=int(f),group=p.name)
def native_rotate(p,value,f):
    # Original rotation mode choices are themselves controlled by BlenRig.
    orientation=q(value)
    if p.rotation_mode=='QUATERNION':
        previous=p.rotation_quaternion.copy();orientation.make_compatible(previous)
        p.rotation_quaternion=orientation;key(p,'rotation_quaternion',f)
    else:
        p.rotation_euler=orientation.to_euler(p.rotation_mode,p.rotation_euler)
        key(p,'rotation_euler',f)
def rest_rotation(p,delta,f):
    R=np.array(p.bone.matrix_local.to_3x3().normalized())
    native_rotate(p,R.T@delta@R,f)
def rest_offset(p,displacement,f):
    p.location=p.bone.matrix_local.to_3x3().inverted()@Vector(displacement)
    key(p,'location',f)
def set_world(p,position,orientation,f):
    target=Matrix.Identity(4)
    if orientation is not None:target=q(orientation).to_matrix().to_4x4()
    else:target=p.bone.matrix_local.to_quaternion().to_matrix().to_4x4()
    target.translation=Vector(position)
    opts={}
    if p.parent:opts={'parent_matrix':p.parent.matrix,'parent_matrix_local':p.parent.bone.matrix_local}
    local=p.bone.convert_local_to_pose(target,p.bone.matrix_local,invert=True,**opts)
    loc,qr,_=local.decompose();p.location=loc;key(p,'location',f)
    if orientation is not None:native_rotate(p,rot(qr),f)
def native_face(p,semantic,acoustic,f,has_semantic=True):
    c=semantic[11:].copy()
    c[22:49]=.55*acoustic[22:49]+.45*c[22:49] if has_semantic else acoustic[22:49]
    seal,dental,open_ref,round_ref,wide_ref=acoustic[51:]
    # Vincent's chin-to-hinge radius is 144 mm. The captured vowels therefore
    # take much less hinge travel than on a small robotic or anatomical head.
    roundness=max(0.,round_ref)
    open_factor=np.clip((.30+.19*open_ref)*c[24]*(1-.65*c[26])*(1-.54*roundness),0,.145)
    jaw=open_factor*(1-seal)*(1-.58*dental)
    jaw_bone=p['maxi'];jaw_bone.rotation_euler=(-jaw, .055*(c[23]-c[25]), .025*(c[25]-c[23]));key(jaw_bone,'rotation_euler',f)
    # Vincent's corrective Mouth_U keys respond to these original protrusion controls.
    spread=max(-1.,wide_ref)
    protrude=(.004*c[31]+.005*c[37]+.007*roundness)*(1-.65*seal)
    rest_offset(p['mouth_ctrl'],(0,-.65*protrude,0),f)
    upper=(.009*np.mean(c[47:49])+.002*c[42]+.0025*max(0.,spread)+.023*jaw)*(1-seal)*(1-.82*roundness)
    lower=(-.0024*np.mean(c[33:35])+.0022*c[41]+.0018*roundness)*(1-seal)
    # Lift the opening in spread vowels. This exposes the fixed upper incisors
    # while the lower lip still covers the mandibular arch; teeth stay on their own bones.
    lift=min(.0048,.055*jaw+.003*max(0.,spread))*(1-.92*roundness)*(1-seal)
    rest_offset(p['lip_up_ctrl'],(0,-.43*protrude+.00060*seal,upper+lift-.00045*seal+.0018*dental),f)
    rest_offset(p['lip_low_ctrl'],(0,-.43*protrude-.00060*seal+.0040*dental,lower+lift+.00050*seal+.0040*dental),f)
    for j,side in enumerate(('L','R')):
        sign=1-2*j
        corner=(.010*spread-.007*roundness+.004*c[45+j]+.003*c[43+j])*(1-.65*seal)
        height=.007*(c[43+j]-.7*c[29+j])*(1-.45*seal)
        rest_offset(p['mouth_corner_'+side],(sign*corner,-.62*protrude,height),f)
        rest_offset(p['lip_up_ctrl_2_'+side],(0,0,.0024*(c[47+j]-np.mean(c[47:49]))*(1-seal)),f)
        rest_offset(p['lip_low_ctrl_2_'+side],(0,0,-.003*(c[33+j]-np.mean(c[33:35]))*(1-seal)),f)
        # The donor's own eyelid shape keys, cheek and brow correctives stay in charge.
        rest_offset(p['eyelid_up_ctrl_'+side],(0,0,-.029*semantic[j]-.003*c[18+j]+.004*c[20+j]),f)
        rest_offset(p['eyelid_low_ctrl_'+side],(0,0,.0055*semantic[j]+.003*c[6+j]),f)
        rest_offset(p['brow_ctrl_'+side],(0,0,semantic[5+j]*1.7),f)
        rest_offset(p['cheek_ctrl_'+side],(0,0,.003*c[6+j]+.001*c[43+j]),f)
    rest_offset(p['look'],(-.50*semantic[2],0,-.50*semantic[3]),f)

def setup_modes(rig):
    p=rig.pose.bones
    # BlenRig 5 stores 0 for IK and 1 for FK on its 'ik_*' switches.
    for n,v in [('properties_torso','ik_torso'),('properties_head','ik_head')]:
        p[n][v]=1.0
    for s in ('L','R'):
        p['properties_arm_'+s]['ik_arm_'+s]=0.
        p['properties_leg_'+s]['ik_leg_'+s]=0.
        # In native IK mode the artist's wrist handle defines the full palm rotation.
        p['properties_arm_'+s]['hinge_hand_'+s]=0.
    rig.update_tag();bpy.context.view_layer.update()

class ShoeContact:
    """Measure the original shoe cage under the native ankle and toe deformers."""
    def __init__(self):
        self.body=bpy.data.objects['GEO-vincent_body']
        self.subdivision=[(m,m.show_viewport) for m in self.body.modifiers if m.type=='SUBSURF']
        for m,visible in self.subdivision:m.show_viewport=False
        rest=np.array([self.body.matrix_world@v.co for v in self.body.data.vertices])
        self.soles=[np.flatnonzero((rest[:,2]<.11)&(s*rest[:,0]>.02)) for s in (1,-1)]
    def heights(self):
        obj=self.body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        world=np.array(obj.matrix_world)
        xyz=np.empty(len(obj.data.vertices)*3,np.float32)
        obj.data.vertices.foreach_get('co',xyz);xyz=xyz.reshape(-1,3)
        return [float((xyz[ids]@world[2,:3]+world[2,3]).min()) for ids in self.soles]
    def restore(self):
        for m,visible in self.subdivision:m.show_viewport=visible

def apply(scene,take,controls,frame_limit=None):
    take=Path(take).resolve(); controls=Path(controls).resolve()
    with np.load(controls,allow_pickle=False) as z:data={k:z[k] for k in z.files}
    fps=int(data['frame_rate']);t=data['time']
    if frame_limit is not None:t=t[:frame_limit]
    if not len(t):raise ValueError('Empty source performance')
    rig=next(o for o in scene.objects if o.type=='ARMATURE' and o.pose.bones.get('lip_up_ctrl') and o.pose.bones.get('master_torso'))
    scene.frame_set(1);p=rig.pose.bones
    if rig.animation_data and rig.animation_data.action:
        rig.animation_data.action.use_fake_user=True
        rig.animation_data.action=None
    action=bpy.data.actions.new('Vincent | '+take.name[:34]+' | SONIC and SemTalk')
    rig.animation_data_create().action=action
    setup_modes(rig)
    # Anatomical finger and forearm axes come from the donor's actual bind positions.
    meta={}
    for side,word in (('L','left'),('R','right')):
        b=lambda tag:p[tag+'_'+side]
        wrist=np.array(b('hand_fk').bone.head_local)
        i=np.array(b('fing_ind_2').bone.head_local); h=np.array(b('fing_lit_2').bone.head_local)
        pal=frame((i+h)/2-wrist,i-h)
        ik=np.array(b('hand_ik_ctrl').bone.matrix_local.to_3x3().normalized())
        human=frame(np.array([1 if side=='L' else -1,0,0]),np.array([0,-1,0]))
        upper=b('arm_fk').bone.length;lower=b('forearm_fk').bone.length
        sim_arm=data[word+'_shoulder_pitch_link_pos'];sim_elbow=data[word+'_elbow_link_pos'];sim_wrist=data[word+'_wrist_roll_link_pos']
        legs=sum(b(n).bone.length for n in ('thigh_fk','shin_fk'))
        sim_leg=sum(np.linalg.norm(data[word+'_'+a+'_link_pos'][0]-data[word+'_'+b_+'_link_pos'][0]) for a,b_ in [('hip_pitch','knee'),('knee','ankle_roll')])
        meta[side]=dict(fore=lower,upper=upper,palm=pal,ik=ik,finger=pal@human.T,scale=legs/sim_leg,
                        arm=sim_arm,elbow=sim_elbow,wrist=sim_wrist)
    scale=.5*(meta['L']['scale']+meta['R']['scale'])
    ankle_average=(data['left_ankle_roll_link_pos'][0]+data['right_ankle_roll_link_pos'][0])*.5
    ref_hip=np.array([data[s+'_hip_pitch_link_pos'][0] for s in ('left','right')]).mean(0)
    ref_ankle=ankle_average; native_hips=np.array([p['thigh_fk_'+s].bone.head_local for s in ('L','R')]).mean(0)
    native_ankles=np.array([p['foot_fk_'+s].bone.head_local for s in ('L','R')]).mean(0)
    restz=(ref_hip[2]-ref_ankle[2])*scale-(native_hips[2]-native_ankles[2])
    has_body_pose = (bool(data['has_body_pose']) if 'has_body_pose' in data else
                     not np.allclose(data['smpl_rotation'][:, [3, 6, 9]], np.eye(3)))
    goalhand=[];goalsoles=[];actualhand=[];actualfoot=[];sole_heights=[]
    shoe=ShoeContact()
    mouth=VincentLips(rig) if 'speaker_mouth' in data else None
    for at,seconds in enumerate(t):
        f=at+1;src=data['smpl_rotation'][at]
        root=data['pelvis_rot'][at];torso=data['torso_link_rot'][at]
        master=p['master_torso'];delta=(data['pelvis_pos'][at]-data['pelvis_pos'][0])*scale
        rest_offset(master,delta+[0,0,restz],f);rest_rotation(master,root,f)
        # Preserve SemTalk's separately articulated thorax as well as the tracked chest attitude.
        # Match the lower spine in the tracked chest frame. SONIC's pelvis
        # already carries the mean lumbar curvature of the source performer.
        # Reapplying that curvature above the robot pelvis tips the chest twice.
        if has_body_pose:
            first = root.T @ torso @ (src[6] @ src[9]).T
            second, last = src[6], src[9]
        else:
            first = second = np.eye(3)
            last = root.T @ torso
        for n,r in zip(('spine_1_fk','spine_2_fk','spine_3_fk'),(first,second,last)):rest_rotation(p[n],r,f)
        for n in ('neck_1_fk','neck_2_fk','neck_3_fk'):rest_rotation(p[n],split(src[12],1/3),f)
        rest_rotation(p['head_fk'],src[15],f)
        for j,s in enumerate(('L','R')):
            rest_rotation(p['shoulder_'+s],src[13+j],f)
        native_face(p,data['semantic'][at],data['acoustic'][at],f,bool(data.get('has_semantic',True)))
        # Update the native chest/clavicle chain before addressing independent world-space IK handles.
        bpy.context.view_layer.update()
        if mouth is not None:mouth.fit(data['speaker_mouth'][at],f)
        targets=[];soles=[]
        for j,(s,word) in enumerate((('L','left'),('R','right'))):
            m=meta[s];b=lambda n:p[n+'_'+s]
            shoulder=np.array(b('arm_fk').head)
            u=unit(m['elbow'][at]-m['arm'][at]);v=unit(m['wrist'][at]-m['elbow'][at])
            e=shoulder+m['upper']*u;w=e+m['fore']*v
            line=unit(w-shoulder);normal=e-shoulder-line*((e-shoulder)@line)
            if np.linalg.norm(normal)<1e-5:normal=np.array([0,1.,0])
            pole=e+unit(normal)*.30
            set_world(b('elbow_pole'),pole,None,f)
            wrist=data[word+'_wrist_yaw_link_rot'][at]
            axes=frame(wrist@B[:,0],wrist@B[:,2])
            set_world(b('hand_ik_ctrl'),w,axes@m['palm'].T@m['ik'],f)
            targets.append(w)
            ankle=data[word+'_ankle_roll_link_pos'][at]
            sole=np.array(b('sole_ctrl').bone.head_local)
            # Retain actual stance width and relative ankle trajectory on the donor's own legs.
            desired=sole+scale*(ankle-ankle_average)
            desired[:2]-=np.array(b('foot_fk').bone.head_local)[:2]-native_ankles[:2]
            desired[2]=max(0.,scale*(ankle[2]-data[word+'_ankle_roll_link_pos'][:,2].min()))
            footrot=data[word+'_ankle_roll_link_rot'][at]
            set_world(b('sole_ctrl'),desired,footrot@np.array(b('sole_ctrl').bone.matrix_local.to_3x3().normalized()),f)
            soles.append(desired)
            for ix,digit in enumerate(('ind','mid','lit','ring','thumb')):
                base=25+15*j+3*ix
                parts=([f'fing_{digit}_ctrl',f'fing_{digit}_2',f'fing_{digit}_3'] if digit=='thumb' else
                       [f'fing_{digit}_ctrl',f'fing_{digit}_3',f'fing_{digit}_4'])
                for k,part in enumerate(parts):
                    rest_rotation(b(part),m['finger']@src[base+k]@m['finger'].T,f)
        bpy.context.view_layer.update()
        # The donor's shoe is longer than the G1's rubber foot. At large ankle
        # tilt, keep its own original toe/heel surface just above the floor.
        height=shoe.heights()
        if min(height)<-.0004:
            for j,(s,word) in enumerate((('L','left'),('R','right'))):
                if height[j]>=-.0004:continue
                control=p['sole_ctrl_'+s];soles[j][2]+=max(0.,-.0001-height[j])
                orientation=data[word+'_ankle_roll_link_rot'][at]@np.array(control.bone.matrix_local.to_3x3().normalized())
                set_world(control,soles[j],orientation,f)
            bpy.context.view_layer.update();height=shoe.heights()
        sole_heights.append(height)
        goalhand.append(targets);goalsoles.append(soles)
        actualhand.append([list(p['hand_def_'+s].head) for s in ('L','R')])
        actualfoot.append([list(p['sole_ctrl_'+s].head) for s in ('L','R')])
    if mouth is not None:mouth.restore()
    shoe.restore()
    scene.render.fps=fps;scene.render.fps_base=1;scene.frame_start=1;scene.frame_end=len(t)
    voice=take/'voice.wav';audio_packed=False
    if voice.is_file():
        ed=scene.sequence_editor_create();strips=ed.strips
        for strip in list(strips):
            if strip.name.startswith('Instructor narration |'):strips.remove(strip)
        clip=strips.new_sound('Instructor narration | '+take.name[:40],str(voice),1,1)
        clip.sound.pack();audio_packed=bool(clip.sound.packed_file);scene.sync_mode='AUDIO_SYNC'
    scene.frame_set(1)
    rig['Native_performance_source']='G1 SONIC simulation, SemTalk SMPL-X, BEAT2 speech and facial controls'
    a=np.asarray(goalhand);b=np.asarray(actualhand);foot=np.asarray(actualfoot);sg=np.asarray(goalsoles)
    errors=np.linalg.norm(a-b,axis=-1)
    return dict(frames=len(t),fps=fps,duration_s=round(len(t)/fps,3),action=action.name,
                source_native_bones=len(p),deform_bones=sum(b.use_deform for b in rig.data.bones),
                median_wrist_error_mm=(1000*np.median(errors,axis=0)).round(3).tolist(),
                p95_wrist_error_mm=(1000*np.percentile(errors,95,axis=0)).round(3).tolist(),
                max_wrist_travel_mm=(1000*np.ptp(b,axis=0)).round(2).tolist(),
                median_sole_error_mm=round(1000*float(np.median(np.linalg.norm(foot-sg,axis=-1))),3),
                lowest_actual_shoe_surface_mm=round(1000*float(np.min(sole_heights)),3),
                speaker_mouth=mouth is not None,
                lip_landmark_median_abs_error_mm=(np.median(np.abs(mouth.errors),axis=0)*1000).round(3).tolist() if mouth is not None else None,
                audio_packed=audio_packed)

def main():
    arg=argparse.ArgumentParser();arg.add_argument('take',type=Path);arg.add_argument('controls',type=Path);arg.add_argument('output',type=Path);arg.add_argument('--frames',type=int)
    args=arg.parse_args(sys.argv[sys.argv.index('--')+1:]);dest=args.output.resolve()
    result=apply(bpy.context.scene,args.take,args.controls,args.frames)
    dest.parent.mkdir(parents=True,exist_ok=True);bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True)
    dest.with_suffix('.performance.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('VINCENT',json.dumps(result))
if __name__=='__main__':main()
