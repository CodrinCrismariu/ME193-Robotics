"""Sample actual SONIC link trajectories and capture-trained articulation for a Blender take."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import soundfile as sf
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import mujoco
from character.clay_portrait.bind_acoustics import AcousticTake
from character.human_base.mouth_profile import targets as mouth_targets
from character.stylized.facial_channels import read_performance

B=np.array([[0,1,0],[-1,0,0],[0,0,1.]])
S=np.array([[1,0,0],[0,0,-1],[0,1,0.]])
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
def rotation_sample(x,t,rate):
    if len(x)==1:return np.broadcast_to(x[:1],(len(t),3,3)).copy()
    ro=Rotation.from_matrix(x)
    return Slerp(np.arange(len(x))/rate,ro)(np.clip(t,0,(len(x)-1)/rate)).as_matrix()
def channels(x,t,rate):
    return np.stack([np.interp(t,np.arange(len(x))/rate,a) for a in x.T],axis=1)
def prepare(take, out, fps=25):
    with np.load(take/'trajectory.npz',allow_pickle=False) as z:
        pose=z['smplx_pose_30hz'] if 'smplx_pose_30hz' in z else None
        detail=z['avatar_detail'] if 'avatar_detail' in z else None
        sem=read_performance(z);qpos=z['qpos'];simrate=float(z['fps'])
    wave=take/'voice.wav';audio_duration=0.
    if wave.is_file():
        info=sf.info(wave);audio_duration=info.frames/info.samplerate
    duration=max((len(qpos)-1)/simrate,audio_duration,1/fps)
    times=np.arange(int(np.ceil(duration*fps-1e-6)))/fps
    model=mujoco.MjModel.from_xml_path(str(ROOT/'assets/robot/scene.xml')); dat=mujoco.MjData(model)
    tags=['pelvis','torso_link']+[s+'_'+b+'_link' for s in ('left','right') for b in ('shoulder_pitch','elbow','wrist_roll','wrist_yaw','hip_pitch','knee','ankle_roll')]
    ids=[model.body(k).id for k in tags]; pos=[];rot=[]
    for q in qpos:
        dat.qpos[:]=q;mujoco.mj_kinematics(model,dat)
        pos.append(dat.xpos[ids].copy());rot.append(dat.xmat[ids].reshape(-1,3,3).copy())
    x=np.stack(pos)@B.T; r=B@np.stack(rot)@B.T
    result={'time':times,'frame_rate':np.int32(fps),'duration':duration,'word_source':'HuBERT CTC plus recorded BEAT2 phones'}
    for k,n in enumerate(tags):
        result[n+'_pos']=channels(x[:,k],times,simrate)
        result[n+'_rot']=rotation_sample(r[:,k],times,simrate)
    result['has_body_pose'] = pose is not None
    if pose is not None:
        raw=Rotation.from_rotvec(pose.reshape(-1,3)).as_matrix().reshape(*pose.shape[:2],3,3)
        result['smpl_rotation']=np.stack([S@rotation_sample(raw[:,j],times,30)@S.T for j in range(55)],axis=1)
    else:
        result['smpl_rotation']=np.broadcast_to(np.eye(3),(len(times),55,3,3)).copy()
        if detail is not None:
            if detail.ndim!=2 or detail.shape[1]!=33:raise ValueError('Expected 33 display articulation channels.')
            track=channels(detail,times,simrate)
            result['smpl_rotation'][:,15]=B@Rotation.from_rotvec(track[:,:3]).as_matrix()@B.T
            for j in range(10):
                side=1 if j<5 else -1
                spread,curl,bend=track[:,3+3*j:6+3*j].T
                start=25+3*j
                result['smpl_rotation'][:,start]=Rotation.from_euler('zy',np.c_[-side*spread,side*curl]).as_matrix()
                for k in (1,2):result['smpl_rotation'][:,start+k]=Rotation.from_euler('y',side*.5*bend).as_matrix()
    result['semantic']=channels(sem,times,30) if sem is not None else np.zeros((len(times),62))
    result['has_semantic']=bool(sem is not None)
    result['audio_duration']=audio_duration;events=[]
    result['acoustic']=np.zeros((len(times),56))
    if audio_duration:
        sound=AcousticTake(wave);events=sound.events
        mouth=mouth_targets(wave,sound,times)
        if mouth is not None:result['speaker_mouth']=mouth
        voiced=times<audio_duration
        result['acoustic'][voiced]=np.stack([sound.sample(float(t)) for t in times[voiced]])
        result['acoustic'][~voiced,51]=1.
    with np.load(ROOT/'checkpoints/facial-readout.npz',allow_pickle=False) as z:result['facs_names']=z['names']
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,**result)
    out.with_suffix('.phones.json').write_text(json.dumps(events,indent=2),encoding='utf8')
    print(len(times),'frames', round(duration,3),'seconds')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('take',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--fps',type=int,default=25)
    a=parser.parse_args();prepare(a.take,a.output,a.fps)
