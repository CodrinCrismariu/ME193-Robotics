"""Measure the external head's actual lip opening and eye movement on recorded simulation frames."""
import argparse,json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
from character.avatar import display_model,update_speech_mouth
from character.avatar_rig import Rig
from character.stylized.facial_channels import read_performance,apply_performance
from voice.speech import mouth_envelope
from motion.sonic import FPS
from render import font


def prove(take,out):
    out.mkdir(parents=True,exist_ok=True);a=np.load(take/"trajectory.npz");pose=a["qpos"];face=read_performance(a)
    model=display_model(True,style="animated",studio=True);physical=display_model(False);data=mujoco.MjData(model)
    info=json.loads((take/"result.json").read_text());voice=take/"voice.wav"
    envelope=mouth_envelope(voice,25);rig=Rig(physical,model,pose,voice,info["motion"],a["avatar_detail"])
    skin=model.skin("external_clay_00").id
    start=model.skin_vertadr[skin];count=model.skin_vertnum[skin];verts=model.skin_vert[start:start+count]
    offset=model.skin_boneadr[skin];n=model.skin_bonenum[skin]
    weights=np.zeros((count,n),'f4');names=[];boneids=[];rest=[]
    for k,b in enumerate(range(offset,offset+n)):
        i=model.skin_bonebodyid[b];boneids.append(i);names.append(model.body(i).name)
        lo=model.skin_bonevertadr[b];idx=np.arange(lo,lo+model.skin_bonevertnum[b])
        weights[model.skin_bonevertid[idx],k]=model.skin_bonevertweight[idx]
        rest.append((model.skin_bonebindpos[b],Rotation.from_quat(model.skin_bonebindquat[b][[1,2,3,0]]).as_matrix()))
    jaw=weights[:,names.index("instructor_jaw")]
    roi=np.flatnonzero((verts[:,0]>.058)&(abs(verts[:,1])<.033)&(verts[:,2]>.085)&(verts[:,2]<.110))
    keys={}
    for i in roi:
        keys.setdefault(tuple(np.rint(verts[i]*1e6).astype(int)),[]).append(i)
    pair=[]
    for indices in keys.values():
        d=jaw[indices]
        if np.ptp(d)>.65:pair.append((indices[np.argmin(d)],indices[np.argmax(d)]))
    if not pair:raise ValueError("No physically independent upper/lower lip seam on this source mesh.")
    pair=np.asarray(pair);pupils=[]
    for side,sgn in (("left",1),("right",-1)):
        use=np.flatnonzero(weights[:,names.index("sculpt_eye_"+side)]>.70)
        target=np.array([.062,.0305*sgn,.1675])
        pupils.append(int(use[np.argmin(np.linalg.norm(verts[use]-target,axis=1))]))
    inspect=np.r_[pair.reshape(-1),pupils]
    def local_points():
        points=np.zeros((len(inspect),3))
        for j,b in enumerate(boneids):
            p,R=rest[j];local=(verts[inspect]-p)@R
            points+=(local@data.xmat[b].reshape(3,3).T+data.xpos[b])*weights[inspect,j,None]
        h=model.body("instructor_head").id
        return (points-data.xpos[h])@data.xmat[h].reshape(3,3)
    samples=[]
    for frame,tick in enumerate(range(0,len(pose),2)):
        rig.apply(data,tick,pose[tick]);update_speech_mouth(model,data,envelope[min(frame,len(envelope)-1)])
        apply_performance(model,data,face,tick/FPS);mujoco.mj_kinematics(model,data)
        p=local_points()
        gap=np.linalg.norm(p[:-2].reshape(-1,2,3)[:,1]-p[:-2].reshape(-1,2,3)[:,0],axis=1)
        samples.append([np.median(gap),*p[-2:].ravel()])
    samples=np.asarray(samples);peaks=np.ptp(samples,axis=0)
    report=dict(lip_seam_pairs=len(pair),median_lip_gap_range_mm=(1000*np.array([samples[:,0].min(),samples[:,0].max()])).tolist(),
         left_eye_surface_point_excursion_mm=float(np.linalg.norm(peaks[1:4])*1000),
         right_eye_surface_point_excursion_mm=float(np.linalg.norm(peaks[4:])*1000),frames=len(samples))
    (out/"face-deformation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report,flush=True)
    tick0=round(.7*FPS);cam=mujoco.MjvCamera();model.vis.global_.fovy=14;cam.distance=1.51;cam.elevation=-4;cam.azimuth=174
    opt=mujoco.MjvOption();opt.geomgroup[3]=0
    rows=[]
    with mujoco.Renderer(model,height=610,width=540) as ren:
        for label,idx in (("Smaller opening",np.argmin(samples[:,0])),("Larger opening",np.argmax(samples[:,0]))):
            rig.apply(data,tick0,pose[tick0]);update_speech_mouth(model,data,envelope[min(idx,len(envelope)-1)])
            apply_performance(model,data,face,idx/25);mujoco.mj_forward(model,data)
            h=model.body("instructor_head").id;cam.lookat[:]=data.xpos[h]+data.xmat[h].reshape(3,3)@np.array([.022,0,.125])
            ren.update_scene(data,camera=cam,scene_option=opt);pic=Image.fromarray(ren.render());rows.append((pic,label,idx/25))
    page=Image.new("RGB",(1080,658),(33,39,43));d=ImageDraw.Draw(page)
    for k,(pic,label,t) in enumerate(rows):
        page.paste(pic,(k*540,0));d.text((k*540+8,616),f"{label}, {t:.2f} s",font=font(17,True),fill="white")
    d.text((8,638),"Recorded facial controls shown with the head held at one pose for inspection.",font=font(13),fill=(195,199,197))
    page.save(out/"actual-lip-motion.jpg",quality=95)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("take",type=Path);q.add_argument("out",type=Path)
    a=q.parse_args();prove(a.take,a.out)
