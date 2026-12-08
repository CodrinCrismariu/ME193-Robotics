"""Check what the same mounted head actually does during the generated IMU answer's spontaneous blink."""
import argparse
import json
import os
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from avatar import display_model,update_speech_mouth
from avatar_rig import Rig
from da3_head.talking import BINDING,LOOK,OUTPUT,TAKE
from render import font
from sonic import FPS
from speech import mouth_envelope
from stylized.facial_channels import read_performance,apply_performance


def supplemental_openings(model,data,folder):
    """Track the middle of each accessory rim in the current G1 head frame in millimeters."""
    fp=folder/"measured-lid-rims.json"
    if not fp.is_file():return None
    rim=json.loads(fp.read_text());skin=model.skin("external_clay_01").id
    ids=np.array([v[len(v)//2] for v in rim.values()])
    v0=model.skin_vertadr[skin];count=model.skin_vertnum[skin];verts=model.skin_vert[v0:v0+count][ids]
    verts_world=np.zeros_like(verts,dtype=float)
    for bone in range(model.skin_boneadr[skin],model.skin_boneadr[skin]+model.skin_bonenum[skin]):
        start=model.skin_bonevertadr[bone];size=model.skin_bonevertnum[bone];indices=slice(start,start+size)
        weight=np.zeros(count);weight[model.skin_bonevertid[indices]]=model.skin_bonevertweight[indices]
        body=model.skin_bonebodyid[bone];restR=Rotation.from_quat(model.skin_bonebindquat[bone][[1,2,3,0]]).as_matrix()
        local=(verts-model.skin_bonebindpos[bone])@restR
        verts_world+=(local@data.xmat[body].reshape(3,3).T+data.xpos[body])*weight[ids,None]
    head=model.body("instructor_head").id
    corrected=(verts_world-data.xpos[head])@data.xmat[head].reshape(3,3)
    c=dict(zip(rim,corrected[:,2]*1000))
    return {side:float(c[side+"_upper"]-c[side+"_lower"]) for side in ("left","right")}


def main(binding=BINDING, output=OUTPUT):
    output.mkdir(exist_ok=True, parents=True)
    os.environ["INSTRUCTOR_EXTERNAL_CLAY"]=str(binding);os.environ.pop("INSTRUCTOR_CLAY_SOURCE",None)
    take=TAKE.parent/"professor-imu";archive=np.load(take/"trajectory.npz",allow_pickle=False);poses=archive["qpos"];performance=read_performance(archive)
    plan=json.loads((take/"result.json").read_text());model=display_model(True,style="animated",studio=True);physical=display_model(False)
    data=mujoco.MjData(model);rig=Rig(physical,model,poses,take/"voice.wav",plan["motion"],archive["avatar_detail"])
    envelope=mouth_envelope(take/"voice.wav",25);mean=performance[:,:2].mean(axis=1);peak=int(np.argmax(mean))
    low=np.flatnonzero(mean<.04);before=int(low[low<peak].max());after=int(low[low>peak].min())
    with np.load(LOOK/"surface-registration.npz") as a:
        marks=np.array([386,374,159,145]);face_ids=a["landmark_face_indices"][marks];bary=a["landmark_face_barycentric"][marks]
    sk=model.skin("external_clay_00").id
    base=model.skin_vertadr[sk];nv=model.skin_vertnum[sk];verts=model.skin_vert[base:base+nv]
    face0=model.skin_faceadr[sk];tri=model.skin_face[face0+face_ids];use,back=np.unique(tri.ravel(),return_inverse=True)
    b0=model.skin_boneadr[sk];nb=model.skin_bonenum[sk];weights=np.zeros((len(use),nb))
    binds=[];boneids=[]
    for j,b in enumerate(range(b0,b0+nb)):
        n=model.skin_bonevertnum[b];a=model.skin_bonevertadr[b];ix=slice(a,a+n)
        wb=np.zeros(nv);wb[model.skin_bonevertid[ix]]=model.skin_bonevertweight[ix]
        weights[:,j]=wb[use];boneids.append(model.skin_bonebodyid[b])
        binds.append((model.skin_bonebindpos[b],Rotation.from_quat(model.skin_bonebindquat[b][[1,2,3,0]]).as_matrix()))
    cam=mujoco.MjvCamera();cam.distance=1.45;cam.azimuth=172;cam.elevation=-2;model.vis.global_.fovy=7.7
    opt=mujoco.MjvOption();opt.geomgroup[3]=0;pics=[];samples=[]
    with mujoco.Renderer(model,height=325,width=540) as renderer:
        for index in (before,peak,after):
            seconds=index/30;tick=min(len(poses)-1,round(seconds*FPS))
            rig.apply(data,tick,poses[tick]);update_speech_mouth(model,data,envelope[min(len(envelope)-1,round(seconds*25))])
            apply_performance(model,data,performance,seconds);mujoco.mj_forward(model,data)
            head=model.body("instructor_head").id
            cam.lookat[:]=data.xpos[head]+data.xmat[head].reshape(3,3)@np.array([.056,0,.160])
            renderer.update_scene(data,camera=cam,scene_option=opt);pics.append(Image.fromarray(renderer.render()))
            world=np.zeros((len(use),3))
            for j,b in enumerate(boneids):
                pos,R=binds[j];rest=(verts[use]-pos)@R
                world+=(rest@data.xmat[b].reshape(3,3).T+data.xpos[b])*weights[:,j,None]
            local=(world-data.xpos[head])@data.xmat[head].reshape(3,3)
            lv=np.einsum("nk,nkj->nj",bary,local[back.reshape(-1,3)])*1000
            samples.append(dict(seconds=seconds,blink_controls=performance[index,:2].tolist(),gap_vector_mm=[(lv[0]-lv[1]).tolist(),(lv[2]-lv[3]).tolist()]))
            occlusion=supplemental_openings(model,data,binding)
            if occlusion is not None:samples[-1]["supplemental_center_rim_opening_mm"]=occlusion
    image=Image.new("RGB",(3*350,254),(26,39,42));draw=ImageDraw.Draw(image)
    for i,(pic,sample) in enumerate(zip(pics,samples)):
        image.paste(pic.resize((350,211),Image.Resampling.LANCZOS),(i*350,0));draw.text((i*350+9,220),f"{('Before blink','Peak learned blink','After blink')[i]}  Â·  {sample['seconds']:.2f} s",font=font(15),fill=(239,232,215))
    image.save(output/"imu-blink-inspection.jpg",quality=94)
    (output/"imu-blink.json").write_text(json.dumps({"utterance":plan["reply"],"samples":samples},indent=2)+"\n",encoding="utf-8")
    print(samples,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding",type=Path,default=BINDING);parser.add_argument("--output",type=Path,default=OUTPUT)
    args=parser.parse_args();main(args.binding,args.output)

