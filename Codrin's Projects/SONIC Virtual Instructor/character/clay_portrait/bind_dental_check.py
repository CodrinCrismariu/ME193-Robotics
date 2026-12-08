"""Check visible enamel against the moving anatomical lip aperture in head-relative projections."""
import argparse
import json
import os
from pathlib import Path
import cv2
import mujoco
import numpy as np
from character.avatar import display_model,update_speech_mouth
from character.avatar_rig import Rig
from character.clay_portrait.bind import RIG,rig_info
from character.clay_portrait.bind_speech import controls,lip_points
from character.external_likeness.align import raster
from motion.sonic import ROOT,FPS
from voice.speech import mouth_envelope
from character.stylized.facial_channels import read_performance,apply_performance

SCALE=3600
W,H=270,185

def bound(name,rec):
    part=next(p for p in rec["parts"] if p["source_node"]==name)
    with np.load(RIG/(part["name"]+".npz")) as f:
        pos=f["vertices"];tri=f["faces"];w=f["weights"]
    if name=="Skin":
        roi=(pos[:,0]>.044)&(abs(pos[:,1])<.052)&(pos[:,2]>.059)&(pos[:,2]<.140)
        tri=tri[roi[tri].all(1)]
    ids,remap=np.unique(tri,return_inverse=True);w=w[ids]
    bones=np.flatnonzero(w.max(0)>.0001)
    return pos[ids],remap.reshape(-1,3).astype("i4"),w[:,bones],bones

def deformed(piece,rot,off):
    pos,tri,weights,b=piece
    return np.einsum("ni,bij,nb->nj",pos,rot[b].transpose(0,2,1),weights,optimize=True)+weights@off[b]

def inspect(take,out,angles=(0,14,-14),only=()):
    arc=np.load(take/"trajectory.npz");poses=arc["qpos"];face=read_performance(arc);voice=take/"voice.wav"
    env=mouth_envelope(voice,25);model=display_model(True,style="animated");d=mujoco.MjData(model);c=controls(model)
    rig=Rig(display_model(False),model,poses,voice,"",arc["avatar_detail"])
    parts=[bound(k,rig_info()) for k in ("Skin","Upper_teeth","Lower_teeth")]
    ids=c["bodies"];h=c["head"];base=c["bind"]
    results=[]
    for frame,tick in enumerate(range(0,len(poses),2)):
        if only and frame not in only:continue
        t=tick/FPS;rig.apply(d,tick,poses[tick]);update_speech_mouth(model,d,env[min(frame,len(env)-1)])
        apply_performance(model,d,face,t);mujoco.mj_kinematics(model,d)
        head=d.xmat[h].reshape(3,3);R=np.einsum("ij,bjk->bik",head.T,d.xmat[ids].reshape(-1,3,3))
        off=(d.xpos[ids]-d.xpos[h])@head-np.einsum("bij,bj->bi",R,base)
        positions=[deformed(g,R,off) for g in parts]
        u,l=lip_points(d,c);rim=np.vstack((u,l[::-1]))
        for deg in angles:
            a=np.deg2rad(deg)
            across=np.array([-np.sin(a),np.cos(a),0]);forward=np.array([np.cos(a),np.sin(a),0])
            center=np.array([.070,0,.098])
            def xy(v):
                return (np.c_[(v-center)@across,center[2]-v[:,2]]*SCALE+[W/2,H/2]).astype("f4")
            depths=[raster(xy(pos),part[1],(pos@forward).astype("f4"),W,H)[2] for pos,part in zip(positions,parts)]
            dental=np.maximum(depths[1],depths[2]);visible=(dental>-1.e7)&(dental>depths[0]+.00012)
            mask=np.zeros((H,W),"u1");cv2.fillPoly(mask,[np.rint(xy(rim)).astype("i4")],1)
            expanded=cv2.dilate(mask,np.ones((7,7),"u1"))>0
            outside=visible&~expanded
            num,cc,areas,_=cv2.connectedComponentsWithStats(outside.astype("u1"),8)
            pixel_mm=1000/SCALE
            results.append(dict(frame=frame,time=round(t,3),angle=deg,visible_pixels=int(visible.sum()),
                off_aperture_pixels=int(outside.sum()),max_cluster_mm2=round(float(areas[1:,4].max())*pixel_mm**2,3) if num>1 else 0.,
                max_penetration_mm=round(float((dental-depths[0])[outside&(depths[0]>-1e7)].max())*1000,3)
                   if (outside&(depths[0]>-1e7)).any() else 0.))
    results.sort(key=lambda x:x["max_cluster_mm2"],reverse=True)
    report=dict(pixels_per_mm=SCALE/1000,aperture_tolerance_mm=round(3/(SCALE/1000),3),
                poses=len(set(k["frame"] for k in results)),angles=list(angles),largest=results[:15],
                checked_projections=len(results),total_off_aperture_pixels=sum(k["off_aperture_pixels"] for k in results),
                maximum_off_aperture_cluster_mm2=results[0]["max_cluster_mm2"] if results else 0.)
    out.write_text(json.dumps(report,indent=2),encoding="utf8");print(report["largest"][:4],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--take",type=Path,default=ROOT/"runs/phrasing-review/professor-feedback")
    p.add_argument("--out",type=Path,default=ROOT/"runs/phrasing-review/clay-portrait/dental-visibility.json")
    p.add_argument("--frames",type=int,nargs="*",default=[]);a=p.parse_args()
    os.environ["INSTRUCTOR_CLAY_SOURCE"]="clay-portrait";inspect(a.take,a.out,only=a.frames)
