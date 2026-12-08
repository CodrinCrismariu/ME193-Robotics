"""Build the skinned clay head from seven high-resolution generated turnaround panels."""
import argparse
import json
import numpy as np
import cv2
import trimesh
from PIL import Image
from character.stylized.sculpt import robot,smooth
from character.stylized.clay_views import CANDIDATE
from character.stylized.clay_fit import fit_cameras
from character.stylized.clay_surface import surface,display_geometry
from character.stylized.clay_atlas import bake
from character.stylized.build import lips_depth,preserve_bind
from character.stylized.geometry import ellipsoid,grid

def skeleton(v,lm,eye_ids):
    anchors={"jaw":np.array([-.006,0,.125])}
    x,h,z=v.T
    _,mid=lips_depth(x,lm)
    mid=(mid+np.interp(x,[lm[78][0],lm[13][0],lm[308][0]],[lm[78][1],lm[14][1],lm[308][1]]))*.5
    central=1-smooth(.018,.043,abs(x));feather=.0115*(1-central)+.00052*central
    j=(1-smooth(-feather,feather,h-mid))*smooth(-.047,.028,z)*(1-smooth(.038,.071,abs(x)))*smooth(-.142,-.092,h)
    weight={"instructor_jaw":j}
    item={"instructor_jaw":"jaw"};used=j.copy()
    for ids in eye_ids:
        c=v[ids].mean(0);side="left" if c[0]>0 else "right"
        for part in ("eye","upper","lower"):
            anchors[part+"_"+side]=robot(c[None])[0]
        eyeball=np.zeros(len(v));eyeball[ids]=1
        key="eye_"+side;weight["sculpt_"+key]=eyeball
        item["sculpt_"+key]=key;used+=eyeball
        outer,inner,low,high=[lm[i] for i in ((263,362,374,386) if side=="left" else (33,133,145,159))]
        xx=np.array([inner[0],outer[0]]);order=np.argsort(xx)
        mid=np.interp(x,xx[order],[inner[1],outer[1]][::(1 if order[0]==0 else -1)])
        for key,level,width in (("upper",high[1],.0075),("lower",low[1],.0063)):
            region=smooth(-.0004,.0008,h-mid)
            if key=="lower":region=1-region
            w=region*np.exp(-((h-level)/width)**2-((x-c[0])/.018)**6)*smooth(c[2]-.003,c[2]+.006,z)
            w=np.clip(np.minimum(w,1-used),0,1)
            bone=key+"_"+side;weight["sculpt_"+bone]=w;item["sculpt_"+bone]=bone;used+=w
        q=lm[291 if side=="left" else 61]
        for name,center,sw,sh in (("brow",np.array([c[0],.039,c[2]]),.025,.012),("corner",q,.010,.009)):
            label=name+"_"+side;anchors[label]=robot(center[None])[0]
            w=np.exp(-((x-center[0])/sw)**(4 if name=="brow" else 2)-((h-center[1])/sh)**2)*smooth(.010,.037,z)
            w=np.clip(np.minimum(w,1-used),0,1)
            weight["sculpt_"+label]=w;item["sculpt_"+label]=label;used+=w
    torso=np.clip((1-smooth(-.134,-.067,h))*(1-used),0,1)
    weight["torso_link"]=torso;item["torso_link"]="torso";anchors["torso"]=np.array([-.007,0,-.289])
    weight["instructor_head"]=np.clip(1-used-torso,0,1);item["instructor_head"]="head";anchors["head"]=np.zeros(3)
    return anchors,weight,item

def oral(lm):
    x=np.linspace(lm[78][0],lm[308][0],54);hs=np.linspace(-1,1,17)
    _,hp=lips_depth(x,lm);q=np.linspace(-1,1,len(x));rim=(1-q*q)**.58
    xx,hh=np.meshgrid(x,hs);z,_=lips_depth(xx.ravel(),lm)
    slab=np.stack([xx,hp[None]+(-.007+.009*hh)*rim,z.reshape(xx.shape)-.009-.001*hh**2],axis=-1)
    def save(name,vertices,faces):
        mesh=trimesh.Trimesh(robot(vertices.reshape(-1,3)),faces,process=False);mesh.fix_normals(multibody=True)
        (CANDIDATE/(name+".obj")).write_text(trimesh.exchange.obj.export_obj(mesh,include_normals=True,digits=7),encoding="ascii")
    save("oral",slab,grid(len(hs),len(x)))
    rows=[];f=[];n=0
    for i,x0 in enumerate(np.linspace(-.016,.017,7)):
        z,y=lips_depth(x0,lm)
        vs,fs=ellipsoid([x0,y+.0021,z-.0043],[.0027,.0037,.0012],13,19,exponent=.70)
        rows.append(vs);f.append(fs+n);n+=len(vs)
    save("teeth",np.vstack(rows),np.vstack(f))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--size",type=int,default=1792)
    a.add_argument("--levels",type=int,default=2);opt=a.parse_args()
    CANDIDATE.mkdir(parents=True,exist_ok=True)
    v,f,lm,eyes,views,rmse=fit_cameras()
    print("camera registration",rmse,flush=True)
    surf=surface(v,f,eyes,views,opt.levels)
    print("subdivided",len(surf["geometry"]),"vertices",len(surf["f"]),"faces",flush=True)
    tex,stats=bake(surf,views,opt.size);Image.fromarray(tex).save(CANDIDATE/"clay-color.png")
    anchors,weights,keys=skeleton(v,lm,eyes);new=display_geometry(surf["geometry"])
    pairs,f_back=np.unique(np.stack((surf["f"],surf["fu"]),axis=-1).reshape(-1,2),axis=0,return_inverse=True)
    faces=f_back.reshape(-1,3)
    uv=surf["uv"][pairs[:,1]].copy();uv[:,1]=1-uv[:,1]
    bones=[(name,anchors[keys[name]],(surf["T"]@weights[name])[pairs[:,0]]) for name in weights]
    if not np.allclose(np.sum([b[2] for b in bones],0),1.,atol=1.e-5):
        raise ValueError("Skin weights do not sum to one")
    preserve_bind(CANDIDATE/"clay-head.skn",robot(new[pairs[:,0]]),uv,faces,bones)
    oral(lm)
    report=dict(anchors={k:p.tolist() for k,p in anchors.items()},vertices=len(pairs),triangles=len(faces),
                camera_errors=rmse,cameras={c.name:dict(rotation=c.R.tolist(),scale=c.scale,shift=c.shift.tolist()) for c in views},
                atlas_size=opt.size,geometric_relief_mm_range=(1000*np.quantile(surf["depth"],[.005,.995])).tolist(),**stats)
    (CANDIDATE/"reconstruction.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("atlas true-color directly observed",stats["directly_observed_fraction"],flush=True)

if __name__=="__main__":main()

