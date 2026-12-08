"""Fit a lid surface to the measured eye aperture and drive it with the existing learned blink joints."""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

from da3_head.talking import BINDING, LOOK
from external_likeness.skin import donor, write
from stylized.clay_views import CANDIDATE


RINGS = {
    "right": ([33,246,161,160,159,158,157,173,133], [33,7,163,144,145,153,154,155,133]),
    "left": ([263,466,388,387,386,385,384,398,362], [263,249,390,373,374,380,381,382,362]),
}


def make(source, target):
    if source.resolve() != target.resolve():
        shutil.copytree(source,target,dirs_exist_ok=True)
    info=json.loads((source/"external.json").read_text(encoding="utf-8"))
    src=np.load(LOOK/"surface-registration.npz")
    T=np.array(json.loads((source/"similarity.json").read_text()))
    marks=src["mp_landmarks_gltf"]@T[:3,:3].T+T[:3,3]
    raw=np.load(CANDIDATE/"views/clay-reverse-0.npz")
    rgb=raw["rgb"];pixel=raw["points"][:,:2]
    verts,names,bind,base_w=donor(source/"surface-00.skn")
    atlas=np.zeros((128*4,320,3),np.uint8)
    locations=[];texcoords=[];influences=[];triangles=[];border_ids={}
    ns,nr=91,23
    for eye,(side,(upper,lower)) in enumerate(RINGS.items()):
        upper=sorted(upper,key=lambda i:marks[i,1]);lower=sorted(lower,key=lambda i:marks[i,1])
        ymin,ymax=marks[upper,1].min(),marks[upper,1].max()
        ys=np.linspace(ymin,ymax,ns);t=np.linspace(0,1,ns)
        q0=(.095 if side=="left" else .145)
        p=bind[names.index("sculpt_upper_"+side),:3]
        mid_weight=np.sin(np.pi*t)**.55
        for lid,indices in enumerate((upper,lower)):
            index=eye*2+lid
            proper=names.index("sculpt_"+("upper_" if lid==0 else "lower_")+side)
            geom=PchipInterpolator(marks[indices,1],marks[indices][:,[0,2]])(ys)
            cut=mid_weight*(.00040 if lid==0 else -.00020)
            edge_z=geom[:,1]+cut
            aperture=np.abs(PchipInterpolator(marks[upper,1],marks[upper,2])(ys)-PchipInterpolator(marks[lower,1],marks[lower,2])(ys))
            # Match the projected opening in the image even where the fused eye globes are too flat.
            # The outer radius lets the flesh sweep across the original, independently moving iris.
            eye_r=np.sqrt((geom[:,0]-p[0])**2+(edge_z-p[2])**2)
            target_r=(.004+aperture*1.03) if lid==0 else (.004+aperture*.96)
            rr=np.maximum(eye_r+.00030*mid_weight,target_r)
            phi=np.arcsin(np.clip((edge_z-p[2])/rr,-.98,.98))
            neutral_angle=(.74 if lid==0 else -.21)*q0*mid_weight
            uf=np.linspace(0,1,nr)[:,None]
            sgn=1 if lid==0 else -1
            # Thin seam at the aperture, smooth shelf that disappears into the brow or cheek farther away.
            length=(.94 if lid==0 else .32)*(.15+.85*mid_weight)
            angle=phi[None,:]+neutral_angle[None,:]+sgn*(uf*length[None,:])
            radius=rr[None,:]-.0046*mid_weight[None,:]*(uf**2)
            pos=np.stack((p[0]+radius*np.cos(angle),np.broadcast_to(ys,(nr,ns)),p[2]+radius*np.sin(angle)),axis=-1)
            offset=sum(len(q) for q in locations);locations.append(pos.reshape(-1,3))
            w=np.zeros((nr,ns,len(names)),float);w[:,:,proper]=mid_weight
            w[:,:,names.index("instructor_head")]=1-mid_weight
            influences.append(w.reshape(-1,len(names)))
            u=np.broadcast_to(t[None,:],(nr,ns));v=(index*128+2+123*uf)/len(atlas)
            texcoords.append(np.stack((u*.992+.004,np.broadcast_to(1-v,(nr,ns))),axis=-1).reshape(-1,2))
            # The generic skin writer handles MuJoCo's V convention; here UVs use image-bottom origin.
            faces=[]
            for row in range(nr-1):
                for col in range(ns-1):
                    a=row*ns+col;b=a+1;c=a+ns;d=c+1
                    faces.extend(((a,b,d),(a,d,c)))
            faces=np.asarray(faces)
            if np.median(np.cross(pos.reshape(-1,3)[faces[:,1]]-pos.reshape(-1,3)[faces[:,0]],pos.reshape(-1,3)[faces[:,2]]-pos.reshape(-1,3)[faces[:,0]])[:,0])<0:faces=faces[:,[0,2,1]]
            triangles.append(faces+offset)
            border_ids[f"{side}_{'upper' if lid==0 else 'lower'}"]=(offset+np.arange(ns)).tolist()
            # Sample real flesh just outside the frontal source's segmented opening.
            uu=np.linspace(ymin,ymax,320)
            pp=PchipInterpolator(marks[indices,1],pixel[indices],axis=0)(uu)
            row=np.linspace(0,1,128)[:,None]
            dx=np.broadcast_to(pp[None,:,0],(128,320))
            dy=pp[None,:,1]-sgn*(3.0+(13.0 if lid==0 else 9.0)*row)
            sampled=cv2.remap(rgb,dx.astype('f4'),dy.astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
            atlas[index*128:(index+1)*128]=sampled
    uv=np.concatenate(texcoords);face=np.concatenate(triangles);positions=np.concatenate(locations)
    write(target/"measured-lid-support.skn",positions,face,uv,np.concatenate(influences),names,bind)
    Image.fromarray(atlas).save(target/"measured-lid-color.png")
    supplemental=dict(name="Measured occlusive lids",stem="measured-lid-support",texture="measured-lid-color.png",
        linear_rgba=[1.,1.,1.,1.],mesh_vertices=len(positions),triangles=len(face),original_triangles=0)
    info["surfaces"]=[part for part in info["surfaces"] if part["stem"]!="measured-lid-support"]+[supplemental]
    info["rig_supplemental_triangles"]=len(face)
    (target/"external.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    (target/"measured-lid-rims.json").write_text(json.dumps(border_ids),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=BINDING)
    parser.add_argument("--output",type=Path,default=BINDING.parent/"da3-base-uv-lids")
    args=parser.parse_args();make(args.source,args.output)

