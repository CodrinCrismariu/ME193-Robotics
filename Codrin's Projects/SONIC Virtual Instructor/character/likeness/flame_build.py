"""Build the realistic, anatomical 3D character from registered photographic observations."""
from pathlib import Path
from argparse import ArgumentParser
import json
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh
from fit import BASE,VIEWS,View
from build import project,sample,soft
from export import UPPER,LOWER,export_head
from skin import write_skin
from flame_fit import calculate,ORAL_REF
from flame_surface import anatomy
from flame_material import texture

CANDIDATE=BASE/"private/candidate"
UNITS=.0092
SHIFT=np.array([.040,0,.129])


def robot(v):
    return np.asarray(v)[...,[2,0,1]]*UNITS+SHIFT


def strands(surface,primary,atlas,uv,seed=193,photographic=False):
    rng=np.random.default_rng(seed)
    v,f=surface["pos"],surface["f"]
    triangles=v[f];n=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    area=np.linalg.norm(n,axis=1);n/=np.maximum(area[:,None],1e-9)
    posterior=1-soft(-8,0,triangles[:,:,2].mean(1))
    mass=area*soft(.50,.9,surface["hair"][f].mean(1))*(1+.66*posterior)
    pick=rng.choice(len(f),size=1450 if photographic else 5000,p=mass/mass.sum())
    ab=rng.uniform(size=(len(pick),2));ab=np.where((ab.sum(1)>1)[:,None],1-ab,ab)
    bary=np.c_[ab,1-ab.sum(1)]
    roots=np.einsum("ij,ijk->ik",bary,triangles[pick])
    uvs=np.einsum("ij,ijk->ik",bary,uv[surface["fuv"][pick]])
    normal=n[pick]
    xyz=roots.T;x,y,z=xyz
    away=roots-np.array([-3.,13.5,1.5])
    away[:,0]+=.55+1.8*np.sin(z*.22)+1.3*np.cos(y*.20)
    away[:,1]-=1.2
    guide=away-(away*normal).sum(1)[:,None]*normal
    gray=cv2.cvtColor(primary.rgb,cv2.COLOR_RGB2GRAY).astype("f4")
    eig=cv2.cornerEigenValsAndVecs(gray,7,3)
    orient=sample(eig[:,:,4:6].copy(),project(primary,roots))
    directed=orient[:,0,None]*primary.cam[0]-orient[:,1,None]*primary.cam[1]
    directed-=np.sum(directed*normal,axis=1)[:,None]*normal
    directed*=np.sign(np.sum(directed*guide,axis=1))[:,None]
    visibility=soft(.2,.68,normal@primary.cam[2])*sample((primary.labels==1).astype("f4"),project(primary,roots))
    guide/=np.maximum(1e-6,np.linalg.norm(guide,axis=1,keepdims=True))
    steer=(1-.72*visibility[:,None])*guide+.72*visibility[:,None]*directed
    steer/=np.maximum(1e-6,np.linalg.norm(steer,axis=1,keepdims=True))
    cross=np.cross(normal,steer)
    length=rng.uniform(.70,2.4,len(pick))*(.68+.32*soft(-5,2,y))
    fly=rng.uniform(size=len(pick))<.12
    length[fly]*=1.35
    lift=rng.uniform(.04,.18,len(pick))+.17*fly
    curve=rng.uniform(-.19,.19,len(pick))
    width=rng.uniform(.012,.037,len(pick))*(.64 if photographic else 1.)
    nv=5;nside=3
    verts=[];tri=[]
    for s in range(nv):
        t=s/(nv-1)
        center=roots+steer*(length*t)[:,None]+normal*(np.sin(np.pi*t)*lift-(t*length)**2/17-.014)[:,None]+cross*(curve*t*t)[:,None]
        for k in range(nside):
            phi=2*np.pi*k/nside
            verts.append(center+(normal*np.cos(phi)+cross*np.sin(phi))*(width*(1-.97*t**1.4))[:,None])
    v2=np.stack(verts,axis=1)
    for i in range(nv-1):
        for k in range(nside):
            a=i*nside+k;b=i*nside+(k+1)%nside
            tri.extend(((a,b,a+nside),(b,b+nside,a+nside)))
    f2=(np.array(tri)[None,:,:]+np.arange(len(pick))[:,None,None]*(nv*nside)).reshape(-1,3)
    # Sample a little of the measured hair color at each root for highlights and characteristic graying.
    h,w=atlas.shape[:2]
    color=sample(atlas,np.c_[uvs[:,0]*(w-1),(1-uvs[:,1])*(h-1)])
    shade=rng.uniform(.91,1.12,len(color)) if photographic else rng.uniform(.81,1.20,len(color))
    color=np.uint8(np.clip(color*shade[:,None],0,255))
    return v2.reshape(-1,3),f2,color,nv*nside


def mouth_asset(model,neutral,folder):
    entries=json.loads((VIEWS/"views.json").read_text(encoding="utf-8"))
    talking=next((r for r in entries if r["name"]==ORAL_REF),None)
    if talking is None:
        talking=max((r for r in entries if r["name"].startswith("interview") and .12<r["lip_gap"]<.24),key=lambda r:r["sharpness"])
    src=View(talking)
    rec=src.points[:,:2]*[1,-1]
    width=np.linspace(rec[78,0],rec[308,0],160)
    def curve(ids):
        idx=np.argsort(rec[ids,0]);return np.interp(width,rec[ids,0][idx],rec[ids,1][idx])
    frac=np.linspace(.07,.95,48)[:,None]
    photo=cv2.remap(src.rgb,np.tile(width,(48,1)).astype("f4"),((1-frac)*curve(UPPER)+frac*curve(LOWER)).astype("f4"),cv2.INTER_CUBIC)
    image=Image.fromarray(photo);image.save(folder/"mouth-color.png")
    lm=robot(model.embed(neutral))
    ids=[i for i in UPPER if i in model.mp];top=lm[[np.flatnonzero(model.mp==i)[0] for i in ids]]
    order=np.argsort(top[:,1]);top=top[order]
    u,v=np.meshgrid(np.linspace(0,1,32),np.linspace(0,1,5))
    lateral=(top[0,1]+top[-1,1])/2+(u-.5)*(top[-1,1]-top[0,1])*1.15
    coords=np.stack([np.interp(lateral,top[:,1],top[:,0]),lateral,np.interp(lateral,top[:,1],top[:,2])],axis=-1)
    coords[...,0]-=.0041+.0028*v
    coords[...,2]+=.0014-.0168*v*(.37+.63*np.sin(np.pi*u))
    faces=[]
    for i in range(4):
        for j in range(31):
            k=i*32+j;faces.extend(((k,k+32,k+1),(k+1,k+32,k+33)))
    f=np.array(faces);uv=np.stack([u,1-v],axis=-1).reshape(-1,2)
    vertices=coords.reshape(-1,3)
    with (folder/"mouth.obj").open("w",encoding="ascii") as output:
        for p in vertices:output.write("v %.7f %.7f %.7f\n"%tuple(p))
        for a,b in uv:output.write("vt %.7f %.7f\n"%(a,1-b))
        for face in f+1:output.write("f "+" ".join(f"{i}/{i}" for i in face)+"\n")
    return (vertices,f,uv,image),lm[[np.flatnonzero(model.mp==i)[0] for i in [13,14,78,308]]]


def collar_bridge(surf,ids,v,f,uv,jaw,torso):
    # The FLAME neck ends along an uneven open loop. Extend it down inside the
    # polo and bind its lowest ring to the torso, preserving the real throat.
    faces=surf["f"]
    edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    _,first,counts=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    border=edges[first[counts==1]]
    border=border[np.max(surf["pos"][border,1],axis=1)<-7.6]
    if len(border)<20:raise RuntimeError("Could not identify the anatomical neck boundary")
    ring=np.unique(border)
    index={int(i):j for j,i in enumerate(ring)}
    lookup={int(i):j for j,i in enumerate(ids[:,0])}
    ix=np.array([lookup[int(i)] for i in ring])
    q=v[ix].copy();center=-5.25
    angle=np.arctan2(q[:,0],q[:,2]-center)
    rings=[ix]
    for depth,rx,rz in [(-15.35,4.10,4.06),(-17.15,4.15,4.12)]:
        new=np.stack([rx*np.sin(angle),np.full(len(ring),depth),center+rz*np.cos(angle)],1)
        rings.append(np.arange(len(ring))+len(v))
        v=np.vstack((v,new));uv=np.vstack((uv,uv[ix]))
        jaw=np.r_[jaw,np.zeros(len(ring))];torso=np.r_[torso,np.ones(len(ring))]
    i=np.array([index[int(u)] for u,_ in border]);j=np.array([index[int(u)] for _,u in border])
    for r0,r1 in zip(rings,rings[1:]):
        f=np.vstack((f,np.c_[r0[j],r0[i],r1[i]],np.c_[r1[i],r1[j],r0[j]]))
    cap=len(v)
    v=np.vstack((v,np.mean(v[rings[-1]],axis=0)));uv=np.vstack((uv,uv[ix[0]]))
    jaw=np.r_[jaw,0.];torso=np.r_[torso,1.]
    f=np.vstack((f,np.c_[rings[-1][j],rings[-1][i],np.full(len(i),cap)]))
    return v,f,uv,jaw,torso


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=CANDIDATE)
    output=cli.parse_args().output
    output.mkdir(parents=True,exist_ok=True)
    model,cams,primary,report=calculate()
    surf=anatomy(model,cams,primary)
    img,coverage,palette=texture(model,surf,primary)
    write_head(output,model,surf,img,coverage,primary,report)


def write_head(output,model,surf,img,coverage,primary,report,metadata=None):
    output.mkdir(parents=True,exist_ok=True)
    fibers,hair_faces,colors,per=strands(surf,primary,img,surf["uv"],photographic=bool(metadata and metadata.get("generated_primary")))
    # Head surface and individual fibers share one portable, embedded PBR color atlas.
    h,w=img.shape[:2];border=64
    padded=np.empty((h,w+border,3),np.uint8);padded[:,:w]=img;padded[:,w:]=img[:,-1:]
    padded[:,:w]=img
    gridw=border//3
    rr=np.arange(len(colors))//gridw;cc=np.arange(len(colors))%gridw
    for i,col in enumerate(colors):padded[rr[i]*3:rr[i]*3+3,w+cc[i]*3:w+cc[i]*3+3]=col
    ids,remap=np.unique(np.stack((surf["f"],surf["fuv"]),axis=2).reshape(-1,2),axis=0,return_inverse=True)
    v=surf["pos"][ids[:,0]];f=remap.reshape(-1,3)
    uv=surf["uv"][ids[:,1]].copy();uv[:,0]=(uv[:,0]*(w-1)+.5)/(w+border)
    fiber_uv=np.stack([(w+cc*3+1.5)/(w+border),1-(rr*3+1.5)/h],axis=1)
    jaw=surf["jaw"][ids[:,0]];torso=1-soft(-14,-9.5,v[:,1])
    v,f,uv,jaw,torso=collar_bridge(surf,ids,v,f,uv,jaw,torso)
    f=np.vstack((f,hair_faces+len(v))).astype(np.int32);v=np.vstack((v,fibers))
    jaw=np.r_[jaw,np.zeros(len(fibers))].astype("f4");torso=np.r_[torso,np.zeros(len(fibers))].astype("f4")
    uv=np.vstack((uv,np.repeat(fiber_uv,per,axis=0))).astype("f4")
    vertices=robot(v).astype("f4");pivot=robot(model.pivot)
    photo=Image.fromarray(padded);photo.save(output/"head-color.png")
    oral,mouth=mouth_asset(model,surf["neutral"],output)
    is_baked=bool(metadata and metadata.get("generated_primary"))
    export_head(output,vertices,f,uv,photo,jaw,pivot,oral,baked=is_baked)
    mj_uv=uv.copy();mj_uv[:,1]=1-mj_uv[:,1]
    write_skin(output/"head.skn",vertices,mj_uv,f,jaw,pivot,torso)
    np.savez_compressed(output/"head-rig.npz",vertex=vertices,tri=f,uv=uv,jaw=jaw,torso=torso,pivot=pivot,mouth=mouth,**({"baked_photo":np.uint8(1)} if is_baked else {}))
    report.update(model="FLAME 2023 Open 60-dimensional identity, per-image expression and jaw, segmented scalp and strand geometry",
                  vertex_count=len(vertices),triangle_count=len(f),strand_count=len(colors),atlas_directly_observed_fraction=coverage,
                  oral_source=ORAL_REF,fitted_exposures=len(report["fit"]),heldout_exposures=len(report["holdout"]),
                  posterior_hair_source=("private generated rear study plus real segmented hair patches" if (BASE/"private/generated-angles/rear-guide.npz").exists() else "real segmented hair patches only"),
                  atlas_size=list(photo.size),asset_extent_m=np.ptp(vertices,axis=0).tolist(),primary=primary.name)
    if metadata:
        report.update(metadata)
        if metadata.get("generated_primary"):
            report.pop("atlas_directly_observed_fraction",None)
    (output/"fit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(output,report["vertex_count"],report["triangle_count"],report["asset_extent_m"],flush=True)


if __name__=="__main__":
    main()
