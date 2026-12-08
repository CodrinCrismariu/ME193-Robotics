"""Fuse the registered photos onto a fully three-dimensional, jaw-rigged instructor head."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay
from PIL import Image
import trimesh
from fit import BASE, VIEWS, View, fit, read_obj
from texture import bake
from export import export_head, oral_surface
from skin import write_skin

OUTPUT=BASE/"private/fitted"
CENTER=-3.4
SCALE=.0092
JAW_PIVOT=np.array([-.007,0,.122])
THETA=240
ROWS=155


def soft(a,b,x):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)


def sample(image,xy,inter=cv2.INTER_LINEAR):
    shape=xy.shape[:-1]
    xy=xy.reshape(-1,2).astype("f4")
    pieces=[]
    for start in range(0,len(xy),24000):
        p=xy[start:start+24000]
        pieces.append(cv2.remap(image,p[:,0,None],p[:,1,None],inter,borderMode=cv2.BORDER_REPLICATE)[:,0])
    return np.concatenate(pieces).reshape(shape+image.shape[2:])


def project(view,point):
    xy=view.project(point)
    xy[...,1]*=-1
    return xy


def closed_mouth_shape(model,primary):
    lm=primary.points
    p=np.c_[(lm[:,:2]-primary.shift)/primary.scale,(lm[:,2]-primary.depth_offset)/primary.scale]@primary.cam
    keep=soft(-7,-5.9,model[:,1])*(1-soft(-2,-1.5,model[:,1]))*(1-soft(2.1,4,np.abs(model[:,0])))
    return model+(p-model)*keep[:,None]*.85


def skull_radius(h,y,theta):
    verts,tri=read_obj(BASE/"models/headbase.obj","body")
    good=(verts[tri,1].min(1)>5.53)&(abs(verts[tri,0]).max(1)<.93)
    mesh=trimesh.Trimesh(verts,tri[good],process=False)
    pts,_=trimesh.sample.sample_surface(mesh,1050000,seed=318)
    p=(pts-[0,7.284,1.36])*[10.1,10.4,10.65]+[0,2.6,4.0]
    # Adapt relative crown height to the segmented live interview.
    positive=p[:,1]>3
    p[positive,1]=3+(p[positive,1]-3)*(h-3)/(15.15-3)
    angles=np.mod(np.arctan2(p[:,0],p[:,2]-CENTER)+np.pi,2*np.pi)
    rows=np.rint((p[:,1]-y[0])/(y[-1]-y[0])*(len(y)-1)).astype(int)
    cols=np.rint(angles/(2*np.pi)*len(theta)).astype(int)%len(theta)
    ok=(rows>=0)&(rows<len(y))
    radii=np.hypot(p[:,0],p[:,2]-CENTER)
    prior=np.zeros((len(y),len(theta)))
    np.maximum.at(prior,(rows[ok],cols[ok]),radii[ok])
    tiled=np.tile(prior,(1,3));ii=ndi.distance_transform_edt(tiled==0,return_distances=False,return_indices=True)
    prior=tiled[tuple(ii)][:,len(theta):2*len(theta)]
    return ndi.gaussian_filter(prior,(.6,.8),mode=("nearest","wrap"))


def crown(view):
    # Estimate the hair top in head coordinates with the same pose that fitted the face.
    y=np.linspace(8,18,251)
    xyz=np.stack([0*y,y,0*y+CENTER],-1)
    label=sample(view.labels,project(view,xyz),cv2.INTER_NEAREST)
    region=y[label==1]
    return region.max() if region.size else 14.


def outer_surface(face,views,primary):
    h=float(np.clip(crown(primary),11,17))
    y=np.linspace(-14.2,h,ROWS)
    a=np.linspace(-np.pi,np.pi,THETA,endpoint=False)
    th,yy=np.meshgrid(a,y)
    prior=skull_radius(h,y,a)
    prior+=.7*soft(3,10,yy)*soft(0,.7,prior)
    def xyz(radius):
        return np.stack([np.sin(th)*radius,yy,CENTER+np.cos(th)*radius],axis=-1)
    # Three independent silhouettes constrain the scalp, temples and visible ears.
    offsets=np.linspace(-2.4,2.4,25)
    off_abs=np.zeros_like(prior);evidence=np.zeros_like(prior)
    for view in views:
        if view.name not in (primary.name,"lecture","conversation","interview-16.01"):continue
        oblique=1-soft(.05,.48,np.abs(np.sin(th)*view.cam[2,0]+np.cos(th)*view.cam[2,2]))
        if view.name=="conversation":oblique*=.45
        outer=np.full_like(yy,-3.)
        for offset in offsets:
            pos=xyz(prior+offset)
            xy=project(view,pos)
            label=sample(view.labels,xy,cv2.INTER_NEAREST)
            valid=((label==1)|(label==3)|(label==2))&(xy[...,0]>=1)&(xy[...,0]<view.rgb.shape[1]-1)
            if view.name=="conversation":
                valid&=(xy[...,0]>100)|(xy[...,1]<115)
            outer=np.where(valid,offset,outer)
        weight=oblique*(outer>=-2.4)*soft(-6,-2,yy)*(1-soft(h-1,h,yy))
        off_abs+=np.clip(outer,-1.4,1.8)*weight
        evidence+=weight
    prior+=ndi.gaussian_filter(off_abs,(2,3),mode=("nearest","wrap"))/(.2+ndi.gaussian_filter(evidence,(2,3),mode=("nearest","wrap")))
    # Sparse landmark triangles bound the observed anterior face. The anatomical prior completes its periphery.
    fa=np.arctan2(face[:,0],face[:,2]-CENTER)
    fr=np.hypot(face[:,0],face[:,2]-CENTER)
    learned=LinearNDInterpolator(np.c_[fa,face[:,1]],fr)(th,yy)
    mask=np.isfinite(learned)
    dist=ndi.distance_transform_edt(mask,sampling=(.18,.18))
    influence=.99*soft(0,.65,dist)
    r=prior*(1-influence)+np.nan_to_num(learned)*influence
    r=ndi.gaussian_filter(r,(1.8,1.15),mode=("nearest","wrap"))
    r[-1,:]=.025
    # Insert the lip line as a surface row so its two edges can move independently.
    lip=[78,95,88,178,87,14,317,402,318,324,308]
    lt=np.arctan2(face[lip,0],face[lip,2]-CENTER)
    order=np.argsort(lt);lt=lt[order];ly=face[lip,1][order]
    center=int(np.argmin(abs(y-np.median(ly))))
    target=np.interp(a,lt,ly)
    in_lips=1-soft(np.max(abs(lt)),np.max(abs(lt))+.19,np.abs(a))
    delta=(target-y[center])*in_lips
    yy=yy+np.exp(-((yy-y[center])/1.4)**2)*delta[None,:]
    # Resample radial anatomy at the new rows.
    interpolated=np.stack([np.interp(yy[:,i],y,r[:,i]) for i in range(THETA)],axis=1)
    p=xyz(interpolated)
    # The helix and concha sit around the ear location on the anatomical head template.
    ear_u=(p[...,2]+6.0+.12*(p[...,1]-1.2))/1.65
    ear_v=(p[...,1]-1.2)/2.72
    ear_r=np.hypot(ear_u,ear_v)
    relief=.36*np.exp(-((ear_r-.81)/.18)**2)-.21*np.exp(-((ear_u-.10)**2+ear_v**2)/.21)
    p[...,0]+=np.sign(p[...,0])*relief*soft(5.9,7.3,np.abs(p[...,0]))
    p=np.insert(p,center+1,p[center],axis=0)
    # Texture coordinates are continuous across the invisible posterior seam; preserve the duplicate endpoint.
    p=np.concatenate([p,p[:,:1]],axis=1)
    rr,cc=p.shape[:2];n=THETA
    triangles=[]
    mouth=(a>lt.min()+.015)&(a<lt.max()-.015)
    for row in range(rr-1):
        for col in range(n):
            if row==center and mouth[col]: continue
            k=row*cc+col
            triangles.extend(((k,k+1,k+cc),(k+1,k+cc+1,k+cc)))
    # Add a cap over the neck opening for other 3D viewers.
    for col in range(1,n-1): triangles.append((0,col+1,col))
    u=np.linspace(0,1,cc); vv=np.linspace(0,1,rr)
    uv=np.stack(np.meshgrid(u,vv),axis=-1)
    ylocal=p[...,1]; x=p[...,0]
    lipheight=np.interp(np.append(a,a[0]),lt,ly)
    front=soft(.5,4.3,p[...,2])
    chin=(1-soft(lipheight+.05,lipheight+1.5,ylocal))*front*(1-soft(3.1,6.1,np.abs(x)))
    # Taper around the corners. Set the duplicated upper edge to the upper lip.
    upper=(np.arange(rr)>center)[:,None]
    pinch=(1-soft(.75,1.2,np.abs(x)/max(1,np.max(abs(face[lip,0])))))*np.exp(-((ylocal-lipheight)/.85)**2)
    chin*=1-np.where(upper,pinch,0)
    corner=soft(.52,1.03,np.abs(x)/max(1,np.max(abs(face[lip,0]))))
    chin*=1-.94*corner*np.exp(-((ylocal-lipheight)/1.25)**2)
    chin*=soft(-14,-9.3,ylocal)
    geo=(p[..., [2,0,1]]*SCALE+[.040,0,.129])
    return p,np.asarray(triangles,dtype=np.int32),uv,chin,geo,(h,center)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    face,facetri,views,name,qa=fit()
    primary=next(v for v in views if v.name==name)
    face=closed_mouth_shape(face,primary)
    points,faces,uv,jaw,geo,extra=outer_surface(face,views,primary)
    texture,coverage=bake(points,face,views,primary,project,sample)
    img=Image.fromarray(texture)
    img.save(OUTPUT/"head-color.png")
    vertices=geo.reshape(-1,3).astype("f4")
    uv=uv.reshape(-1,2).astype("f4")
    mouth=face[[13,14,78,308]].copy()
    mouth=mouth[:,[2,0,1]]*SCALE+[.040,0,.129]
    recorded=json.loads((VIEWS/"views.json").read_text(encoding="utf-8"))
    talking=max((r for r in recorded if r["name"].startswith("interview") and .12<r["lip_gap"]<.24),key=lambda r:r["sharpness"])
    oral=oral_surface(OUTPUT,View(talking),geo,extra[1],face,SCALE,jaw,JAW_PIVOT)
    export_head(OUTPUT,vertices,faces,uv,img,jaw.ravel(),JAW_PIVOT,oral)
    np.savez_compressed(OUTPUT/"head-rig.npz",vertex=vertices,tri=faces,uv=uv,jaw=jaw.ravel().astype("f4"),pivot=JAW_PIVOT,mouth=mouth)
    mujoco_uv=uv.copy()
    mujoco_uv[:,1]=1-mujoco_uv[:,1]
    write_skin(OUTPUT/"head.skn",vertices,mujoco_uv,faces,jaw.ravel(),JAW_PIVOT)
    qa.update(vertex_count=len(vertices),triangle_count=len(faces),asset_extent_m=np.ptp(vertices,axis=0).tolist(),
              atlas_directly_observed_fraction=round(coverage,3),atlas_size=list(img.size),crown_height_cm=round(extra[0],2))
    (OUTPUT/"fit.json").write_text(json.dumps(qa,indent=2),encoding="utf-8")
    print(OUTPUT,qa["asset_extent_m"],coverage,flush=True)


if __name__=="__main__":
    main()
