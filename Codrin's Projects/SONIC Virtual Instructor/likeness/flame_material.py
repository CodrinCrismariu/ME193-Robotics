"""Bake expression-aware photographic correspondences into the FLAME UV layout."""
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
import trimesh
from build import project,sample,soft
from flame_surface import raster,at_vertices
from texture import multiband,normalize_exposure

SIZE=1536


from hair_material import hair_color
from burst import fused_detail


def texture(model,surf,primary):
    mesh,f,uv,fuv=surf["pos"],surf["f"],surf["uv"],surf["fuv"]
    pixels=np.c_[uv[:,0]*SIZE,(1-uv[:,1])*SIZE].astype("f4")
    face_id,barys,_=raster(pixels,fuv,np.ones(len(uv),dtype="f4"),SIZE,SIZE)
    good=face_id>=0
    fi=face_id[good];b=barys[good]
    def interpolate(values):
        if values.ndim==1:return np.einsum("pk,pk->p",b,values[f[fi]])
        return np.einsum("pk,pkc->pc",b,values[f[fi]])
    xyz=interpolate(mesh.astype("f4"));x,y,z=xyz.T
    hair=interpolate(surf["hair"].astype("f4"))
    ear=interpolate(surf["ear"].astype("f4"))
    normals=trimesh.Trimesh(mesh,f,process=False).vertex_normals.copy().astype("f4")
    normal=interpolate(normals);normal/=np.maximum(1.e-6,np.linalg.norm(normal,axis=1,keepdims=True))
    front=soft(-.01,.83,(z+4.7)/np.maximum(1,np.hypot(x,z+4.7)))
    skin=np.median(primary.rgb[primary.labels==3],axis=0)
    hairref=np.median(primary.rgb[primary.labels==1],axis=0)
    palette=np.quantile(primary.rgb[primary.labels==1],[.16,.82],axis=0)
    photographed_hair=hair_color(xyz,normal,hair,surf["chosen"],primary)
    skin_grain=.55*np.sin(x*71+y*63+np.sin(z*37))+.42*np.sin(x*115-y*73)
    fallback=skin[None,:]+skin_grain[:,None]
    side=next(c for c in surf["chosen"] if c.name=="lecture")
    side_float=side.rgb.astype("f4")
    neckmask=(side.labels==2)&(side_float[:,:,0]>1.05*side_float[:,:,2])&(side_float[:,:,0]>1.025*side_float[:,:,1])
    close=ndi.distance_transform_edt(~neckmask,return_distances=False,return_indices=True)
    angle=np.arctan2(x,z+4.8)
    pix=np.c_[153+13*np.sin(angle)+3.5*np.sin(.45*y),254+np.clip((-y-3)*4.1,0,44)]
    actual=sample(normalize_exposure(side,skin,hairref)[tuple(close)],pix,cv2.INTER_CUBIC)
    neck=(1-soft(-4.7,-1.3,y))*(1-soft(-3.,.4,z))
    edge_shadow=1-.10*np.exp(-((y+5.1)/1.4)**2)
    fallback=fallback*(1-.81*neck[:,None])+actual*edge_shadow[:,None]*(.81*neck[:,None])
    fallback=fallback*(1-hair[:,None])+photographed_hair*hair[:,None]
    colors=[];weights=[]
    nearoutside=ndi.distance_transform_edt(~good,return_distances=False,return_indices=True)
    def full(vals):
        arr=np.zeros((SIZE,SIZE)+vals.shape[1:],"f4");arr[good]=vals
        return arr[tuple(nearoutside)]
    def add(rgb,w):
        colors.append(full(rgb));weights.append(full(w))
    for cam in surf["chosen"]:
        posed=surf["sub"]@model.local(cam)+surf["disp"]+surf["neckshift"]
        pnorm=trimesh.Trimesh(posed,f,process=False).vertex_normals.copy()
        screen,_,dbuf=at_vertices(cam,posed,f,pnorm)
        known=model.embed(model.local(cam))
        errors=cam.points[model.mp,:2]*[1,-1]-project(cam,known)
        interp=RBFInterpolator(known,errors,kernel="thin_plate_spline",smoothing=.4,degree=1)
        closest=cKDTree(known).query(posed,k=1)[0]
        correction=interp(posed)*np.exp(-((closest/3.6)**2))[:,None]
        # Matching the anatomical ear to the unobscured photographs keeps it on the pinna.
        eardata=[]
        if cam is primary:eardata=[(-1,145,200),(1,326,202)]
        if cam.name=="lecture":eardata=[(1,207,190)]
        for side,px,py in eardata:
            ear_anchor=np.array([side*7.7,1.25,-5.7])
            offset=np.array([px,py])-project(cam,ear_anchor)
            delta=posed-ear_anchor
            locality=np.exp(-.5*((delta[:,0]/1.9)**2+(delta[:,1]/2.5)**2+(delta[:,2]/2.2)**2))
            correction+=np.clip(offset,-19,19)[None,:]*locality[:,None]
        xy=interpolate((screen+correction).astype("f4"))
        xy_raw=interpolate(screen.astype("f4"))
        shade=normalize_exposure(cam,skin,hairref)
        img=(cam.rgb*(.78 if cam is primary else .32)+shade*(.22 if cam is primary else .68)).astype("f4")
        mask=np.isin(cam.labels,[1,2,3])
        rgb_float=cam.rgb.astype("f4")
        blue_cloth=(rgb_float[:,:,2]>rgb_float[:,:,0]*1.02)&(rgb_float[:,:,2]>rgb_float[:,:,1]*1.04)
        mask &= ~((cam.labels==2)&blue_cloth)
        if cam.name=="manifold":
            yy,xx=np.indices(mask.shape)
            mask&=(xx<136)
        if cam.name=="conversation":
            Y,X=np.indices(mask.shape);mask&=(X>np.interp(Y,[0,110,154,225,310],[0,2,105,90,110]))|(Y<110)
        nearest=ndi.distance_transform_edt(~mask,return_distances=False,return_indices=True)
        image=img[tuple(nearest)]
        # Suppress photographed ear folds on surrounding skull texels. The
        # anatomically bounded, one-source-per-ear material restores them below.
        removable=np.zeros(mask.shape,np.uint8)
        for sign in [-1,1]:
            if sign*cam.cam[2,0]<-.48:continue
            region=(surf["ear"]>.80)&(posed[:,0]*sign>0)
            if not region.any():continue
            pp=screen[region]
            lo,hi=np.quantile(pp,[.015,.985],axis=0)
            center=np.rint((hi+lo)/2).astype(int)
            radius=np.maximum(2,np.rint((hi-lo)*[.64,.64]).astype(int))
            cv2.ellipse(removable,tuple(center),tuple(radius),0,0,360,1,-1)
        removable&=np.uint8((cam.labels!=0)&(cam.labels!=4))
        cleaned=cv2.inpaint(np.uint8(np.clip(image,0,255)),removable,4,cv2.INPAINT_TELEA)
        orig=sample(image,xy,cv2.INTER_CUBIC)
        clean=sample(cleaned,xy,cv2.INTER_CUBIC)
        remain=soft(.12,.80,ear)[:,None]
        color=orig*remain+clean*(1-remain)
        if cam is primary:
            hi=fused_detail(cam)
            # Preserve eye and lip detail from a single neutral gaze/expression.
            source_hi=sample(hi.astype("f4"),2*(xy+.5)-.5,cv2.INTER_CUBIC)
            base_hi=sample(cam.rgb.astype("f4"),xy,cv2.INTER_CUBIC)
            color=np.clip(color+1.05*(source_hi-base_hi),0,255)
        signed=ndi.distance_transform_edt(mask)-ndi.distance_transform_edt(~mask)
        valid=soft(-.8,3.5,sample(signed.astype("f4"),xy))
        valid*=soft(0,4,xy[:,0])*soft(0,4,cam.rgb.shape[1]-xy[:,0])*soft(0,4,xy[:,1])*soft(0,4,cam.rgb.shape[0]-xy[:,1])
        cosine=np.maximum(0,normal@cam.cam[2])
        dep=interpolate((posed@cam.cam[2]).astype("f4"))
        zbuf=sample(dbuf,xy_raw,cv2.INTER_NEAREST)
        vis=1-soft(.25,1.25,zbuf-dep)
        if cam is primary:
            w=(1+70*front**2)*cosine**2
            vis=np.maximum(vis,.6*front*soft(0,2.5,z))
        elif cam.name=="profile":
            w=(1-.999*front)*cosine**4*.28
        elif cam.name=="manifold":
            # The actual opposite profile establishes the pinna and posterior cheek.
            w=(1-.995*front)*cosine**3*.95
        elif cam.name=="stagewide":
            w=(1-.98*front)*cosine**3*1.35
        elif cam.name=="interview-16.01":
            w=(1-.98*front)*cosine**4*.9
        else:w=(1-.97*front)*cosine**2.7*1.25
        # Preserve a measured hairline. A source may show a different hairstyle and expression.
        hairlab=sample((cam.labels==1).astype("f4"),xy)
        agree=1-.80*soft(.35,.95,abs(hairlab-hair))
        add(color,w*valid*vis*agree)
    total=np.sum(weights,axis=0)
    confidence=soft(.001,.043,total)
    weights=[w/np.maximum(1.e-7,total)*confidence for w in weights]
    out=multiband([*colors,full(fallback)],[*weights,1-confidence],levels=5)
    # Independent photographs capture each ear. Their registration is confined to
    # the official anatomical pinna regions, which keeps ear folds off the scalp.
    ear_sources=[
        ("lecture",1,(192.7,164.,29.,52.),
         [(200,168),(214,164),(220,166),(222,175),(221,188),(217,200),(205,211),(197,217),(193,215),(193,204),(196,195),(193,188),(194,178),(195,172)]),
        ("manifold",-1,(39.,55.,22.,38.),
         [(39,68),(39,64),(41,59),(44,56),(48,55),(51,57),(53,61),(55,64),(58,65),(61,68),(60,72),(57,77),(56,83),(55,89),(53,93),(50,92),(46,90),(43,85),(41,79)])]
    flat=out[good]
    for name,sign,(px,py,pw,ph),outline in ear_sources:
        ref=next(c for c in surf["chosen"] if c.name==name)
        take=(ear>.008)&(x*sign>0)
        exy=project(ref,xyz[take])
        low,high=np.quantile(exy[ear[take]>.92],[.005,.995],axis=0)
        exy=np.array([px,py])+((exy-low)/(high-low))*[pw,ph]
        mask=np.zeros(ref.rgb.shape[:2],np.uint8);cv2.fillPoly(mask,[np.asarray(outline,np.int32)],1)
        near=ndi.distance_transform_edt(mask==0,return_distances=False,return_indices=True)
        corrected=.28*ref.rgb+.72*normalize_exposure(ref,skin,hairref)
        pinna=sample(corrected[tuple(near)].astype("f4"),exy,cv2.INTER_CUBIC)
        amount=.93*soft(.10,.73,ear[take])[:,None]
        flat[take]=flat[take]*(1-amount)+pinna*amount
    # G1 collar interpolation extends the lowest texture row. Sample a clean
    # central patch of the real throat there to keep shirt pixels out of the nape.
    nape=(1-soft(-9.4,-5.4,y))*(1-soft(-3.6,.2,z))*(1-hair)
    throat_xy=np.c_[235+13*np.sin(angle)+2.8*np.sin(.39*y),323+np.clip((-y-4.5)*2.3,0,20)+2*np.cos(2*angle)]
    throat=sample(primary.rgb.astype("f4"),throat_xy,cv2.INTER_CUBIC)
    # The stable low-frequency skin color retains a mild shadow under the hair.
    throat=.72*throat+.28*skin
    flat=flat*(1-nape[:,None])+throat*nape[:,None]
    out[good]=flat
    # The frontal eyelids and iris retain the neutral optical burst.
    out=np.uint8(np.clip(out,0,255))
    return out,float(np.mean(confidence[good]>.5)),palette
