"""Bake the high-resolution generated photographs to a measured, articulated anatomical surface."""
import cv2
import numpy as np
import trimesh
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from build import soft,sample
from fit import BASE
from flame_surface import raster
from image_registration import cameras

SIZE=1792

def design_contour(surf,views,lm,normals):
    target=lm[:468]
    lhs=np.tile(np.eye(3)*2.1,(len(target),1,1));rhs=np.zeros_like(target)
    for cam in views:
        if len(cam.points)<468:continue
        obs=(cam.points[:468,:2]-cam.raw(target))/cam.scale
        obs[:,1]*=-1
        stable=soft(-.1,.45,normals[:468]@cam.cam[2])
        if abs(cam.nom)>1.12:stable*=soft(-.8,.8,target[:,0]*np.sign(cam.nom))
        stable*=np.minimum(1,.65/(np.linalg.norm(obs,axis=1)+.002))
        R=cam.cam[:2]
        lhs+=stable[:,None,None]*(R.T@R)
        rhs+=stable[:,None]*(obs@R)
    correction=np.linalg.solve(lhs,rhs[:,:,None])[:,:,0]
    smoothed=RBFInterpolator(target,correction,kernel="thin_plate_spline",smoothing=.21,neighbors=45)
    def apply(v):
        d=cKDTree(target).query(v)[0];corr=smoothed(v)*np.exp(-(d/2.8)**2)[:,None]
        return corr*np.minimum(1,.42/np.maximum(.0001,np.linalg.norm(corr,axis=1)))[:,None]
    offsets=apply(surf["pos"])*(1-surf["hair"][:,None])*(1-surf["ear"][:,None])
    surf["pos"]=surf["pos"]+offsets
    updated=lm+apply(lm)
    for cam in views:
        cam.fit(updated,normals,surf)
        cam.calibrate_hair(surf)
    print("Maximum guided face offset (mm)",np.max(np.linalg.norm(offsets,axis=1))*9.2,flush=True)
    return updated

def surface_model(surf,views):
    pos=surf["pos"];f=surf["f"]
    normals=trimesh.Trimesh(pos,f,process=False).vertex_normals.copy()
    x,y,z=pos.T
    proposed=np.zeros(len(pos));weights=np.zeros(len(pos))
    depthmaps={}
    for cam in views:
        xy=cam.raw(pos);dep=(pos@cam.cam[2]).astype("f4")
        _,_,db=raster(xy.astype("f4"),f,dep,cam.w,cam.h);depthmaps[cam.name]=db
        d=sample(db,xy,cv2.INTER_NEAREST)-dep
        toward=soft(.08,.72,normals@cam.cam[2])*(1-soft(.35,1.0,d))
        m=sample((cam.labels==1).astype("f4"),xy)
        proposed+=m*toward;weights+=toward
    az=abs(np.arctan2(x,z+5.0))
    allowed=np.maximum(soft(3.5,6,y),soft(.85,1.5,az)*soft(-5.2,-3.7,y))*(1-surf["ear"])
    integrated=(proposed+.28*surf["hair"])/(weights+.28)
    surf["hair"]=np.clip((.42*surf["hair"]+.58*integrated)*allowed,0,1)
    scalp=surf["hair"]*(1-surf["ear"])
    move=np.zeros(len(pos));mass=np.zeros(len(pos))
    for cam in views:
        xy=cam.raw(pos)
        mask=(cam.labels==1).astype("f4")
        normal_speed=np.linalg.norm(cam.raw(pos+normals)-xy,axis=1)
        edge=(1-soft(.04,.35,abs(normals@cam.cam[2])))*soft(.23,.82,scalp)
        ztest=sample(depthmaps[cam.name],xy,cv2.INTER_NEAREST)-pos@cam.cam[2]
        edge*=1-soft(.52,1.5,ztest)
        inside=sample(mask,xy)>.5
        first_cross=np.full(len(pos),2.5)
        # At a silhouette, the outward normal approximately follows the image
        # distance to the observed hair edge.
        for d in np.linspace(.12,2.35,14):
            side=np.where(inside,d,-d)
            status=sample(mask,cam.raw(pos+normals*side[:,None]))>.5
            first_cross=np.where((status!=inside)&(first_cross>2.4),d,first_cross)
        measured=np.where(inside,first_cross,-first_cross)
        beyond=inside&(first_cross>=2.4)
        measured=np.where(beyond,1.65,measured)
        weight=edge*((first_cross<2.4)+.42*beyond)*soft(7,16,normal_speed)
        move+=weight*measured;mass+=weight
    delta=move/(.24+mass)
    smoothing=trimesh.smoothing.laplacian_calculation(trimesh.Trimesh(pos,f,process=False),equal_weight=True)
    for i in range(7):delta=.53*delta+.47*smoothing@delta
    adjustment=np.clip(delta,-1.12,1.65)*soft(.23,.72,scalp)
    surf["pos"]=pos+normals*adjustment[:,None]
    ridge=np.zeros(len(pos));rw=np.zeros(len(pos))
    for cam in views:
        xy=cam.corrected(surf["pos"],scalp)
        greys=cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2GRAY).astype("f4")
        locks=cv2.GaussianBlur(greys,(0,0),2.6)-cv2.GaussianBlur(greys,(0,0),10)
        w=soft(.18,.78,normals@cam.cam[2])*sample((cam.labels==1).astype("f4"),xy)
        ridge+=w*sample(locks,xy);rw+=w
    relief=np.clip(ridge/(2.+rw)/11,-1,1)*.17*soft(.42,.88,scalp)
    surf["pos"]+=normals*relief[:,None]
    for cam in views:cam.calibrate_hair(surf)
    return dict(median_absolute_displacement_mm=float(np.median(abs(adjustment[scalp>.65]))*9.2),maximum_mm=float(np.max(abs(adjustment))*9.2))


def bake(surf,views,neutral):
    f,uv,fu=surf["f"],surf["uv"],surf["fuv"];v=surf["pos"]
    raw=np.c_[uv[:,0]*SIZE,(1-uv[:,1])*SIZE].astype("f4")
    fid,bc,_=raster(raw,fu,np.ones(len(uv),"f4"),SIZE,SIZE)
    covered=fid>=0;ii=fid[covered];bb=bc[covered].astype("f4")
    def pick(attr):
        if attr.ndim==1:return np.einsum("pk,pk->p",bb,attr[f[ii]])
        return np.einsum("pk,pkc->pc",bb,attr[f[ii]])
    xyz=pick(v.astype("f4"));hair=pick(surf["hair"].astype("f4"));ear=pick(surf["ear"].astype("f4"))
    normal=pick(trimesh.Trimesh(v,f,process=False).vertex_normals.copy().astype("f4"))
    normal/=np.maximum(1.e-5,np.linalg.norm(normal,axis=1,keepdims=True))
    x,y,z=xyz.T
    az=np.arctan2(x,z+5.15)
    # The neutral camera determines both pupils, eyelids, nostrils and lip seam.
    # Oblique sources become dominant on lateral cheeks, ears and hair.
    eyes=np.exp(-.5*((abs(x)-3.35)/1.65)**4-.5*((y-2.8)/1.85)**4)
    mouth=np.exp(-.5*(x/2.65)**4-.5*((y+4.25)/1.42)**4)
    midline=np.exp(-.5*(x/1.58)**4-.5*((y-.35)/4.25)**4)
    protected=np.maximum.reduce((eyes,mouth,midline))*soft(-.7,1.9,z)
    low=np.zeros_like(xyz);hi=np.zeros_like(xyz);wl=np.zeros(len(x),"f4");wh=wl.copy()
    best=np.zeros(len(x),"f4");winner=np.full(len(x),255,np.uint8)
    measured=np.zeros(len(x),"f4")
    direct={}
    for j,cam in enumerate(views):
        screen=cam.raw(v);d=(v@cam.cam[2]).astype("f4")
        tid,_,dbuf=raster(screen.astype("f4"),f,d,cam.w,cam.h)
        corr=cam.corrected(v,surf["hair"])
        pix=pick(corr.astype("f4"));old=pick(screen.astype("f4"))
        depth=pick(d);buffer=sample(dbuf,old,cv2.INTER_NEAREST)
        occluded=1-soft(.38,1.38,buffer-depth)
        # The opposite camera must not paint the back with its eyes or mouth.
        facing=normal@cam.cam[2]
        vis=soft(-.10,.40,facing)*occluded
        raw_img=cam.rgb.astype("f4")
        blur=cv2.GaussianBlur(raw_img,(0,0),2.0)
        mask=np.isin(cam.labels,[1,2,3])
        inside=ndi.distance_transform_edt(mask).astype("f4")
        outside=ndi.distance_transform_edt(~mask).astype("f4")
        nearest=ndi.distance_transform_edt(~mask,return_distances=False,return_indices=True)
        source=raw_img[tuple(nearest)];soft_source=blur[tuple(nearest)]
        rgb=sample(source,pix,cv2.INTER_CUBIC);lo=sample(soft_source,pix,cv2.INTER_CUBIC)
        q=soft(-.75,2.6,sample(inside-outside,pix))
        q*=soft(0,3,pix[:,0])*soft(0,3,cam.w-pix[:,0])*soft(0,3,pix[:,1])*soft(0,3,cam.h-pix[:,1])
        angle=np.arctan2(np.sin(az-cam.angles[0]),np.cos(az-cam.angles[0]))
        # Angular assignment in surface coordinates keeps both eyes from different
        # subjects/expressions from being averaged into a single gaze.
        favor=np.exp(-.5*(angle/np.deg2rad(25))**2)
        hair_mask=cam.labels==1
        hair_dist=ndi.distance_transform_edt(hair_mask)-ndi.distance_transform_edt(~hair_mask)
        agrees=.025+.975*soft(-.55,2.2,sample(hair_dist.astype("f4"),pix))
        w=(.009+favor)*vis*q*(1-hair+hair*agrees)
        front_cap=hair*soft(-.22,.38,normal[:,2])*np.maximum(soft(-5.,-1.,z),soft(7.,11.,y)*soft(-7.,-4.,z))
        if abs(cam.nom)<.10:
            w*=1+24*protected+7.5*front_cap
        else:
            w*=(1-.989*protected)*(1-.67*front_cap)
        # Use the closest unobstructed profile for the true left and right pinnae.
        ear_view=np.exp(-.5*((abs(cam.angles[0])-np.pi/2)/.43)**2)
        w*=1+3.0*ear*ear_view
        high=w*w*w
        low+=lo*w[:,None];hi+=(rgb-lo)*(1+.14*hair[:,None])*high[:,None];wl+=w;wh+=high
        sw=w>best;winner[sw]=j;best=np.maximum(best,w)
        measured=np.maximum(measured,vis*q)
        direct[cam.name]=dict(yaw=float(np.rad2deg(cam.angles[0])),pitch=float(np.rad2deg(cam.angles[1])),roll=float(np.rad2deg(cam.angles[2])),native_eye_width_px=(float(np.linalg.norm(cam.points[33,:2]-cam.points[263,:2])) if len(cam.points) else None),registration_pixels=getattr(cam,"residual",None))
    output=low/np.maximum(1.e-9,wl[:,None])+1.06*hi/np.maximum(1.e-14,wh[:,None])
    fallback=BASE/"private/v2/head-color.png"
    if fallback.is_file():
        prev=cv2.cvtColor(cv2.imread(str(fallback)),cv2.COLOR_BGR2RGB)
        prev=prev[:,:prev.shape[0]]
        inherited=cv2.resize(prev,(SIZE,SIZE),interpolation=cv2.INTER_CUBIC)[covered]
    else:
        inherited=np.tile(np.median(neutral.rgb[neutral.labels==3],axis=0),(len(output),1))
    confidence=soft(.0002,.019,wl)
    col=output*confidence[:,None]+inherited*(1-confidence[:,None])
    # An ear has folded, partly occluded surfaces. Parameterize the pinna directly
    # from its own full-profile photograph to keep helix detail continuous.
    for name,sign,box,outline in [
        ("guide-left90",1,[276,254,87,119],[(309,275),(317,262),(332,254),(345,255),(356,262),(363,279),(362,301),(352,324),(336,350),(314,367),(295,373),(282,369),(276,357),(281,341),(291,321),(302,309),(307,289)]),
        ("guide-right90",-1,[180,254,79,123],[(212,255),(198,256),(189,262),(181,277),(180,293),(184,315),(199,338),(217,359),(236,374),(249,377),(258,369),(257,350),(251,334),(247,317),(239,300),(232,284),(232,270),(226,259)])]:
        cam=next((g for g in views if g.name==name),None)
        if cam is None:continue
        take=(ear>.01)&(x*sign>0)
        exy=cam.raw(xyz[take])
        lowq,highq=np.quantile(exy[ear[take]>.91],[.005,.995],axis=0)
        exy=np.asarray(box[:2])+(exy-lowq)/(highq-lowq)*box[2:]
        mask=np.zeros(cam.labels.shape,np.uint8);cv2.fillPoly(mask,[np.asarray(outline,np.int32)],1)
        near=ndi.distance_transform_edt(mask==0,return_distances=False,return_indices=True)
        pinna=sample(cam.rgb[tuple(near)],exy,cv2.INTER_CUBIC)
        alpha=soft(.08,.65,ear[take])[:,None]
        col[take]=col[take]*(1-alpha)+pinna*alpha
    rear=next((g for g in views if g.name=="guide-back"),None)
    if rear is not None:
        sx=270+43*np.sin(az);sy=445+np.clip((-y-4.5)*1.85,0,23)
        nape=sample(rear.rgb,np.c_[sx,sy],cv2.INTER_CUBIC)
        sx=271+34*np.sin(az);sy=510+np.clip((-y-6)*3.25,0,37)
        front=sample(neutral.rgb,np.c_[sx,sy],cv2.INTER_CUBIC)
        back=soft(.58,2.0,abs(az))[:,None]
        lower=(1-soft(-9.6,-5.5,y))*(1-hair)
        col=col*(1-lower[:,None])+(nape*back+front*(1-back))*lower[:,None]
    img=np.zeros((SIZE,SIZE,3),np.uint8);img[covered]=np.uint8(np.clip(col,0,255))
    nearest=ndi.distance_transform_edt(~covered,return_distances=False,return_indices=True)
    img=img[tuple(nearest)]
    report={"guide_views":direct,"guide_atlas_support":float(np.mean(confidence>.60)),"annotated_face_surfaces":468,
            "fine_channels":"single-eye native photograph with cubic resampling, separated high-frequency and low-frequency weights",
            "material_source":"Generated photographic multiview appearance, measured personal geometry; v2 photographic fallback only outside supported guide projections"}
    return img,report
