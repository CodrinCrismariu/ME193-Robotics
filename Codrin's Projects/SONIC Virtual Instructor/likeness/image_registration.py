"""Calibrate the generated photographic cameras against the measured neutral FLAME surface."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator,LinearNDInterpolator
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh
from fit import BASE
from build import soft,project,sample
from flame_surface import raster

GUIDES=BASE/"private/image-guides"
STABLE=np.array([4,5,6,33,46,52,53,55,63,65,66,70,93,105,107,127,133,159,160,161,168,193,195,197,226,263,276,282,283,285,293,295,296,300,323,334,336,356,362,386,387,388,417,446])

def dense_anchors(model,primary,mesh):
    v=model.local(primary);f=model.f
    orig=model.anchors
    tri=v[f];tree=cKDTree(tri.mean(1))
    near=tree.query(orig,k=32)[1]
    tj=tri[near].reshape(-1,3,3)
    xyz=np.repeat(orig,near.shape[1],axis=0)
    closest=trimesh.triangles.closest_point(tj,xyz).reshape(len(orig),-1,3)
    pick=np.argmin(np.sum((closest-orig[:,None,:])**2,axis=2),axis=1)
    ix=np.arange(len(orig));p=closest[ix,pick].copy()
    tri_indices=near[ix,pick].copy()
    p[model.mp]=model.embed(v)
    normals=trimesh.Trimesh(v,f,process=False).face_normals[tri_indices].copy()
    # Iris centers/contours project through the eye opening. Their measurements
    # are used to align photographic glints only on the visible corneal surfaces.
    eyes=[]
    for outside,inside,upper,below in [(33,133,159,145),(263,362,386,374)]:
        center=(p[outside]+p[inside])*.5
        center[1]=(p[upper,1]+p[below,1])*.5
        center[2]=max(p[upper,2],p[below,2])+.06
        radius=np.linalg.norm(p[outside]-p[inside])*.17
        eyes.extend([center,center+[radius,0,0],center+[0,radius,0],center+[-radius,0,0],center+[0,-radius,0]])
    return np.vstack((p,eyes)),np.vstack((normals,np.tile([0,0,1],(10,1))))


def axes(yaw,pitch,roll):
    return (Rotation.from_euler("z",roll)*Rotation.from_euler("x",pitch)*Rotation.from_euler("y",-yaw)).as_matrix()


class Guide:
    def __init__(self,meta):
        self.name=meta["name"];self.nom=np.deg2rad(meta["nominal_yaw"])
        self.holdout=meta["holdout"]
        self.rgb=cv2.cvtColor(cv2.imread(str(GUIDES/(self.name+".png"))),cv2.COLOR_BGR2RGB)
        inp=np.load(GUIDES/(self.name+".npz"))
        self.labels=inp["labels"];self.points=inp["points"]
        self.h,self.w=self.labels.shape
        self.screen_warp=None
        self.hair_warp=None

    def project(self,point):
        return point@self.cam[:2].T*self.scale+self.shift

    def set_params(self,x):
        self.angles=x[:3];self.cam=axes(*self.angles);self.scale=np.exp(x[3]);self.shift=np.array([x[4],-x[5]])

    def raw(self,v):
        return project(self,v)

    def fit(self,lm,normal,surf):
        ear_pixels={"guide-left90":[(312,314),(300,362)],"guide-right90":[(234,307),(252,362)],"guide-left45":[(394,317),(381,381)],"guide-right45":[(148,310),(167,367)]}
        ear_xyz=None
        if self.name in ear_pixels:
            ids=(surf["ear"]>.86)&(surf["pos"][:,0]*np.sign(self.nom)>0)
            verts=surf["pos"][ids]
            middle=verts[(verts[:,1]>np.quantile(verts[:,1],.40))&(verts[:,1]<np.quantile(verts[:,1],.60))]
            bottom=verts[verts[:,1]<np.quantile(verts[:,1],.035)]
            ear_xyz=np.vstack((np.median(middle,axis=0),np.median(bottom,axis=0)))
            ear_2d=np.asarray(ear_pixels[self.name])

        ref=self.points[:,:2]
        # A weak-perspective camera is appropriate for these portrait-length views.
        self.set_params(np.array([self.nom,0,0,np.log(self.h/30),self.w*.5,self.h*.38]))
        if len(ref):
            target=self.points[:468,:2]
            weak=(target[152,1]-target[168,1])/max(3,lm[168,1]-lm[152,1])
            target_mid=target[4]
            z0=np.r_[self.nom,0,0,np.log(np.clip(weak,10,55)),0,0]
            self.set_params(z0);sft=target_mid-self.raw(lm[4]);z0[4:]=sft
            R0=axes(self.nom,0,0)
            obs=soft(-.35,.40,normal[:468]@R0[2])
            # Silhouette landmarks of the far face slide along the cheek at profile.
            stable=np.full(468,.22);stable[STABLE]=1.
            ids=np.flatnonzero(obs*stable>.12)
            if abs(self.nom)>1.37:ids=ids[lm[ids,0]*np.sign(self.nom)>-.32]
            w=np.sqrt(obs[ids]*stable[ids])
            def error(z):
                self.set_params(z)
                d=(self.raw(lm[ids])-target[ids])*w[:,None]
                ear_residual=[] if ear_xyz is None else (1.9*(self.raw(ear_xyz)-ear_2d)).ravel()
                return np.r_[d.ravel(),ear_residual,(z[0]-self.nom)*24,z[1]*8,z[2]*8]
            lo=np.r_[self.nom-np.deg2rad(26),-.7,-.37,np.log(8),-self.w,-self.h]
            hi=np.r_[self.nom+np.deg2rad(26), .7, .37,np.log(65), 2*self.w,2*self.h]
            if abs(self.nom)>1.37:
                if self.nom<0:hi[0]=np.deg2rad(-78)
                else:lo[0]=np.deg2rad(78)
            res=least_squares(error,z0,bounds=(lo,hi),x_scale="jac",loss="soft_l1",f_scale=2.1,max_nfev=110)
            self.set_params(res.x)
        else:
            # A rear exposure has a strong crown/nape silhouette and no detected face.
            hair=surf["hair"]>.73
            xy=self.raw(surf["pos"][hair])
            yy,xx=np.where(self.labels==1)
            observed=np.column_stack((xx,yy))
            a,b=np.quantile(xy,[.003,.997],axis=0)
            c,d=np.quantile(observed,[.002,.998],axis=0)
            ratio=np.sqrt(np.prod((d-c)/(b-a)))
            z=np.r_[self.nom,0,0,np.log(self.scale*ratio),0,0]
            self.set_params(z)
            bbox=np.quantile(self.raw(surf["pos"][hair]),[.003,.997],axis=0)
            z[4:]=(c+d)/2-bbox.mean(0);self.set_params(z)
        if not len(ref):return
        raw=self.raw(lm)
        # Fit the nonlinear residual in the image plane. Conditioning on visibility
        # prevents unobserved landmarks on the far side of a profile crossing the nose.
        visible=normal[:468]@self.cam[2]
        keep=visible>-.08
        if abs(self.angles[0])>1.03:
            keep&=lm[:468,0]*np.sign(self.angles[0])>-.9
        # Fit facial skin and eyelids separately from the pupil. Dense contour
        # landmarks control the lids; each cornea preserves the photographed iris.
        ip=raw[:468][keep];op=ref[:468][keep]
        if ear_xyz is not None:
            ip=np.vstack((ip,self.raw(ear_xyz)));op=np.vstack((op,ear_2d))
        outer=np.array([[0,0],[self.w/2,0],[self.w,0],[0,self.h*.48],[self.w,self.h*.48],
                         [0,self.h],[self.w/2,self.h],[self.w,self.h]])
        self.screen_warp=RBFInterpolator(np.vstack((ip,outer)),np.vstack((op-ip,np.zeros_like(outer))),
                                          kernel="thin_plate_spline",smoothing=2.7,neighbors=min(46,len(ip)))
        self.residual=float(np.median(np.linalg.norm(raw[:468][keep]-ref[:468][keep],axis=1)))

    def calibrate_hair(self,surf):
        xy=self.raw(surf["pos"]);side=(surf["hair"]>.55)
        tri=surf["f"];hf=tri[surf["hair"][tri].mean(1)>.55]
        visible,barys,_=raster(xy.astype("f4"),tri,(surf["pos"]@self.cam[2]).astype("f4"),self.w,self.h)
        good=visible>=0
        rendered=np.zeros((self.h,self.w),np.uint8)
        rendered[good]=np.uint8(np.sum(barys[good]*surf["hair"][tri[visible[good]]],axis=1)>.52)
        ref=np.uint8(self.labels==1)
        # Match actual hair outline on scanlines. The face has its own dense registration.
        sx=[];target=[];h=self.h
        rys=np.where(rendered.any(1))[0];tys=np.where(ref.any(1))[0]
        if len(rys)<8 or len(tys)<8:return
        lo,hi=np.quantile(rys,[.02,.975]);tlo,thi=np.quantile(tys,[.02,.975])
        for y in np.linspace(lo+3,hi-3,22):
            ty=tlo+(y-lo)*(thi-tlo)/(hi-lo)
            xx=np.where(rendered[int(y)])[0];tx=np.where(ref[int(ty)])[0]
            if len(xx)<7 or len(tx)<7:continue
            for frac in (0.,.22,.50,.78,1.):
                px=np.quantile(xx,frac);qx=np.quantile(tx,frac)
                sx.append((px,y));target.append((qx-px,ty-y))
        if len(sx)>15:
            self.hair_warp=RBFInterpolator(np.asarray(sx),np.array(target),kernel="thin_plate_spline",smoothing=18,neighbors=30)

    def corrected(self,vertices,hair=None):
        source=self.raw(vertices)
        affine=self.screen_warp(source) if self.screen_warp else np.zeros_like(source)
        # Outside measured facial skin, bound source extrapolation to a short distance.
        affine=np.clip(affine,-25,25)
        if hair is None:return source+affine
        flow=self.hair_warp(source) if self.hair_warp else affine
        flow=np.clip(flow,-52,52)
        ratio=soft(.16,.78,hair)[:,None]
        return source+(1-ratio)*affine+ratio*flow


def cameras(model,primary,surf,include_holdout=True):
    lm,normals=dense_anchors(model,primary,surf)
    metadata=[json.loads(p.read_text()) for p in sorted(GUIDES.glob("*.json"))]
    views=[Guide(m) for m in metadata if include_holdout or not m["holdout"]]
    for cam in views:
        cam.fit(lm,normals,surf);cam.calibrate_hair(surf)
    return views,lm
