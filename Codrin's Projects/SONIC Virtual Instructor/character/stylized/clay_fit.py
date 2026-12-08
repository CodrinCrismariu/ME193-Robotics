"""Estimate multiview cameras and fit the clay head to the observed landmarks and outlines."""
from dataclasses import dataclass
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.interpolate import RBFInterpolator
from scipy.spatial.transform import Rotation
from character.stylized.sculpt import OUT,smooth
from character.stylized.clay_views import CANDIDATE
from character.stylized.geometry import unit

ANGLES={"clay-reverse-0":0,"clay-reverse-1":-44,"clay-reverse-2":-87,
        "clay-reverse-3":180,"clay-right-1":45,"clay-right-2":88,"clay-right-3":144,
        "clay-crown-0":0,"clay-crown-1":180}
CTR=np.array([0.,.021,-.034])

@dataclass
class View:
    name:str
    rgb:np.ndarray
    labels:np.ndarray
    points:np.ndarray
    angle:float
    R:np.ndarray=None
    scale:float=1
    shift:np.ndarray=None
    warp:np.ndarray=None

    def project(self,v):
        return (v@self.R[:2].T)*[self.scale,-self.scale]+self.shift

    def corrected(self,v):
        xy=self.project(v)
        if self.warp is None:return xy
        h,w=self.rgb.shape[:2]
        off=sample(self.warp,xy*np.array([63/(w-1),79/(h-1)]))
        # The source landmarks refer to the visible face. The side and back retain their own cameras.
        return xy+off*smooth(-.045,.031,v[:,2])[:,None]

    @property
    def foreground(self):return self.labels>0

def sample(im,xy,interp=cv2.INTER_LINEAR):
    pts=np.asarray(xy,dtype="f4").reshape(-1,2)
    result=[]
    for start in range(0,len(pts),24000):
        chunk=pts[start:start+24000]
        result.append(cv2.remap(np.asarray(im),chunk[:,0].reshape(-1,1),chunk[:,1].reshape(-1,1),interp,borderMode=cv2.BORDER_REPLICATE)[:,0])
    return np.concatenate(result)

def set_camera(c,p):
    c.R=Rotation.from_rotvec(p[:3]).as_matrix();c.scale=np.exp(p[3]);c.shift=p[4:6]

def wfit(c,lm,hull,primary_scale=None):
    h,w=c.rgb.shape[:2]; ids=np.array(list(lm));v=np.stack(list(lm.values()))
    yaw=np.deg2rad(c.angle);pitch=np.deg2rad(42 if c.name.startswith("clay-crown") else 0)
    R=(Rotation.from_euler("x",pitch)*Rotation.from_euler("y",yaw)).as_rotvec()
    sc=primary_scale or np.linalg.norm(c.points[33,:2]-c.points[263,:2])/np.linalg.norm(lm[33]-lm[263])
    front=(abs(c.angle)<70 and len(c.points)>0)
    if front:
        xy=c.points[ids,:2];p0=np.r_[R,np.log(sc),[w*.51,h*.406]]
        def loss(p):
            set_camera(c,p)
            resid=(c.project(v)-xy).ravel()
            return np.r_[resid,(p[0]-R[0])*7,(p[2]-R[2])*7]
        opt=least_squares(loss,p0,loss="soft_l1",f_scale=2.3,max_nfev=180)
        set_camera(c,opt.x)
        return float(np.sqrt(np.mean((c.project(v)-xy)**2)))
    mask=c.foreground
    yy,xx=np.nonzero(mask&(np.indices(mask.shape)[0]<h*.61))
    ymax=int(yy.min());hull=hull[hull[:,1]>-.085]
    center=np.median(xx[(yy>.27*h)&(yy<.49*h)])
    p0=np.r_[R,np.log(sc),[center,h*.406]]
    v4=lm[4]
    if abs(c.angle)<110:
        y,x=np.nonzero(mask&(np.indices(mask.shape)[0]>h*.345)&(np.indices(mask.shape)[0]<h*.49))
        nose=x.min() if c.angle<0 else x.max()
        choose=np.abs(x-nose)<2
        tip=np.array([nose,np.median(y[choose])])
    else:tip=None
    def loss(p):
        set_camera(c,p);q=c.project(hull)
        sx=q[(q[:,1]>.13*h)&(q[:,1]<.58*h),0]
        if not len(sx):sx=q[:,0]
        err=[(q[:,1].min()-ymax)*.90,(sx.min()-xx.min())*.55,(sx.max()-xx.max())*.55,
             (p[3]-np.log(sc))*180,(p[0]-p0[0])*82,(p[1]-p0[1])*57,(p[2]-p0[2])*82]
        if tip is not None:err.extend((c.project(v4[None])[0]-tip)*1.1)
        else:err.extend([(c.shift[0]-center)*.3,(c.shift[1]-h*.406)*.22])
        return err
    opt=least_squares(loss,p0,loss="soft_l1",f_scale=3.,max_nfev=150)
    set_camera(c,opt.x)
    return float(np.sqrt(np.mean(np.square(loss(opt.x)))))

def rough_hair(v):
    d=unit(v-CTR)
    theta=np.arctan2(d[:,0],d[:,2]);front=np.maximum(0,np.cos(theta))
    limit=-.047+.122*front**1.3+.036*np.exp(-((abs(theta)-1.45)/.52)**2)
    return smooth(limit-.012,limit+.011,v[:,1])

def fit_cameras():
    data=np.load(OUT/"identity.npz");v=data["vertices"].astype(float)
    tri=data["tri"];lm=dict(zip(data["ids"],data["points"]))
    views=[]
    for name,ang in ANGLES.items():
        path=CANDIDATE/"views"/(name+".npz")
        if not path.is_file():continue
        q=np.load(path);views.append(View(name,q["rgb"],q["labels"],q["points"],ang))
    if len(views)<4:raise ValueError("Provide frontal, oblique, profile and posterior observations.")
    prior=v.copy();prior_lm=np.stack(list(lm.values()));keys=np.array(list(lm))
    iter_rmse={}
    for step in range(3):
        hull=v+rough_hair(v)[:,None]*unit(v-CTR)*.010
        for i,c in enumerate(views):
            probe=next((q.scale for q in views if q.name=="clay-crown-0"),1) if c.name=="clay-crown-1" else None
            iter_rmse[c.name]=wfit(c,lm,hull,probe or (views[0].scale if i else None))
        delta=[]
        for idx,start in zip(keys,prior_lm):
            A=[];b=[]
            for c in views:
                if abs(c.angle)>71 or not len(c.points) or c.name.startswith("clay-crown"):continue
                weight=1.65 if c is views[0] else 1.
                A.extend(c.R[:2]*weight)
                b.extend((c.points[idx,:2]-c.shift)/[c.scale,-c.scale]*weight)
            A=np.vstack((A,np.eye(3)*.70));b=np.r_[b,start*.70]
            val=np.linalg.lstsq(A,b,rcond=None)[0]-start
            delta.append(np.clip(val,-.010,.010))
        pin=np.array([[x,y,z] for x in (-.09,0,.09) for y in (-.15,.135) for z in (-.13,-.012)])
        warp=RBFInterpolator(np.vstack((prior_lm,pin)),np.vstack((delta,np.zeros_like(pin))),
                             smoothing=.00003,kernel="thin_plate_spline")
        v=prior+warp(prior)*.87
        lm=dict(zip(keys,prior_lm+warp(prior_lm)*.87))
    for c in views:
        if not c.points.size or abs(c.angle)>71:continue
        h,w=c.rgb.shape[:2];known=c.project(np.stack(list(lm.values())))
        errors=c.points[keys,:2]-known
        # Add a few fixed image-space anchors outside the face; lock the temporal and mouth correspondences.
        edge=np.array([[0,0],[0,h],[w,0],[w,h],[w*.5,h*.02],[w*.5,h*.88]])
        warp=RBFInterpolator(np.vstack((known,edge))/w,np.vstack((errors,np.zeros_like(edge))),
                             smoothing=.00004,kernel="thin_plate_spline")
        xx,yy=np.meshgrid(np.linspace(0,w-1,64),np.linspace(0,h-1,80))
        c.warp=(warp(np.c_[xx.ravel(),yy.ravel()]/w).reshape(80,64,2)).astype("f4")
    # Both lateral drawings expose the outer ear. Its position and helical width differ from the prior.
    x,y,z=v.copy().T
    temporal=smooth(.053,.071,abs(x))*np.exp(-((z+.053)/.036)**4-((y+.009)/.042)**4)
    v[:,0]+=np.sign(x)*.0041*temporal
    v[:,1]-=.0065*temporal
    v[:,2]+=((z+.050)*.22-.010)*temporal
    return v,tri,lm,[data["eye0"],data["eye1"]],views,iter_rmse
