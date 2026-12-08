"""Fit a shared three-dimensional facial surface to the independent views."""
from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"assets/likeness"
VIEWS=BASE/"private/views"


def read_obj(path, group=None):
    vertices,faces=[],[]
    active=None
    for line in path.read_text(encoding="utf-8").splitlines():
        v=line.split()
        if not v: continue
        if v[0]=="v": vertices.append(list(map(float,v[1:4])))
        elif v[0]=="g": active=v[1]
        elif v[0]=="f" and (group is None or group==active):
            ids=[int(s.split("/")[0])-1 for s in v[1:]]
            faces.extend((ids[0],ids[i],ids[i+1]) for i in range(1,len(ids)-1))
    return np.array(vertices),np.array(faces)


def similarity(source,target):
    x,y=source-source.mean(0),target-target.mean(0)
    u,s,v=np.linalg.svd(x.T@y)
    sign=np.sign(np.linalg.det(u@v))
    r=u@np.diag([1,1,sign])@v
    scale=np.sum(s*[1,1,sign])/np.sum(x*x)
    return r,scale,target.mean(0)-source.mean(0)@r*scale


class View:
    def __init__(self,data):
        self.name=data["name"]
        self.stats=data
        with np.load(VIEWS/(self.name+".npz")) as arr:
            self.points=arr["lm"]
            self.labels=arr["labels"]
        self.rgb=cv2.cvtColor(cv2.imread(str(VIEWS/(self.name+".png"))),cv2.COLOR_BGR2RGB)
        self.camera=None

    def register(self,model,indices):
        m=model[indices]
        obs=self.points[indices]
        r,s,t=similarity(m,obs)
        rot=Rotation.from_matrix(r.T).as_rotvec()
        def residual(v):
            rr=Rotation.from_rotvec(v[:3]).as_matrix()
            xy=(m@rr[:2].T)*np.exp(v[3])+v[4:6]
            return (xy-obs[:,:2]).ravel()
        result=least_squares(residual,[*rot,np.log(s),*t[:2]],loss="soft_l1",f_scale=1.8,max_nfev=26)
        v=result.x
        self.cam=Rotation.from_rotvec(v[:3]).as_matrix()
        self.scale=np.exp(v[3]);self.shift=v[4:6]
        self.depth_offset=np.median(self.points[:,2]-model@self.cam[2]*self.scale)
        return np.c_[self.project(model),model@self.cam[2]*self.scale+self.depth_offset]

    def project(self,xyz):
        return (xyz@self.cam[:2].T)*self.scale+self.shift


def fit():
    template,tri=read_obj(BASE/"models/template.obj")
    meta=json.loads((VIEWS/"views.json").read_text(encoding="utf-8"))
    interview=[x for x in meta if x["name"].startswith("interview")]
    candidates=[x for x in interview if x["lip_gap"]<.012 and x["eye_opening"]>.065]
    primary=max(candidates or interview,key=lambda x:x["sharpness"])["name"]
    chosen={x["name"] for x in sorted([x for x in interview if x["eye_opening"]>.06],key=lambda x:x["lip_gap"])[:14]}
    chosen.update(["lecture","profile","conversation",primary])
    views=[View(x) for x in meta if x["name"] in chosen]
    # Exclude mobile expression regions from head-pose estimation.
    stable=np.flatnonzero((template[:,1]>-2.5)&(template[:,1]<7)&(np.abs(template[:,0])<6.9))
    model=template.copy()
    for _ in range(5):
        for view in views: view.register(model,stable)
        total=[]
        for view in views:
            # Z is a monocular prior. Angled, independent 2D measurements carry most depth information.
            aligned=(np.column_stack(((view.points[:,:2]-view.shift)/view.scale,(view.points[:,2]-view.depth_offset)/view.scale)))@view.cam
            total.append(aligned)
        prior=.75*np.median(total,axis=0)+.25*template
        normal=np.zeros((len(template),3,3));rhs=np.zeros((len(template),3))
        for view in views:
            pred=view.project(model)
            err=np.linalg.norm(pred-view.points[:,:2],axis=1)/view.scale
            weight=np.minimum(1,1.3/(err+1e-3))
            if view.name in ("lecture","conversation","profile"):
                weight*=3
                # Open-mouthed reference portraits contribute nose, forehead, ears and cheeks.
                weight[template[:,1]<-2.4]*=.10
            if view.name==primary: weight*=5
            p=view.cam[:2]
            normal+=weight[:,None,None]*(p.T@p)
            rhs+=weight[:,None]*((view.points[:,:2]-view.shift)/view.scale@p)
        ridge=6.
        new=np.linalg.solve(normal+ridge*np.eye(3)[None],(rhs+ridge*prior)[...,None])[...,0]
        # Keep the coordinate frame and physical head scale stable between rebuilds.
        rot,s,t=similarity(new[stable],template[stable]);model=new@rot*s+t
    for view in views:view.register(model,stable)
    qa={}
    for view in views:
        relative=np.linalg.norm(view.project(model)-view.points[:,:2],axis=1)/np.linalg.norm(view.points[33,:2]-view.points[263,:2])
        qa[view.name]={"yaw_deg":round(float(np.rad2deg(np.arctan2(view.cam[2,0],view.cam[2,2]))),2),"median_reprojection_interocular":round(float(np.median(relative)),4)}
    heldout=[]
    for data in interview:
        if data["name"] in chosen:continue
        view=View(data);view.register(model,stable)
        heldout.append(np.median(np.linalg.norm(view.project(model)-view.points[:,:2],axis=1))/np.linalg.norm(view.points[33,:2]-view.points[263,:2]))
    report={"primary_texture":primary,"fit_views":qa,"held_out_interview_frames":len(heldout),"held_out_median_reprojection_interocular":float(np.median(heldout))}
    return model,tri,views,primary,report
