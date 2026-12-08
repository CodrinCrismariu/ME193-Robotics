"""Fit one FLAME-Open identity to cameras with independent expressions and jaw poses."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
from fit import BASE, VIEWS, View, fit, read_obj, similarity

MODELS=BASE/"models"
ORAL_REF="interview-14.49"
DIMS=(5023,60,50,9976,105)
DATA_HASH="bd54372750ae5aa312ac63134de9f03eacfa8a6da09cea92d376bb0c66127361"
UV_HASH="dd5bfbce75adb99b1963f43bca7ec3557bd4a7321f8fc515f4100599e80d99f2"


class Flame:
    def __init__(self,anchors):
        raw=(MODELS/"flame-open-basis.bin").read_bytes()
        if hashlib.sha256(raw).hexdigest()!=DATA_HASH:
            raise ValueError("Fetch the documented FLAME 2023 Open compact asset.")
        cursor=0
        def read(typ,shape):
            nonlocal cursor
            n=int(np.prod(shape))
            arr=np.frombuffer(raw,dtype=typ,count=n,offset=cursor).reshape(shape)
            cursor+=arr.nbytes
            return arr
        n,si,ei,nf,nl=DIMS
        v=read("<f4",(n,3))
        sh=read("<f4",(n,3,si))
        ex=read("<f4",(n,3,ei))
        self.f=read("<i4",(nf,3))
        groups=self.f[read("<i4",(nl,))]
        weights=read("<f4",(nl,3))
        self.mp=read("<i4",(nl,))
        self.jreg=read("<f4",(n,))
        self.jw=read("<f4",(n,))
        self.groups,self.weights=groups,weights
        # The original units are meters. Preserve those proportions in the existing camera frame.
        r,s,t=similarity(self.embed(v),anchors[self.mp])
        self.v=v@r*s+t
        self.detail=np.zeros_like(self.v)
        self.shape=np.einsum("vka,kj->vja",sh,r)*s
        self.expression=np.einsum("vka,kj->vja",ex,r)*s
        self.jaxis=r[0]
        self.L=self.embed(self.v)
        self.S=self.embed(self.shape)
        self.E=self.embed(self.expression)
        self.W=self.embed(self.jw)
        self.pivot=self.jreg@self.v
        self.blend=np.zeros(si)
        uv_obj=MODELS/"flame-uv.obj"
        s=uv_obj.read_bytes()
        if hashlib.sha256(s).hexdigest()!=UV_HASH:raise ValueError("Unverified FLAME UV coordinates")
        self.uv=[];self.fuv=[]
        for line in s.decode().splitlines():
            tokens=line.split()
            if not tokens:continue
            if tokens[0]=="vt":self.uv.append(list(map(float,tokens[1:3])))
            if tokens[0]=="f":self.fuv.append([int(x.split("/")[1])-1 for x in tokens[1:]])
        self.uv=np.array(self.uv);self.fuv=np.array(self.fuv)
        self.anchors=anchors

    def embed(self,v):
        return np.einsum("nl,nl...->n...",self.weights,v[self.groups])

    def open(self,vertices,weights,jaw):
        return vertices+(Rotation.from_rotvec(self.jaxis*jaw).apply(vertices-self.pivot)+self.pivot-vertices)*weights[...,None]

    def local(self,view=None):
        v=self.v+self.shape@self.blend+self.detail
        if view is not None:
            v=v+self.expression[:,:,:len(view.expr)]@view.expr
            v=self.open(v,self.jw,view.jaw)
        return v


class Camera(View):
    def __init__(self,stats):
        super().__init__(stats)
        self.expr=np.zeros(32);self.jaw=0.
        self.interocular=np.linalg.norm(self.points[33,:2]-self.points[263,:2])
    def register(self,flame,points):
        obs=self.points[flame.mp]
        r,s,t=similarity(points,obs)
        def residual(params):
            rr=Rotation.from_rotvec(params[:3]).as_matrix()
            return ((points@rr[:2].T)*np.exp(params[3])+params[4:6]-obs[:,:2]).ravel()
        result=least_squares(residual,[*Rotation.from_matrix(r.T).as_rotvec(),np.log(s),*t[:2]],
                             loss="soft_l1",f_scale=max(1,self.interocular*.012),max_nfev=30)
        p=result.x;self.cam=Rotation.from_rotvec(p[:3]).as_matrix()
        self.scale=np.exp(p[3]);self.shift=p[4:6]

    def deviations(self,flame,base):
        m=flame.open(base+flame.E[:,:,:len(self.expr)]@self.expr,flame.W,self.jaw)
        self.register(flame,m)
        target=(self.points[flame.mp,:2]-self.shift)/self.scale
        expr=np.einsum("jcd,kc->jkd",flame.E[:,:,:len(self.expr)],self.cam[:2])
        jaw=(flame.open(m,flame.W,.01)-m)/.01@self.cam[:2].T
        design=np.concatenate([expr,jaw[...,None]],axis=2)
        matrix=design.reshape(-1,design.shape[2])
        loss=(target-flame.open(base,flame.W,0.)@self.cam[:2].T).reshape(-1)
        normal=matrix.T@matrix+np.diag([.18]*len(self.expr)+[.7])
        sol=np.linalg.solve(normal,matrix.T@loss)
        self.expr=sol[:-1].clip(-2.8,2.8);self.jaw=float(sol[-1].clip(-.025,.46))
        return flame.open(base+flame.E[:,:,:len(self.expr)]@self.expr,flame.W,self.jaw)


def calculate():
    anchors,_,oldviews,primary,_=fit()
    model=Flame(anchors)
    meta=json.loads((VIEWS/"views.json").read_text(encoding="utf-8"))
    names={v.name for v in oldviews}|{"stagewide","manifold"}
    cams=[Camera(x) for x in meta if x["name"] in names]
    with threadpool_limits(2):
        for iteration in range(12):
            base=model.L+model.S@model.blend
            lhs=np.eye(len(model.blend))*.16;rhs=np.zeros(len(model.blend))
            for cam in cams:
                local=cam.deviations(model,base)
                target=(cam.points[model.mp,:2]-cam.shift)/cam.scale
                residual=target-local@cam.cam[:2].T
                robust=np.minimum(1,.24/(np.linalg.norm(residual,axis=1)+.025))
                influence=1. if cam.name.startswith("interview") else 3.4
                if cam.name==primary:influence=3.
                if cam.name in ("conversation","manifold"):influence=1.55
                w=np.repeat(robust*influence,2)
                design=np.einsum("jcd,kc->jkd",model.S,cam.cam[:2]).reshape(-1,len(model.blend))
                m=design.T*w
                lhs+=m@design
                rhs+=m@(residual.ravel()+design@model.blend)
            proposal=np.linalg.solve(lhs,rhs).clip(-3,3)
            model.blend=.25*model.blend+.75*proposal
        reference=next(c for c in cams if c.name==primary)
        # Recover personal detail that sits outside the low-rank identity basis.
        # The dense, multi-camera points already give a strong fit around the mouth and eyes.
        # Apply a local surface correction while preserving scan anatomy outside the face.
        refv=model.local(reference)
        lm=model.embed(refv)
        residual=anchors[model.mp]-lm
        magnitude=np.linalg.norm(residual,axis=1,keepdims=True)
        residual*=np.minimum(1.,.62/np.maximum(.001,magnitude))
        warp=RBFInterpolator(lm,residual,kernel="thin_plate_spline",smoothing=.065,degree=1)
        distance=cKDTree(lm).query(refv)[0]
        model.detail=.90*warp(refv)*np.exp(-(distance/3.7)**2)[:,None]
        model.L+=model.embed(model.detail)
        neutral=model.L+model.S@model.blend
        reference.deviations(model,neutral)
        refv=model.local(reference)
        measured=model.embed(refv)
        # Resolve the small residual from expression/jaw updates in the selected neutral pose.
        gap=anchors[model.mp]-measured
        gap*=np.minimum(1.,.29/np.maximum(.001,np.linalg.norm(gap,axis=1,keepdims=True)))
        adjustment=RBFInterpolator(measured,gap,kernel="thin_plate_spline",smoothing=.045)(refv)
        addition=.78*adjustment*np.exp(-(cKDTree(measured).query(refv)[0]/3.3)**2)[:,None]
        model.detail+=addition
        model.L+=model.embed(addition)
        neutral=model.L+model.S@model.blend
        report={}
        for cam in cams:
            if cam is reference:
                local=model.embed(model.local(cam))
                cam.register(model,local)
            else:
                local=cam.deviations(model,neutral)
            d=np.linalg.norm(cam.project(local)-cam.points[model.mp,:2],axis=1)/cam.interocular
            report[cam.name]={"yaw_deg":float(np.rad2deg(np.arctan2(cam.cam[2,0],cam.cam[2,2]))),"median_landmark_error_eye_width":float(np.median(d))}
        holdout={}
        for x in meta:
            if x["name"] in names or x["name"]==ORAL_REF:continue
            c=Camera(x)
            for _ in range(3):points=c.deviations(model,neutral)
            errors=np.linalg.norm(c.project(points)-c.points[model.mp,:2],axis=1)/c.interocular
            holdout[c.name]=float(np.median(errors))
    return model,cams,reference,dict(fit=report,holdout=holdout,coeff_norm=float(np.linalg.norm(model.blend)))


if __name__=="__main__":
    model,cams,ref,report=calculate()
    print("FLAME",model.local().min(0),model.local().max(0),model.pivot,model.jaxis,ref.name)
    print(report["fit"]);print("winter",report["holdout"].get("winter"),"median",np.median(list(report["holdout"].values())))
