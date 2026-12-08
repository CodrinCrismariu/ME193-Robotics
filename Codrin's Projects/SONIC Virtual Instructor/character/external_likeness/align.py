"""Register the generator mesh to the G1 head using visible 3D landmarks and one uniform scale."""
import itertools
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from character.external_likeness.source import vertex_colors
from character.stylized.clay_fit import fit_cameras
from character.stylized.sculpt import ROOT,robot
sys.path.insert(0,str(ROOT/"character/likeness"))
from flame_surface import raster

FEATURES=np.array([4,5,6,33,133,263,362,159,145,386,374,98,327,61,291,13,14,152,10,70,300,93,323,168])
DIRECTIONS={sign+key:np.eye(3)[i]*s for i,key in enumerate("xyz") for sign,s in (("+",1),("-",-1))}


def donor_landmarks():
    _,_,marks,_,_,_=fit_cameras()
    return {int(k):robot(np.asarray(v)) for k,v in marks.items()}


def matrix_fit(src,dst):
    src,dst=np.asarray(src,float),np.asarray(dst,float)
    keep=np.ones(len(src),bool)
    for _ in range(5):
        x=src[keep];y=dst[keep];cx=x.mean(0);cy=y.mean(0)
        u,s,v=np.linalg.svd((x-cx).T@(y-cy))
        orientation=np.array([1,1,np.sign(np.linalg.det(u@v))])
        rot=u@np.diag(orientation)@v
        scale=np.sum(s*orientation)/np.sum((x-cx)**2)
        translation=cy-scale*cx@rot
        errors=np.linalg.norm(scale*src@rot+translation-dst,axis=1)
        cutoff=max(.005,np.median(errors)*2.4)
        new=errors<=cutoff
        if new.sum()<7 or np.array_equal(keep,new):break
        keep=new
    matrix=np.eye(4);matrix[:3,:3]=(rot*scale).T;matrix[:3,3]=translation
    return matrix,errors,keep


def detector():
    skip="tensorflow" not in sys.modules
    if skip:sys.modules["tensorflow"]=None
    try:
        from mediapipe.tasks.python import BaseOptions,vision
    finally:
        if skip:del sys.modules["tensorflow"]
    opts=vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ROOT/"assets/likeness/models/face.task")),
        num_faces=1,min_face_detection_confidence=.20,min_face_presence_confidence=.24)
    return vision.FaceLandmarker.create_from_options(opts)


def render_projection(parts,camera,size=540):
    verts=np.vstack([p.xyz for p in parts]);faces=[];cols=[];start=0
    for p in parts:
        faces.append(p.faces+start);cols.append(vertex_colors(p));start+=len(p.xyz)
    faces=np.vstack(faces).astype("i4");cols=np.vstack(cols)[:,:3]
    local=verts@camera.T
    lo,hi=np.quantile(local[:,:2],[.002,.998],axis=0)
    scale=(size*.87)/max(hi-lo)
    px=(local[:,:2]-(lo+hi)*.5)*[scale,-scale]+size*.5
    ids,bary,_=raster(px.astype("f4"),faces,local[:,2].astype("f4"),size,size)
    mask=ids>=0;arr=np.full((size,size,3),48,'u1');norm=np.zeros((size,size,3),'u1')
    poly=faces[ids[mask]];w=bary[mask]
    rgb=np.einsum("ni,nij->nj",w,cols[poly]).clip(0,255)
    d1=local[poly[:,1]]-local[poly[:,0]];d2=local[poly[:,2]]-local[poly[:,0]]
    norms=np.cross(d1,d2);norms/=np.maximum(1e-9,np.linalg.norm(norms,axis=1)[:,None])
    norms[norms[:,2]<0]*=-1
    lights=np.clip(norms@np.array([-.37,.56,.74]),0,1)
    gray=(235*(.42+.58*lights))[:,None]
    arr[mask]=rgb.astype("u1")
    norm[:]=48;norm[mask]=np.clip(gray*np.array([1.,.92,.84]),0,255).astype("u1")
    return arr,norm,ids,bary,faces,verts


def auto(parts,target,front,up,output):
    detect=detector();best=None
    import mediapipe as mp
    if front!="auto":
        ups=[DIRECTIONS[up]];fronts=[DIRECTIONS[front]]
    else:
        ups=[DIRECTIONS[up],DIRECTIONS["+z"] if up!="+z" else DIRECTIONS["+y"]]
        fronts=list(DIRECTIONS.values())
    for upv in ups:
        for axis in fronts:
            if abs(axis@upv)>.01:continue
            side=np.cross(upv,axis);cam=np.vstack((side,upv,axis))
            rgb,shade,idx,bary,f,v=render_projection(parts,cam)
            for im in (rgb,shade):
                res=detect.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(im)))
                if not res.face_landmarks:continue
                lm=np.array([[q.x*idx.shape[1],q.y*idx.shape[0]] for q in res.face_landmarks[0]])
                available=[int(k) for k in FEATURES if k in target and k<len(lm)]
                xy=np.rint(lm[available]).astype(int)
                xy=np.clip(xy,0,[idx.shape[1]-1,idx.shape[0]-1])
                valid=idx[xy[:,1],xy[:,0]]>=0
                use=np.array(available)[valid];pixels=xy[valid]
                if len(use)<10:continue
                tri=f[idx[pixels[:,1],pixels[:,0]]];b=bary[pixels[:,1],pixels[:,0]]
                src=np.einsum("ni,nij->nj",b,v[tri]);dest=np.stack([target[i] for i in use])
                M,err,ok=matrix_fit(src,dest)
                eye=np.linalg.norm(lm[33]-lm[263])
                score=np.median(err)+.006*(1-ok.mean())+.001*max(0,.34-eye/max(1,np.ptp(lm[:,0])))
                if best is None or score<best[0]:
                    allxy=np.clip(np.rint(lm).astype(int),0,[idx.shape[1]-1,idx.shape[0]-1])
                    allvalid=idx[allxy[:,1],allxy[:,0]]>=0
                    source_anchors=np.full((len(lm),3),np.nan)
                    q=allxy[allvalid];source_anchors[allvalid]=np.einsum("ni,nij->nj",bary[q[:,1],q[:,0]],v[f[idx[q[:,1],q[:,0]]]])
                    best=(score,M,err,ok,src,dest,im.copy(),lm,source_anchors,cam.copy())
    detect.close()
    if best is None:raise ValueError("Could not find facial landmarks on the external surface. Supply source-space correspondences via --anchors.")
    score,M,err,ok,src,dest,im,lm,allpoints,cam=best
    if np.median(err)>.015:raise ValueError(f"External registration median error {np.median(err)*1000:.1f} mm. Supply source-space correspondences via --anchors.")
    for xy in lm[FEATURES]:cv2.circle(im,np.rint(xy).astype(int),2,(40,225,120),-1)
    cv2.imwrite(str(output/"source-registration.jpg"),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
    return M,dict(method="Landmarks projected onto the external mesh",features=len(err),retained=int(ok.sum()),
                  median_error_mm=float(np.median(err)*1000),p90_error_mm=float(np.percentile(err,90)*1000),
                  view_basis=cam.tolist()),allpoints
