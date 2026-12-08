"""Transfer only wrinkle-scale and broad tonal bands from registered references into clay pigment."""
import json
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.interpolate import RBFInterpolator

from character.stylized.sculpt import ROOT,OUT,smooth

def prepare_sheet(name="maquette"):
    from mediapipe.tasks.python import BaseOptions,vision
    import mediapipe as mp
    from PIL import Image
    sheet=ROOT/"assets/likeness/private/generated-angles"/(name+".png")
    if not sheet.exists(): return
    img=np.array(Image.open(sheet).convert("RGB"))
    rgb=np.ascontiguousarray(img[:,:img.shape[1]//4])
    face=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT/"assets/likeness/models/face.task")),num_faces=1))
    try:
        r=face.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
    finally:face.close()
    if not r.face_landmarks:return
    h,w=rgb.shape[:2]
    points=np.array([[p.x*w,-p.y*h,-p.z*w] for p in r.face_landmarks[0][:468]])
    np.savez_compressed(OUT/(name+"-guide.npz"),img=rgb,points=points)

def sample(image,points,xyz,lm):
    ids=np.array(list(lm))
    v=np.array(list(lm.values()))
    xy=points[ids,:2]
    # Fit an orthographic camera, then compensate the remaining measured landmark offsets.
    s0=np.linalg.norm(xy[ids==33]-xy[ids==263])/np.linalg.norm(v[ids==33]-v[ids==263])
    def proj(x,p):
        return x@Rotation.from_rotvec(p[:3]).as_matrix()[:2].T*np.exp(p[3])+p[4:]
    init=np.r_[np.zeros(3),np.log(s0),(xy-v[:,:2]*s0).mean(0)]
    opt=least_squares(lambda p:(proj(v,p)-xy).ravel(),init,loss="soft_l1",f_scale=2.)
    coords=proj(xyz.reshape(-1,3),opt.x)
    fitted=proj(v,opt.x);span=np.ptp(fitted[:,0])
    # The warp only needs a smooth 2-D correction. Sample it on a grid, not for every texel.
    correction=RBFInterpolator(fitted/span,(xy-fitted)/span,kernel="thin_plate_spline",smoothing=.0015)
    h,w=image.shape[:2]
    gx,gy=np.meshgrid(np.linspace(-.2*w,1.2*w,62),np.linspace(-1.12*h,.12*h,62))
    grid=np.stack([gx,gy],axis=-1)
    warp=(correction(grid.reshape(-1,2)/span)*span).reshape(62,62,2).astype("f4")
    sx=((coords[:,0]+.2*w)/(1.4*w)*61).reshape(xyz.shape[:2]).astype("f4")
    sy=((coords[:,1]+1.12*h)/(1.24*h)*61).reshape(xyz.shape[:2]).astype("f4")
    residual=cv2.remap(warp,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,2)
    coords=(coords+residual).reshape(xyz.shape[:2]+(2,)).astype("f4")
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype("f4")
    # Remove absolute photographic colors, eye whites and original lighting. The remaining form bands
    # provide paint/shadow cues for the orbital bags and nasolabial/forehead folds.
    pix=np.linalg.norm(points[33,:2]-points[263,:2])/110
    blur=lambda sig:cv2.GaussianBlur(gray,(0,0),max(.6,pix*sig))
    relief=np.clip((blur(1)-blur(4))*.83+(blur(3.5)-blur(15))*.77,-32,23)
    broad=blur(13)
    x0,y0=points[4,0],-points[4,1]
    region=np.hypot((np.arange(w)[None]-x0)/(.95*pix*92),(np.arange(h)[:,None]-y0)/(1.4*pix*92))<1
    median=float(np.median(broad[region]))
    chroma=image.astype("f4")-gray[...,None]
    chroma-=np.median(chroma[region],axis=0)
    # Bound the diffuse pigment while preserving real-time lighting and independent optics.
    pigment=relief*1.05+np.clip(broad-median,-52,32)*.47
    layer=pigment[...,None]*np.array([1,.94,.86],dtype="f4")+np.clip(chroma,-20,20)*.6
    def warp_texture(tx):
        return cv2.remap(tx,coords[...,0],-coords[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return warp_texture(relief),warp_texture(layer)

def paint(xyz,lm):
    folder=ROOT/"assets/likeness/private/views"
    photo=np.array(cv2.cvtColor(cv2.imread(str(folder/"interview-17.15.png")),cv2.COLOR_BGR2RGB))
    points=np.load(folder/"interview-17.15.npz")["lm"]
    real,_=sample(photo,points,xyz,lm)
    layers=[]
    for file,weight in (("maquette-guide.npz",.22),("clay-reverse-guide.npz",.78)):
        guide=OUT/file
        if guide.exists():
            g=np.load(guide);_,painted=sample(g["img"],g["points"],xyz,lm)
            layers.append((weight,painted))
    pigment=sum(w*l for w,l in layers)/sum(w for w,_ in layers) if layers else real[...,None]
    light=.49*real[...,None]+.92*pigment
    x,h,z=xyz.transpose(2,0,1)
    face=smooth(.006,.038,z)*smooth(-.089,-.070,h)*(1-smooth(.077,.096,h))
    # Leave actual eye optics, brow hair, lips and the hairline to their own sculpt and materials.
    orbit=1-.98*np.exp(-((abs(x)-.032)/.015)**6-((h-.022)/.0064)**4)
    mouth=1-.92*np.exp(-(x/.027)**6-((h+.045)/.006)**4)
    return light*(face*orbit*mouth)[...,None]
