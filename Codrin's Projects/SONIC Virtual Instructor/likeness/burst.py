"""Register a short burst around the photographed neutral expression on a 2x grid."""
from pathlib import Path
import json
import hashlib
import cv2
import numpy as np
from numba import njit
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/"assets/likeness/private/detail"

@njit(cache=True)
def splat(res,weights,xy,color,gate):
    h,w=gate.shape
    for j in range(h):
        for i in range(w):
            g=gate[j,i]
            if g<.011:continue
            x=2*(xy[j,i,0]+.5)-.5;y=2*(xy[j,i,1]+.5)-.5
            u=int(np.floor(x));v=int(np.floor(y));a=x-u;b=y-v
            if u<0 or v<0 or u+1>=2*w or v+1>=2*h:continue
            for dy in range(2):
                for dx in range(2):
                    k=g*((1-b) if dy==0 else b)*((1-a) if dx==0 else a)
                    weights[v+dy,u+dx]+=k
                    for c in range(3):res[v+dy,u+dx,c]+=k*color[j,i,c]

def fused_detail(cam):
    CACHE.mkdir(exist_ok=True,parents=True);name=cam.name+"-burst-"+hashlib.sha256(cam.rgb.tobytes()).hexdigest()[:12]
    old=CACHE/(name+".png")
    if old.exists():return cv2.cvtColor(cv2.imread(str(old)),cv2.COLOR_BGR2RGB)
    base=cam.rgb;h,w=base.shape[:2]
    refgray=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY)
    hi=cv2.resize(base.astype("f4"),(2*w,2*h),interpolation=cv2.INTER_LANCZOS4)
    config=ROOT/"assets/likeness/private/views/input.json"
    movie=ROOT/"assets/voice/private/source.mp4"
    if config.is_file():movie=Path(json.loads(config.read_text(encoding="utf-8"))["interview_file"])
    frames=cv2.VideoCapture(str(movie))
    if not frames.isOpened():return hi
    fps=frames.get(cv2.CAP_PROP_FPS);t=float(cam.name.split("-")[1])
    center=round(fps*t);frames.set(cv2.CAP_PROP_POS_FRAMES,max(0,center-6))
    Y,X=np.indices((h,w),dtype="f4");grid=np.stack((X,Y),axis=2)
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    aligned=[]
    for n in range(13):
        ok,im=frames.read()
        if not ok:break
        fh,fw=im.shape[:2]
        src=cv2.cvtColor(im[:round(fh*.62),round(fw*.18):round(fw*.81)],cv2.COLOR_BGR2RGB)
        gray=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY)
        xy=grid+dis.calc(gray,refgray,None)
        mapped=cv2.remap(base,xy,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        err=np.mean(abs(mapped.astype("f4")-src),axis=2)
        reverse=dis.calc(refgray,gray,None)
        fb=xy+cv2.remap(reverse,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)-grid
        trust=np.exp(-(.70*err+ .30*cv2.GaussianBlur(err,(0,0),1.4))**2/40.-np.sum(fb**2,axis=2)/.55)
        aligned.append((xy,src.astype("f4"),trust.astype("f4")))
    frames.release()
    # Multi-frame back projection keeps the neutral exposure where expressions disagree.
    for k in range(4):
        acc=np.zeros_like(hi);denom=np.zeros(hi.shape[:2],dtype="f4")
        proxy=cv2.GaussianBlur(hi,(0,0),.68)
        for xy,src,trust in aligned:
            hi_xy=2*(xy+.5)-.5
            observed=cv2.remap(proxy,hi_xy,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
            splat(acc,denom,xy,np.clip(src-observed,-11,11),trust)
        hi+=.80*acc/np.maximum(.65,denom[:,:,None])
    # Volumetric illumination is kept from the source; boost just measured detail.
    hi+=.47*(hi-cv2.GaussianBlur(hi,(0,0),1.7))
    hi=np.uint8(np.clip(hi,0,255))
    cv2.imwrite(str(old),cv2.cvtColor(hi,cv2.COLOR_RGB2BGR))
    (CACHE/(name+".json")).write_text(json.dumps(dict(time=t,fps=fps,frames=len(aligned),scale=2,method="forward/backward checked dense optical flow and robust iterative back-projection"),indent=2))
    return hi
