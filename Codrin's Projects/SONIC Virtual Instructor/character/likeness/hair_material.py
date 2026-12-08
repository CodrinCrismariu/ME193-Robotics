"""Sample real visible locks for unseen scalp and optionally apply a posterior hair study."""
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from build import sample,soft

GUIDE=Path(__file__).resolve().parents[2]/"assets/likeness/private/generated-angles"
def photographic_strip(cameras,primary):
    rng=np.random.default_rng(919)
    bank=[];size=29;half=size//2
    Y,X=np.mgrid[-half:half+1,-half:half+1].astype("f4")
    samples=[]
    for cam in cameras:
        if cam.name in ("profile","conversation","manifold"):continue
        mask=cam.labels==1
        values=cam.rgb[mask]
        if not len(values):continue
        samples.append(np.median(values,axis=0))
        d=cv2.distanceTransform(np.uint8(mask),cv2.DIST_L2,5)
        eig=cv2.cornerEigenValsAndVecs(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2GRAY).astype("f4"),7,3)
        select=(d>half*.97)&((eig[:,:,0]-eig[:,:,1])/(eig[:,:,0]+1.e-3)>.52)
        cy,cx=np.where(select)
        if not len(cx):continue
        for k in rng.choice(len(cx),min(len(cx),110),replace=False):
            x,y=cx[k],cy[k]
            dx,dy=eig[y,x,4:6]
            if dy<0:dx,dy=-dx,-dy
            patch=cv2.remap(cam.rgb,x+dy*X+dx*Y,y-dx*X+dy*Y,cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            bank.append(patch.astype("f4"))
    if not bank:raise ValueError("No segmented hair patches in registered references")
    bank=np.stack(bank)
    target=np.median(samples,axis=0)
    # Maintain low-frequency variation within each lock while bringing exposures together.
    means=np.mean(bank,axis=(1,2),keepdims=True)
    bank=np.clip((bank-means)*1.1+.29*means+.71*target,0,255)
    H,W=369,693
    tile=np.zeros((H+size,W+size,3),np.float32);weight=np.zeros(tile.shape[:2],"f4")
    wind=.04+.96*np.outer(np.hanning(size),np.hanning(size)).astype("f4")
    for y in range(0,H,17):
        for x in range(0,W,17):
            old=tile[y:y+size,x:x+size]/np.maximum(.001,weight[y:y+size,x:x+size,None])
            use=weight[y:y+size,x:x+size]>.22
            ids=rng.choice(len(bank),min(13,len(bank)),replace=False)
            if np.any(use):
                loss=np.mean((bank[ids][:,use]-old[use])**2,axis=(1,2))
                patch=bank[ids[np.argmin(loss)]]
            else:patch=bank[ids[0]]
            tile[y:y+size,x:x+size]+=patch*wind[:,:,None]
            weight[y:y+size,x:x+size]+=wind
    return tile[12:H-12,12:W-12]/np.maximum(.001,weight[12:H-12,12:W-12,None])

def hair_color(xyz,normal,hair,cameras,primary):
    x,y,z=xyz.T
    angle=np.arctan2(x,z+4.9);aa=np.abs(angle)
    strip=photographic_strip(cameras,primary)
    sx=np.mod((angle+.09*np.sin(.28*y+angle))*(strip.shape[1]-1)/(2*np.pi)+strip.shape[1]/2+.32*y,strip.shape[1]-1)
    sy=np.mod((14.8-y)*13.+7*np.sin(angle*2),strip.shape[0]-1)
    sampled=sample(strip,np.c_[sx,sy],cv2.INTER_CUBIC)
    if not (GUIDE/"rear-guide.npz").is_file():return sampled
    rgb=cv2.cvtColor(cv2.imread(str(GUIDE/"rear-guide.png")),cv2.COLOR_BGR2RGB)
    mask=np.load(GUIDE/"rear-guide.npz")["labels"]==1
    Y,X=np.where(mask);h,w=mask.shape
    # Orthographic rear three-quarter projection. Fit only its hair bounding box,
    # isolating this synthetic guide from the fitted face, ears and real profile.
    yaw=np.deg2rad(-140);elev=np.deg2rad(5)
    ax=-abs(x);u=np.cos(yaw)*ax-np.sin(yaw)*z
    d=np.sin(yaw)*ax+np.cos(yaw)*z;v=-np.cos(elev)*y+np.sin(elev)*d
    view=(hair>.65)&((-abs(normal[:,0])*np.sin(yaw)+normal[:,2]*np.cos(yaw))>.16)
    lu,hu=np.quantile(u[view],[.003,.997]);lv,hv=np.quantile(v[view],[.002,.996])
    px=(u-lu)/(hu-lu)*(X.max()-X.min())+X.min()
    py=(v-lv)/(hv-lv)*(Y.max()-Y.min())+Y.min()
    # Subtle asymmetry avoids a reflected seam at the back of the head.
    px+=soft(-1,4,x)*3.8*np.sin(y*.38);py+=soft(-1,4,x)*2.7*np.cos(y*.42)
    xy=np.c_[px,py]
    near=ndi.distance_transform_edt(~mask,return_distances=False,return_indices=True)
    col=sample(rgb[tuple(near)],xy,cv2.INTER_CUBIC)
    inside=sample(ndi.distance_transform_edt(mask).astype("f4"),xy)
    amount=(.9*soft(1.74,2.12,aa)*soft(.18,.75,hair)*(.28+.72*soft(0,9,inside)))[:,None]
    return np.clip(sampled*(1-amount)+col*amount,0,255)
