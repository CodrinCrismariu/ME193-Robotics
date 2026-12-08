"""Repaint Vincent's own UV chart in warm clay, including fine age detail registered to his native facial landmarks."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from threadpoolctl import threadpool_limits

from character.stylized.clay_fit import sample
from character.stylized.clay_surface import raster

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"assets/likeness/private/human-base/vincent"
OLD=DIR/"original"
REF=ROOT/"assets/likeness/private/stylized/image-reconstruction/views/clay-reverse-0.npz"


def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)


def reference_fields(points):
    q=np.load(REF);rgb=q["rgb"].astype("f4")/255
    lm=q["points"][:,:2];mask=((q["labels"]==3)&(rgb[:,:,0]>rgb[:,:,1]*1.04)).astype("u1")
    for ring in [[33,160,159,158,133,153,145,144],[263,387,386,385,362,380,374,373],
                 [70,63,105,66,107,55,65,52,53,46],[300,293,334,296,336,285,295,282,283,276],
                 [61,40,37,0,267,270,291,321,314,17,84,91],[98,97,99,60],[327,326,328,290]]:
        poly=np.rint(lm[ring]).astype("i4");cv2.fillPoly(mask,[poly],0);cv2.polylines(mask,[poly],True,0,5)
    g=.28*rgb[:,:,0]+.58*rgb[:,:,1]+.14*rgb[:,:,2]
    n=ndimage.distance_transform_edt(~mask.astype(bool),return_distances=False,return_indices=True)
    log=np.log(np.maximum(.065,g[tuple(n)]))
    f=cv2.GaussianBlur(log,(0,0),.75)-cv2.GaussianBlur(log,(0,0),3.1)
    m=cv2.GaussianBlur(log,(0,0),3.1)-cv2.GaussianBlur(log,(0,0),11)
    pos=json.loads((OLD/"control-positions.json").read_text())
    a=[];b=[]
    def anchor(name,target,override=None):
        v=override if override is not None else np.array(pos[name][0])[[0,2]]
        a.append(v);b.append(lm[target] if isinstance(target,int) else target)
    anchor("chin_ctrl",152);anchor("mouth_ctrl",13);anchor("nose_bridge_2_ctrl",6)
    anchor(None,4,[0,1.486]);anchor(None,2,[0,1.458]);anchor(None,10,[0,1.636])
    for s,sign in [("L",1),("R",-1)]:
        right=s=="L"
        for name,ra,la in (("mouth_corner",61,291),("eyelid_low_ctrl",145,374),("eyelid_up_ctrl",159,386),
              ("brow_ctrl_1",55,285),("brow_ctrl_2",105,334),("brow_ctrl_3",70,300)):
            anchor(name+"_"+s,la if right else ra)
        anchor(None,263 if right else 33,[sign*.063,1.541])
        anchor(None,362 if right else 133,[sign*.015,1.540])
        anchor(None,327 if right else 98,[sign*.025,1.473])
        anchor(None,454 if right else 234,[sign*.084,1.515])
        anchor(None,365 if right else 136,[sign*.063,1.397])
        anchor(None,338 if right else 109,[sign*.037,1.641])
        anchor(None,[369 if right else 113,217],[sign*.077,1.613])
    # Diffuse wrinkles follow this character's UV seam and features through his native shape keys.
    aip=np.array(a)*1000
    zz=np.linspace(1.32,1.67,152);xx=np.linspace(-.104,.104,125)
    X,Z=np.meshgrid(xx,zz)
    grid=RBFInterpolator(aip,np.asarray(b),kernel="thin_plate_spline",smoothing=12.)(
        np.column_stack((X.ravel(),Z.ravel()))*1000).reshape(len(zz),len(xx),2).astype("f4")
    coord=np.column_stack(((points[:,0]-xx[0])*(len(xx)-1)/(xx[-1]-xx[0]),
                           (points[:,2]-zz[0])*(len(zz)-1)/(zz[-1]-zz[0])))
    xy=sample(grid,coord)
    valid=smooth(1.,7.,sample(cv2.distanceTransform(mask,cv2.DIST_L2,5),xy))
    front=1-smooth(-.108,-.034,points[:,1])
    feather=smooth(1.334,1.374,points[:,2])*(1-smooth(1.628,1.660,points[:,2]))*front*valid
    # Preserve the donor's smooth lip and lid margins and the larger designed planes.
    # A donor nose has its own alae and lip rolls. Strong photographic edges in those areas would
    # form a second contour under oblique light, so the observed fine relief stops above the bridge.
    protect_nose=(1-smooth(.024,.043,abs(points[:,0])))*smooth(1.443,1.464,points[:,2])*(1-smooth(1.530,1.565,points[:,2]))
    protect_mouth=(1-smooth(.039,.052,abs(points[:,0])))*np.exp(-((points[:,2]-1.425)/.010)**4)
    feather*=1-np.maximum(protect_nose,protect_mouth)
    return np.stack((sample(f,xy),sample(m,xy)))*feather[None,:]


def build():
    native=np.array(Image.open(OLD/"vincent_color.png").convert("RGB")).astype("f4")
    H,W=native.shape[:2];y=.28*native[:,:,0]+.57*native[:,:,1]+.15*native[:,:,2]
    # Keep the authored blush, lip transitions, nail beds and fingertips under the changed clay pigment.
    base=np.array([208,163,146],"f4");luma=np.array([.28,.57,.15],"f4")
    tone=(np.maximum(y,12)/(base@luma))**.87
    pigment=np.array([169,113,81],"f4")[None,None,:]*tone[:,:,None]+.63*((native-y[:,:,None])-(base-base@luma))
    dark=np.clip((y-19)/28,0,1)
    pigment*=.65+.35*dark[:,:,None]
    q=np.load(OLD/"head-uv.npz")
    tri=q["tri"];indices=np.where(q["material_index"]==list(q["slots"]).index("vincent_skin"))[0]
    fuv=q['uv'][indices];tx=fuv*[W-1,1-H]+[0,H-1]
    fi,bar,_=raster(tx.reshape(-1,2).astype("f4"),np.arange(len(tx)*3,dtype="i4").reshape(-1,3),
               np.ones(len(tx)*3,"f4"),W,H)
    mask=fi>=0;surf=q["xyz"][tri[indices[fi[mask]]]]
    pts=np.einsum("ij,ijk->ik",bar[mask],surf)
    fine,mid=reference_fields(pts)
    # The donor texture still supplies the underlying colour and shading transitions.
    visible=np.clip(.63*fine+.44*mid,-.14,.115)
    col=pigment[mask]*np.exp(visible[:,None])
    x,z=pts[:,0],pts[:,2]
    # Ear and lower-lid warmth is painted lightly underneath the actual sculpt and the original irises.
    socket=np.exp(-((abs(x)-.04)/.024)**2-((z-1.509)/.010)**2)*(1-smooth(-.116,-.076,pts[:,1]))
    col+=socket[:,None]*np.array([.3,-3.8,-4.3])
    pigment[mask]=col
    Image.fromarray(np.clip(pigment,0,255).astype("u1")).save(DIR/"professor-skin.png")
    # Separate albedo and tangent-height details keep the surface relightable in a moving shot.
    height=np.full((H,W),.50,"f4")
    height[mask]+=np.clip(2.1*fine+1.30*mid,-.46,.40)
    cutoff=cv2.distanceTransform(mask.astype("u1"),cv2.DIST_L2,5)
    height=.50+(height-.50)*np.clip(cutoff/5,0,1)
    Image.fromarray(np.rint(height*65535).astype("u2")).save(DIR/"professor-clay-height.png")
    # The original painted hair strokes determine every large highlight and small groove.
    hq=np.load(OLD/"hair-uv.npz");pix=hq['uv'].reshape(-1,2)*[W-1,1-H]+[0,H-1]
    ref=sample(y,pix)
    low,midpoint,hi=np.percentile(ref,[5,50,95])
    t=np.interp(y,[0,low,midpoint,hi,255],[0,.20,.53,.87,1])
    hair=np.stack([np.interp(t,[0,.2,.53,.87,1],v) for v in ([47,80,126,172,193],[45,76,120,164,187],[42,70,111,153,177])],axis=2)
    Image.fromarray(np.rint(hair).astype("u1")).save(DIR/"professor-silver.png")
    head=np.load(OLD/"head-uv.npz")
    hu=head['uv'][head['material_index']==list(head['slots']).index('vincent_hair')].reshape(-1,2)
    hb=sample(y,hu*[W-1,1-H]+[0,H-1])
    a,b,c=np.percentile(hb,[2,50,98])
    brow=np.stack([np.interp(y,[0,a,b,c,255],v) for v in ([45,62,91,124,140],[42,55,79,109,128],[39,49,67,95,112])],axis=2)
    Image.fromarray(np.rint(brow).astype("u1")).save(DIR/"professor-brows.png")
    stats=dict(base_atlas="Blender Studio's painted vincent_color",size=[W,H],donor_skin_uv_samples=len(pts),
               hair_luminance_quantiles=[float(low),float(midpoint),float(hi)],observations="High spatial frequencies of the registered clay artwork are reprojected into Vincent's UVs; the donor's own albedo, freckles, mouth contour and hair strokes are retained.")
    (DIR/"paint.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    print(stats)


if __name__=="__main__":
    with threadpool_limits(2):build()

