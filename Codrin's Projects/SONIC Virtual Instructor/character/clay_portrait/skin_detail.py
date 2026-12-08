"""Bake fine clay creases and grain from registered guide photographs to a tangent normal map."""
import json

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from threadpoolctl import threadpool_limits

from character.clay_portrait.face_fit import OUT,base_fit,sample,smooth,raster
from character.stylized.clay_surface import normals
from character.stylized.geometry import unit
from character.clay_portrait.face_material import color_panel


def warp(camera,landmarks,px):
    if not camera.points.size or abs(camera.angle)>70:
        return px
    anchors=camera.project(landmarks)
    residual=camera.points[:,:2]-anchors
    # Only a smooth, small image-space correction is warranted between coherent 3D observations.
    ids=np.arange(0,len(anchors),4)
    residual=np.clip(residual,-9,9)
    h,w=camera.rgb.shape[:2]
    yy,xx=np.mgrid[0:h:64j,0:w:56j]
    field=RBFInterpolator(anchors[ids],residual[ids],kernel="thin_plate_spline",smoothing=370.)(
            np.stack((xx,yy),axis=-1).reshape(-1,2)).reshape(64,56,2).astype("f4")
    return px+sample(field,px*[55/(w-1),63/(h-1)])


def measure(size=1536):
    file=np.load(OUT/"fitted-surface.npz")
    v,f,uv,fu,landmarks=[file[k] for k in ("vertices","faces","uv","uv_faces","landmarks")]
    _,views=base_fit()
    ids,bar,_=raster((uv*[size-1,1-size]+[0,size-1]).astype("f4"),fu.astype("i4"),np.ones(len(uv),"f4"),size,size)
    mask=ids>=0
    tri=f[ids[mask]]
    b=bar[mask]
    xyz=np.einsum("ij,ijk->ik",b,v[tri])
    orientation=unit(np.einsum("ij,ijk->ik",b,normals(v,f)[tri]))
    weight=np.full(len(xyz),.001,"f4")
    field=np.zeros(len(xyz),"f4")
    pigment=np.zeros((len(xyz),3),"f4")
    tone_weight=np.full(len(xyz),.001,"f4")
    # Real crease depths vary slowly across both sides of a face. Pick the most front-on
    # observation at each point to avoid duplicating a displaced wrinkle from a second drawing.
    for view in views:
        rgb=view.rgb.astype("f4")/255
        lum=np.log(np.maximum(.05,.30*rgb[:,:,0]+.58*rgb[:,:,1]+.12*rgb[:,:,2]))
        fine=cv2.GaussianBlur(lum,(0,0),.65)-cv2.GaussianBlur(lum,(0,0),2.4)
        mid=cv2.GaussianBlur(lum,(0,0),2.4)-cv2.GaussianBlur(lum,(0,0),7.0)
        relief=np.clip(1.0*fine+.64*mid,-.31,.23).astype("f4")
        inside=(view.labels==3)&(rgb[:,:,0]>rgb[:,:,1]*1.035)
        clearance=cv2.distanceTransform(inside.astype("u1"),cv2.DIST_L2,5)
        h,w=inside.shape
        outlines=view.project(v).astype("f4");depth=(v@view.R[2]).astype("f4")
        _,_,zbuf=raster(outlines,f.astype("i4"),depth,w,h)
        px=view.project(xyz).astype("f4")
        shadow=np.maximum(0,sample(zbuf,px,cv2.INTER_NEAREST)-xyz@view.R[2])
        coord=warp(view,landmarks,px)
        valid=(coord[:,0]>=1)&(coord[:,0]<w-2)&(coord[:,1]>=1)&(coord[:,1]<h-2)
        score=np.maximum(0,orientation@view.R[2])**12
        score*=valid*smooth(3,10,sample(clearance,coord))*(1-smooth(.0015,.005,shadow))
        if view.name=="clay-reverse-0":score*=2.1
        if view.name.startswith("clay-crown"):score*=.55
        field+=sample(relief,coord)*score
        weight+=score
        # Preserve local pigment and soft crease occlusion. Divide out broad lighting independently
        # per channel; multi-view highlights, pupils and lip-cavity pixels cannot become skin pigment.
        if view.name in {"clay-reverse-0","clay-reverse-1","clay-right-1","clay-reverse-2","clay-right-2"}:
            _,bare=color_panel(view)
            idx=ndimage.distance_transform_edt(~bare,return_distances=False,return_indices=True)
            clean=np.log(np.maximum(.055,rgb[tuple(idx)]))
            high=cv2.GaussianBlur(clean,(0,0),.45)-cv2.GaussianBlur(clean,(0,0),10.)
            pigment_score=score*smooth(1,4,sample(cv2.distanceTransform(bare.astype("u1"),cv2.DIST_L2,5),coord))
            pigment+=sample(high.clip(-.36,.30),coord)*pigment_score[:,None]
            tone_weight+=pigment_score
    height=np.zeros((size,size),"f4")
    height[mask]=(field/weight)*.00165
    support=(weight>.1)
    # Resolve tangent scale for the FLAME chart so stretching the UVs does not deepen the wrinkles.
    chart=uv[fu]
    points=v[f]
    a=chart[:,1]-chart[:,0];b2=chart[:,2]-chart[:,0]
    det=a[:,0]*b2[:,1]-a[:,1]*b2[:,0]
    det=np.where(np.abs(det)<1e-14,1.,det)
    left=points[:,1]-points[:,0];right=points[:,2]-points[:,0]
    du=(b2[:,1,None]*left-a[:,1,None]*right)/det[:,None]
    dv=(-b2[:,0,None]*left+a[:,0,None]*right)/det[:,None]
    length_u=np.linalg.norm(du,axis=1);length_v=np.linalg.norm(dv,axis=1)
    # Gutter padding and neutral gradients at islands prevent border streaking.
    nearest=ndimage.distance_transform_edt(~mask,return_distances=False,return_indices=True)
    height=height[tuple(nearest)]
    ratios=np.zeros((size,size,3),"f4")
    ratios[mask]=(pigment/tone_weight[:,None]).clip(-.33,.26)
    chart=np.rint(np.clip(128+340*ratios[tuple(nearest)],0,255)).astype("u1")
    Image.fromarray(chart).save(OUT/"skin-grain.png",compress_level=5)
    dy,dx=np.gradient(cv2.GaussianBlur(height,(0,0),.8))
    n=np.zeros((size,size,3),"f4")
    clamp=np.clip
    grad_x=dx[mask]*size/clamp(length_u[ids[mask]],.074,3.)
    grad_y=dy[mask]*size/clamp(length_v[ids[mask]],.074,3.)
    edge=cv2.distanceTransform(mask.astype("u1"),cv2.DIST_L2,5)[mask]
    soften=smooth(1.,4.,edge)
    n[mask]=unit(np.column_stack((-clamp(grad_x,-.68,.68)*soften,clamp(grad_y,-.68,.68)*soften,np.ones(len(xyz)))))
    c=np.clip((n[tuple(nearest)]+1)*127.5,0,255).round().astype("u1")
    Image.fromarray(c).save(OUT/"skin-normal.png",compress_level=5)
    degrees=np.rad2deg(np.arccos(np.clip(n[mask][:,2][support],-1,1)))
    result=dict(size=size,source_views=len(views),charted_texels=len(xyz),supported_texels=int(support.sum()),
                median_slope_degrees=float(np.median(degrees)),p95_slope_degrees=float(np.percentile(degrees,95)),
                coordinates="OpenGL tangent relative to FLAME UVs; stable on the animated skin.")
    (OUT/"skin-normal.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result,flush=True)


def finish_color(path):
    """Add registered local pigment to a freshly generated clean diffuse chart, once."""
    ratio=path.with_name("skin-grain.png")
    if not ratio.is_file():
        return
    base=Image.open(path).convert("RGB")
    base.save(path.with_name("skin-color-before-grain.png"))
    indirect=(np.array(Image.open(ratio).resize(base.size,Image.Resampling.BICUBIC)).astype("f4")-128)/340.
    result=np.array(base).astype("f4")*np.exp(1.15*indirect)
    Image.fromarray(np.rint(result.clip(0,255)).astype("u1")).save(path,compress_level=5)


if __name__=="__main__":
    with threadpool_limits(2):
        measure()

