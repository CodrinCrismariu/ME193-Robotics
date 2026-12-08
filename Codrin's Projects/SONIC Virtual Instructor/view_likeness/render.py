"""Render camera-dependent calibrated image layers on the animated MuJoCo head bones."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .build import raster
from .build import PRIVATE


def eye_patches(layer):
    """Measure the photographed apertures and prepare smooth, boundary-fixed sampling fields."""
    observation=PRIVATE/"image-guides"/(layer["name"]+".npz")
    if not observation.is_file():return []
    with np.load(observation,allow_pickle=False) as a:points=a["points"]
    if len(points)<478:return []
    patches=[]
    for contour in ([33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246],
                    [263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466]):
        aperture=points[contour,:2]
        x,y,w,h=cv2.boundingRect(aperture.astype("f4"))
        if w<10 or h<4:continue
        x0,y0=max(0,x-5),max(0,y-5)
        x1,y1=min(layer["rgb"].shape[1],x+w+5),min(layer["rgb"].shape[0],y+h+5)
        yy,xx=np.mgrid[y0:y1,x0:x1].astype("f4")
        mask=np.zeros(xx.shape,"u1")
        cv2.fillPoly(mask,[np.rint(aperture-[x0,y0]).astype("i4")],1)
        inside=cv2.distanceTransform(mask,cv2.DIST_L2,5)
        ramp=np.clip(inside/max(1,w*.055),0,1);ramp=ramp*ramp*(3-2*ramp)
        patches.append((slice(y0,y1),slice(x0,x1),np.stack((xx,yy),-1),ramp))
    return patches


def gaze_texture(layer,facial):
    if facial is None or not layer["eye_patches"]:return layer["rgb"]
    yaw,pitch=map(float,facial[2:4])
    ray=np.array([np.sin(yaw)*np.cos(pitch),-np.sin(pitch),np.cos(yaw)*np.cos(pitch)])
    # A .012 m eyeball radius converts the generated gaze direction into source
    # image displacement. The eyelid perimeter stays fixed on every source view.
    d=(layer["cam"][:2]@(ray-[0,0,1]))*[1,-1]*float(layer["scale"])*(.012/.0092)
    image=layer["rgb"].copy()
    for iy,ix,grid,ramp in layer["eye_patches"]:
        uv=(grid-d*ramp[...,None]).astype("f4")
        image[iy,ix]=cv2.remap(layer["rgb"],uv,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return image


class Appearance:
    def __init__(self, directory):
        directory=Path(directory)
        info=json.loads((directory/"layers.json").read_text())
        self.layers=[]
        for row in sorted(info,key=lambda x:x["yaw"]):
            with np.load(directory/(row["name"]+".npz"),allow_pickle=False) as f:
                layer={k:f[k] for k in f.files}|{"name":row["name"]}
            influence=[]
            for i,name in enumerate(layer["bones"]):
                weight=layer["weights"][:,i];ids=np.flatnonzero(weight>0)
                bind=layer["bind"][i]
                rot=Rotation.from_quat(bind[[4,5,6,3]]).as_matrix()
                rest=(layer["xyz"][ids]-bind[:3])@rot
                influence.append((str(name),ids,weight[ids,None],rest))
            layer["influences"]=influence
            layer["eye_patches"]=eye_patches(layer)
            self.layers.append(layer)
        self.angles=np.array([float(q["yaw"]) for q in self.layers])

    def views(self, yaw):
        a=(yaw-self.angles[0])%360+self.angles[0]
        i=np.searchsorted(self.angles,a,side="right")-1
        j=(i+1)%len(self.angles)
        gap=(self.angles[j]-self.angles[i])%360
        t=((a-self.angles[i])%360)/gap
        return self.layers[i], self.layers[j], float(t*t*(3-2*t))

    def render(self, model, data, camera, background, body_depth, oral_open=0., prior=None, facial=None, hand_mask=None,
               surface_detail=True):
        h,w=background.shape[:2]
        head=model.body("instructor_head").id
        origin=data.xpos[head];rotation=data.xmat[head].reshape(3,3)
        rel=(camera["pos"]-origin)@rotation
        yaw=np.rad2deg(np.arctan2(rel[1],rel[0]))
        candidates=self.views(yaw)
        first,second,t=candidates
        a=draw_layer(first,model,data,camera,w,h,oral_open,facial)
        b=draw_layer(second,model,data,camera,w,h,oral_open,facial)
        rgb,alpha,z=blend(a,b,t,background)
        gap=(float(second["yaw"])-float(first["yaw"]))%360
        if prior is not None:
            # A pair of source cameras with a wide baseline can see different
            # surfaces. Use the actual fitted mesh behind the projection at
            # uncertain contours and disocclusions.
            full_rgb,full_depth=prior
            middle=4*t*(1-t)
            sparse=middle*np.clip((gap-26)/56,0,1)
            measured=(full_depth<body_depth-.0008)
            color_error=np.linalg.norm(a[0].astype("f4")-b[0],axis=2)
            disagree=np.clip((color_error-48)/95,0,1)*np.minimum(a[1],b[1]) + abs(a[1]-b[1])
            fade=.76*sparse*np.clip(disagree,0,1)
            background=np.where(measured[...,None],full_rgb*sparse+background*(1-sparse),background)
            alpha*=1-fade*measured
        in_front=z<body_depth+.0010
        hand_pixels=0 if hand_mask is None else int(np.count_nonzero((alpha>.4)&~in_front&hand_mask))
        alpha*=in_front
        frame=(rgb*alpha[...,None]+background*(1-alpha[...,None])).clip(0,255).astype('u1')
        if prior is not None and surface_detail:
            frame=transfer_details(prior[0],rgb,alpha,prior[1]<body_depth-.0008)
        y,x=np.where(alpha>.55)
        bbox=None if len(y)==0 else [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
        return frame,dict(yaw=float(yaw),left=first["name"],right=second["name"],right_weight=t,
                          source_gap_degrees=gap,px=int((alpha>.5).sum()),head_bbox=bbox,occluding_hand_pixels=hand_pixels)


def transfer_details(base,projection,alpha,surface):
    """Transfer registered source detail onto the existing 3D surface silhouette."""
    iy,ix=np.where(surface&(alpha>.28))
    if not len(iy):return base
    h,w=surface.shape
    ys=slice(max(0,min(iy)-10),min(h,max(iy)+11));xs=slice(max(0,min(ix)-10),min(w,max(ix)+11))
    current=base[ys,xs].astype("f4");mask=surface[ys,xs].astype("f4");cover=alpha[ys,xs]
    target=np.where((cover>.2)[...,None],projection[ys,xs],current).clip(0,255).astype("u1")
    grid,flow,_=aligned(current.astype("u1"),target,mask,cover)
    uv=grid+flow
    warped=cv2.remap(target.astype("f4"),uv,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    certainty=cv2.remap(cover,uv,None,cv2.INTER_LINEAR)*mask
    edge=cv2.distanceTransform(mask.astype("u1"),cv2.DIST_L2,5)
    certainty*=np.clip(edge/max(3.,h*.012),0,1)
    sigma=max(1.6,min(h,w)*.006)
    source_low=cv2.GaussianBlur(warped,(0,0),sigma)
    original_low=cv2.GaussianBlur(current,(0,0),sigma)
    change=(source_low-original_low)
    certainty*=np.exp(-np.linalg.norm(change,axis=2)**2/(2*58**2))
    details=warped-source_low-(current-original_low)
    correction=np.clip(.84*details+np.clip(.20*change,-8,8),-26,26)
    out=base.copy()
    out[ys,xs]=(current+certainty[...,None]*correction).clip(0,255).astype('u1')
    return out


def camera_setup(render):
    left,right=render.scene.camera
    pos=(np.array(left.pos)+np.array(right.pos))*.5
    fwd=np.asarray(left.forward).copy();fwd/=np.linalg.norm(fwd)
    up=np.asarray(left.up).copy();side=np.cross(fwd,up);side/=np.linalg.norm(side)
    up=np.cross(side,fwd)
    fy=render.height*left.frustum_near/(left.frustum_top-left.frustum_bottom)
    return dict(pos=pos,forward=fwd,side=side,up=up,f=float(fy))


def draw_layer(layer,model,data,cam,w,h,oral_open,facial=None):
    world=np.zeros_like(layer["xyz"])
    for name,indices,weight,rest in layer["influences"]:
        bone=model.body(name).id
        world[indices]+=(rest@data.xmat[bone].reshape(3,3).T+data.xpos[bone])*weight
    rel=world-cam["pos"]
    depth=rel@cam["forward"]
    projection=cam["f"] if cam.get("orthographic") else cam["f"]/depth
    cx,cy=cam.get("center",(w*.5,h*.5))
    xy=np.column_stack((cx+projection*(rel@cam["side"]),cy-projection*(rel@cam["up"]))).astype("f4")
    idx=layer["triangle"]
    # Keep the forward layer of each source image. Reprojecting the visible
    # cheek around its silhouette does not reveal a measured far-side cheek.
    if oral_open>.11:
        idx=idx[~layer['cut']]
    tri=xy[idx];e=tri[:,1]-tri[:,0];f=tri[:,2]-tri[:,0]
    idx=idx[e[:,0]*f[:,1]-e[:,1]*f[:,0]<0]
    fid,bary,z=raster(xy,idx.astype('i4'),-depth.astype("f4"),w,h)
    valid=fid>=0
    coords=np.zeros((h,w,2),dtype='f4')
    coords[valid]=np.einsum("pk,pkc->pc",bary[valid],layer["uv"][idx[fid[valid]]])
    rgb=cv2.remap(gaze_texture(layer,facial),coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    alpha=cv2.remap(layer["alpha"],coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)/255.
    return rgb,(alpha*valid).astype('f4'),-z


def aligned(a,b,am,bm):
    h,w=am.shape
    yy,xx=np.indices((h,w),dtype='f4');grid=np.stack((xx,yy),-1)
    bg=(55,58,62)
    ga=cv2.cvtColor(np.where((am>.5)[...,None],a,bg).astype('u1'),cv2.COLOR_RGB2GRAY)
    gb=cv2.cvtColor(np.where((bm>.5)[...,None],b,bg).astype('u1'),cv2.COLOR_RGB2GRAY)
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow.setFinestScale(1)
    ab=flow.calc(ga,gb,None);ba=flow.calc(gb,ga,None)
    def limit(fwd,rev):
        rev_at=cv2.remap(rev,grid+fwd,None,cv2.INTER_LINEAR)
        err=np.linalg.norm(fwd+rev_at,axis=2)
        mag=np.linalg.norm(fwd,axis=2)
        size=min(w,h)
        valid=(np.clip(1-err/(3+.009*size),0,1)*np.minimum(1,(size*.075)/(mag+.001)))[...,None]
        return fwd*valid
    return grid,limit(ab,ba),limit(ba,ab)


def blend(first,second,t,background):
    a,am,az=first;b,bm,bz=second
    if t<=.001:return a,am,az
    if t>=.999:return b,bm,bz
    union=(am+bm)>0
    u,v=np.where(union)
    if not len(u):return a,am,az
    h,w=am.shape
    y=slice(max(0,min(u)-6),min(h,max(u)+7));x=slice(max(0,min(v)-6),min(w,max(v)+7))
    aa,bb=a[y,x],b[y,x];ma,mb=am[y,x],bm[y,x];za,zb=az[y,x],bz[y,x]
    grid,ab,ba=aligned(aa,bb,ma,mb)
    def warp(im,mask,z,flow,fraction):
        at=grid-flow*fraction
        alpha=cv2.remap(mask,at,None,cv2.INTER_LINEAR)
        clr=cv2.remap(im.astype('f4')*mask[...,None],at,None,cv2.INTER_LINEAR)/np.maximum(.0001,alpha[...,None])
        dep=cv2.remap(np.where(mask>.5,z,0),at,None,cv2.INTER_LINEAR)/np.maximum(.0001,alpha)
        return clr,alpha,dep
    a1,la,da=warp(aa,ma,za,ab,t);b1,lb,db=warp(bb,mb,zb,ba,1-t)
    wa=(1-t)*la;wb=t*lb
    total=wa+wb
    rgb=background.astype('f4').copy();alpha=np.zeros((h,w),'f4');z=np.full((h,w),1e7,'f4')
    rgb[y,x]=(a1*wa[...,None]+b1*wb[...,None])/np.maximum(.0001,total[...,None])
    # A foreground contour appears as it crosses the interpolated optical flow.
    alpha[y,x]=np.clip((total-.12)/.64,0,1)
    z[y,x]=np.where(total>.01,(da*wa+db*wb)/np.maximum(.0001,total),1e7)
    return rgb,alpha,z
