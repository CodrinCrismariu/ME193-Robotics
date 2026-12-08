"""Build calibrated, colored depth layers from independent image views of one head."""
import argparse
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"likeness"))
from fit import View, fit
from flame_surface import raster

PRIVATE = ROOT/"assets/likeness/private"
MODEL = ROOT/"assets/likeness/models"
SHIFT = np.array([.040, 0., .129])
UNITS = .0092


def sheets(style):
    folder = PRIVATE/"generated-angles"
    if style == "realistic":
        return [(folder/"photographic.png", (0, -42, -82, -139)),
                (folder/"photographic-left.png", (37, 82, 132, 179))]
    return [(folder/"clay-reverse.png", (0, 40, 85, 179)),
            (folder/"clay-right.png", (0, -40, -85, -140))]


def fitted_skin(path):
    with path.open("rb") as stream:
        n, nu, nf, nb=struct.unpack("<4i",stream.read(16))
        native=np.frombuffer(stream.read(n*12),dtype="<f4").reshape(n,3)
        stream.read(nu*8)
        faces=np.frombuffer(stream.read(nf*12),dtype="<i4").reshape(nf,3)
        names=[];bind=[];weights=np.zeros((n,nb),dtype="f4")
        for b in range(nb):
            k,*pose,count=struct.unpack("<40s7fi",stream.read(72))
            names.append(k.split(b"\x00",1)[0].decode())
            bind.append(pose)
            ids=np.frombuffer(stream.read(count*4),dtype="<i4")
            weights[ids,b]=np.frombuffer(stream.read(count*4),dtype="<f4")
    xyz=((native-SHIFT)/UNITS)[:,[1,2,0]].astype("f4")
    return xyz,faces,np.asarray(names),np.asarray(bind,"f4"),weights


def head_mask(rgb, labels):
    """Recover sculpted strands that a segmenter trained on human hair misses."""
    h,w=labels.shape
    y,x=np.indices((h,w))
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype("f4")
    edge=(((x<max(2,w*.022))|(x>w*.978))&(y<h*.48))|(y<h*.012)
    background=np.median(lab[edge],axis=0)
    distance=np.linalg.norm((lab-background)*[1,1.2,1.2],axis=2)
    gc=np.full((h,w),cv2.GC_PR_BGD,"u1")
    gc[(distance>22)|(labels>0)]=cv2.GC_PR_FGD
    gc[(distance<10)&(labels==0)]=cv2.GC_BGD
    gc[edge&(distance<27)]=cv2.GC_BGD
    gc[(distance>40)&np.isin(labels,[1,2,3,4])]=cv2.GC_FGD
    cv2.setRNGSeed(193)
    cv2.grabCut(rgb,gc,None,np.zeros((1,65)),np.zeros((1,65)),3,cv2.GC_INIT_WITH_MASK)
    fg=(gc==cv2.GC_FGD)|(gc==cv2.GC_PR_FGD)
    r,_,b=rgb.astype(float).transpose(2,0,1)
    blue=(b-r>4)&(y>h*.51)
    garment=(labels==4)|blue
    head=fg&~garment&(y<h*.95)
    n,cc,stats,_=cv2.connectedComponentsWithStats(head.astype("u1"))
    if n>1:head=cc==1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    return head


def detect_panels(paths):
    # These two Tasks use bundled TFLite interpreters. The optional TensorFlow
    # documentation stubs can conflict with unrelated user-site installations.
    skip_tensorflow="tensorflow" not in sys.modules
    if skip_tensorflow:sys.modules["tensorflow"]=None
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    finally:
        if skip_tensorflow:del sys.modules["tensorflow"]
    faces = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL/"face.task")),
        num_faces=1, min_face_detection_confidence=.27, min_face_presence_confidence=.27)
    masks = vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(MODEL/"segment.tflite")),
        output_category_mask=True)
    with vision.FaceLandmarker.create_from_options(faces) as face, vision.ImageSegmenter.create_from_options(masks) as seg:
        for path, angles in paths:
            sheet = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            for i, expected in enumerate(angles):
                if path.stem == "clay-right" and i == 0:
                    continue
                rgb = np.ascontiguousarray(np.array_split(sheet, 4, axis=1)[i])
                h, w = rgb.shape[:2]
                im = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                labels = seg.segment(im).category_mask.numpy_view().copy()
                found = face.detect(im).face_landmarks
                lm = None if not found else np.array([(q.x*w, -q.y*h, -q.z*w) for q in found[0][:468]])
                yield f"{path.stem}-{i}", rgb, labels, lm, expected


def register(anchors, native, labels, mask, landmarks, expected):
    h, w = labels.shape
    iy, ix = np.where(mask)
    if landmarks is not None and abs(expected) < 105:
        camera = SimpleNamespace(points=landmarks)
        camera.project = lambda p: (p@camera.cam[:2].T)*camera.scale + camera.shift
        stable = np.where((anchors[:,1]>-2.5)&(anchors[:,1]<7)&(np.abs(anchors[:,0])<6.9))[0]
        View.register(camera, anchors, stable)
        yaw = np.rad2deg(np.arctan2(camera.cam[2,0],camera.cam[2,2]))
        if abs((yaw-expected+180)%360-180) < 44:
            return camera.cam, camera.scale, camera.shift, True
    # Profile/rear landmarks may be hidden. Fit the head silhouette measured
    # in each image using the prescribed panel angle and independent scale.
    camera = Rotation.from_euler("y", -expected, degrees=True).as_matrix()
    projected = native@camera[:2].T
    l, b = np.percentile(projected,[.3,99.7],axis=0)
    single = (np.percentile(ix,99.7)-np.percentile(ix,.3))/(b[0]-l[0])
    top = np.percentile(iy,.8)
    shift = [(np.percentile(ix,.3)+np.percentile(ix,99.7))*.5-single*(l[0]+b[0])*.5,
             -top-single*np.percentile(projected[:,1],99.1)]
    return camera,float(single),np.asarray(shift),False


def make_layer(name, rgb, labels, lm, expected, anchors, mesh, tree, step, calibration=None):
    native, faces, names, bind, weights = mesh
    silhouette=head_mask(rgb,labels)
    if calibration is None:
        cam, scale, shift, tracked = register(anchors,native,labels,silhouette,lm,expected)
    else:
        cam,scale,shift=calibration
        tracked=lm is not None
    h,w=labels.shape
    xy=((native@cam[:2].T)*scale+shift)*[1,-1]
    _,_,zbuf=raster(xy.astype("f4"),faces,(native@cam[2]).astype("f4"),w,h)
    old = zbuf > -1e7
    near = ndimage.distance_transform_edt(~old,return_distances=False,return_indices=True)
    depth=cv2.bilateralFilter(zbuf[tuple(near)],7,1.2,3)
    yy,xx=np.mgrid[0:h:step,0:w:step].astype("f4")
    sx,sy=xx,yy
    if tracked:
        nominal=((anchors@cam[:2].T)*scale+shift)*[1,-1]
        actual=lm[:,:2]*[1,-1]
        # Keep hidden-side landmarks out of the source pixel/depth assignment.
        at=np.rint(nominal).astype(int);at[:,0]=np.clip(at[:,0],0,w-1);at[:,1]=np.clip(at[:,1],0,h-1)
        visible=(zbuf[at[:,1],at[:,0]]-anchors@cam[2]<2.3)
        good = visible & (np.linalg.norm(nominal-actual,axis=1) < max(w,h)*.16)
        margin=np.array([[0,0],[w*.5,0],[w-1,0],[w-1,h*.5],[w-1,h-1],[w*.5,h-1],[0,h-1],[0,h*.5]])
        samples=np.vstack((actual[good],margin))
        sources=np.vstack((nominal[good],margin))
        lookup=LinearNDInterpolator(samples,sources)(xx,yy)
        sx=np.where(np.isfinite(lookup[:,:,0]),lookup[:,:,0],xx).astype("f4")
        sy=np.where(np.isfinite(lookup[:,:,1]),lookup[:,:,1],yy).astype("f4")
    zz=cv2.remap(depth,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    pro=np.stack(((xx-shift[0])/scale,(-yy-shift[1])/scale,zz),axis=-1)
    pos=(pro@cam).reshape(-1,3)
    ys,xs=yy.astype(int),xx.astype(int)
    mask=cv2.dilate(silhouette.astype("u1"),np.ones((step*2+1,step*2+1),'u1'))[ys,xs]>0
    row,col=np.indices((xx.shape[0]-1,xx.shape[1]-1))
    a=row*xx.shape[1]+col;b=a+1;c=a+xx.shape[1];d=c+1
    indices=np.r_[np.stack((a,c,b),-1).reshape(-1,3),np.stack((b,c,d),-1).reshape(-1,3)]
    idx=indices[mask.ravel()[indices].all(axis=1)]
    unique,remap=np.unique(idx,return_inverse=True)
    idx=remap.reshape(-1,3).astype('i4')
    pos=pos[unique]
    uv=np.stack((xx,yy),-1).reshape(-1,2)[unique]
    _,nearest=tree.query(pos,workers=2)
    xyz=pos[:,[2,0,1]]*UNITS+SHIFT
    cut=np.zeros(len(idx),bool)
    if tracked:
        corners=lm[[78,308],:2]*[1,-1];corners=corners[np.argsort(corners[:,0])]
        lip=[78,80,81,82,13,312,311,310,308]
        line=lm[lip,:2]*[1,-1];line=line[np.argsort(line[:,0])]
        side=uv[:,1]-np.interp(uv[:,0],line[:,0],line[:,1])
        center=uv[idx,0].mean(1)
        cut=(np.min(side[idx],axis=1)<0)&(np.max(side[idx],axis=1)>=0)&(center>corners[0,0]+step)&(center<corners[1,0]-step)
    yaw=float(np.rad2deg(np.arctan2(cam[2,0],cam[2,2])))
    return dict(xyz=xyz.astype("f4"),uv=uv.astype("f4"),triangle=idx,bones=names,bind=bind,
                weights=weights[nearest],cut=cut,cam=cam.astype("f4"),rgb=rgb,yaw=np.float32(yaw),
                scale=np.float32(scale),shift=shift.astype("f4"),tracked=np.bool_(tracked),alpha=silhouette.astype("u1")*255)


def build(args):
    out=args.output or PRIVATE/"depth-layers"/args.style
    out.mkdir(parents=True,exist_ok=True)
    anchors,_,_,_,_=fit()
    clay=PRIVATE/"stylized/image-reconstruction"
    geometry=args.geometry or (PRIVATE/"v2" if (PRIVATE/"v2/head.skn").exists() else PRIVATE/"fitted")
    source=clay/"clay-head.skn" if args.style=="animated" else geometry/"head.skn"
    mesh=fitted_skin(source)
    tree=cKDTree(mesh[0]);info=[]
    guide=PRIVATE/"image-guides"
    if args.style=="realistic" and (guide/"calibration.npz").is_file():
        from image_registration import axes
        with np.load(guide/"calibration.npz",allow_pickle=False) as archive:
            anchor_points=archive["landmarks"][:468]
            calibrated=[]
            for record in sorted(guide.glob("guide-*.json")):
                meta=json.loads(record.read_text())
                if meta["holdout"]: continue
                name=meta["name"];yaw,pitch,roll,scale,u,v=archive[name]
                rgb=cv2.cvtColor(cv2.imread(str(record.with_suffix(".png"))),cv2.COLOR_BGR2RGB)
                with np.load(record.with_suffix(".npz"),allow_pickle=False) as image:
                    points=image['points'][:468]
                    landmarks=points*np.array([1,-1,1]) if len(points) else None
                    calibrated.append((name,rgb,image['labels'],landmarks,float(meta['nominal_yaw']),
                                       anchor_points,(axes(yaw,pitch,roll),scale,np.asarray([u,v]))))
        items=calibrated
    elif args.style=="animated" and (clay/"reconstruction.json").is_file():
        cameras=json.loads((clay/"reconstruction.json").read_text())["cameras"]
        items=[]
        delta=(SHIFT-np.asarray([.025,0,.145]))[[1,2,0]]
        for row in detect_panels(sheets(args.style)):
            rec=cameras[row[0]];cam=np.asarray(rec["rotation"]);sc=rec["scale"]
            shift=np.asarray(rec["shift"])*[1,-1]+sc*(delta@cam[:2].T)
            items.append(tuple(row)+(anchors,(cam,sc*UNITS,shift)))
    else:
        items=(tuple(row)+(anchors,None) for row in detect_panels(sheets(args.style)))
    for name,rgb,labels,lm,angle,points,cal in items:
        layer=make_layer(name,rgb,labels,lm,angle,points,mesh,tree,args.step,cal)
        np.savez_compressed(out/(name+".npz"),**layer)
        row=dict(name=name,yaw=round(float(layer["yaw"]),2),tracked=bool(layer["tracked"]),
                 vertices=len(layer["xyz"]),triangles=len(layer["triangle"]),source="AI-generated reference panel",
                 expected=angle)
        info.append(row);print(row,flush=True)
    (out/"layers.json").write_text(json.dumps(info,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--style",choices=("realistic","animated"),default="realistic")
    p.add_argument("--output",type=Path)
    p.add_argument("--geometry",type=Path)
    p.add_argument("--step",type=int,default=3)
    build(p.parse_args())
