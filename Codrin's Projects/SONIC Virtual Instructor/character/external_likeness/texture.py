"""Bake approved color images directly on the registered external surface with visibility tests."""
import json
import cv2
import numpy as np
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from PIL import Image
import trimesh

from character.external_likeness.align import raster
from character.stylized.clay_fit import sample
from character.stylized.clay_views import CANDIDATE


def projective_views(robot,faces,landmarks):
    native=(robot-[.025,0,.145])[:,[1,2,0]]
    anchors=(landmarks-[.025,0,.145])[:,[1,2,0]] if landmarks is not None else None
    records=json.loads((CANDIDATE/"reconstruction.json").read_text())["cameras"]
    cameras=[]
    for name,meta in records.items():
        src=np.load(CANDIDATE/"views"/(name+".npz"),allow_pickle=False)
        rgb=src["rgb"];fg=src["labels"]>0;image_points=src["points"];src.close()
        R=np.array(meta["rotation"],"f4");scale=float(meta["scale"]);shift=np.array(meta["shift"],"f4")
        def project(p):return (p@R[:2].T)*[scale,-scale]+shift
        xy=project(native).astype("f4");depth=(native@R[2]).astype("f4")
        h,w=fg.shape;_,_,z=raster(xy,faces,depth,w,h)
        dist=ndimage.distance_transform_edt(fg)-ndimage.distance_transform_edt(~fg)
        nn=ndimage.distance_transform_edt(~fg,return_distances=False,return_indices=True)
        pic=rgb[tuple(nn)];low=cv2.GaussianBlur(pic,(0,0),2.1);warp=None
        if len(image_points)>=468 and anchors is not None:
            count=min(len(anchors),len(image_points))
            valid=np.all(np.isfinite(anchors[:count]),axis=1)
            pos=anchors[:count][valid]
            known=project(pos)
            target=image_points[:count,:2][valid]
            pix=np.rint(known).astype(int);inside=(pix[:,0]>=0)&(pix[:,0]<w)&(pix[:,1]>=0)&(pix[:,1]<h)
            pix[:,0]=np.clip(pix[:,0],0,w-1);pix[:,1]=np.clip(pix[:,1],0,h-1)
            visible=inside&(z[pix[:,1],pix[:,0]]-pos@R[2]<.005)
            good=visible&(np.linalg.norm(target-known,axis=1)<min(w,h)*.13)
            if good.sum()>14:
                edges=np.array([[0,0],[w,0],[0,h],[w,h],[0,h*.5],[w,h*.5],[w*.5,h*.1],[w*.5,h*.90]])
                ip=np.vstack((known[good],edges));op=np.vstack(((target-known)[good],np.zeros_like(edges)))
                # A smooth image correction aligns pores, eyes and lips without
                # displacing a single vertex of the external reconstruction.
                xy0=np.stack(np.meshgrid(np.linspace(0,w-1,64),np.linspace(0,h-1,80)),-1)
                k=RBFInterpolator(ip/w,op,smoothing=.00016,kernel="thin_plate_spline")
                warp=k(xy0.reshape(-1,2)/w).reshape(80,64,2).astype("f4")
        cameras.append((name,R,scale,shift,dist.astype("f4"),z,pic,low,warp))
    return native,cameras


def paint(points,normal,views):
    color=np.zeros((len(points),3),"f4");weight=np.zeros(len(points),"f4");best=weight.copy()
    detail=color.copy()
    for name,R,scale,shift,dist,z,img,blur,warp in views:
        xy=(points@R[:2].T)*[scale,-scale]+shift
        d=points@R[2]
        # A different source surface in front of this texel obstructs it.
        nearest=sample(z,xy,cv2.INTER_NEAREST)
        gap=nearest-d
        visible=np.clip((.007-gap)/.004,0,1)
        h,w=dist.shape
        if warp is not None:
            correct=sample(warp,xy*np.array([63/(w-1),79/(h-1)]))
            ck=np.clip((points[:,2]+.054)/.052,0,1)
            xy=xy+correct*ck[:,None]
        valid=visible*np.clip((sample(dist,xy)+1.5)/4,0,1)
        valid*=((xy[:,0]>=0)&(xy[:,0]<=w-1)&(xy[:,1]>=0)&(xy[:,1]<=h-1))
        cos=np.clip(normal@R[2],0,1)
        importance=(.001+cos**5)*valid
        if name=="clay-reverse-0":
            face=np.clip((points[:,2]+.024)/.055,0,1)*np.clip(1-abs(points[:,0])/.095,0,1)
            importance*=1+4.5*face
        if name.startswith("clay-crown"):
            importance*=1+2*np.clip(normal[:,1],0,1)
        lo=sample(blur,xy).astype("f4");hi=sample(img,xy,cv2.INTER_CUBIC).astype("f4")-lo
        color+=importance[:,None]*lo;weight+=importance
        win=importance>best;detail[win]=hi[win];best[win]=importance[win]
    return (color/np.maximum(1e-7,weight[:,None])+detail).clip(0,255).astype("u1"),best


def bake(xyz,tri,landmarks,size=2048,posed_context=None,source_xyz=None,world_coordinates=False):
    import xatlas
    # xatlas duplicates seam vertices; the returned map preserves source xyz
    # and skin weights exactly, and leaves all surface triangles in place.
    atlas=xatlas.Atlas();atlas.add_mesh(xyz.astype("f4"),tri.astype("u4"))
    pack=xatlas.PackOptions();pack.resolution=size;pack.padding=4;pack.rotate_charts=True
    atlas.generate(pack_options=pack)
    ids,faces,uv=atlas[0];faces=faces.astype("i4")
    shader=paint
    if posed_context is not None:
        from character.external_likeness.atlas_material import load_cameras,paint as paint_atlas
        native,views=load_cameras(posed_context,source_xyz,tri,world_coordinates);shader=paint_atlas
    else:
        native,views=projective_views(xyz,tri,landmarks)
    norm=np.asarray(trimesh.Trimesh(native,tri,process=False).vertex_normals,dtype="f4")
    sign=(norm*(native-np.median(native,axis=0))).sum(1)
    if np.median(sign)<0:norm=-norm
    uvpx=(uv*[size-1,-size+1]+[0,size-1]).astype("f4")
    result=np.zeros((size,size,3),"u1");live=np.zeros((size,size),bool);observed=np.zeros_like(live)
    missing=[];known_xyz=[];known_color=[]
    for row in range(0,size,128):
        height=min(128,size-row)
        fid,bary,_=raster(uvpx-[0,np.float32(row)],faces,np.ones(len(uvpx),"f4"),size,height)
        rr,cc=np.where(fid>=0)
        if len(rr)==0:continue
        ti=ids[faces[fid[rr,cc]]];b=bary[rr,cc]
        p=np.einsum("ni,nij->nj",b,native[ti])
        n=np.einsum("ni,nij->nj",b,norm[ti]);n/=np.maximum(1e-8,np.linalg.norm(n,axis=1)[:,None])
        colored,score=shader(p,n,views)
        ok=score>.00032;ry=rr+row
        result[ry,cc]=colored;live[ry,cc]=True;observed[ry[ok],cc[ok]]=True
        if ok.any():known_xyz.append(p[ok][::28]);known_color.append(colored[ok][::28])
        if not ok.all():missing.append((ry[~ok],cc[~ok],p[~ok]))
    if not known_xyz:raise ValueError("No visible external surface could be projected from the approved images.")
    lookup=cKDTree(np.vstack(known_xyz));colors=np.vstack(known_color)
    for ry,cc,p in missing:result[ry,cc]=colors[lookup.query(p,workers=2)[1]]
    nearest=ndimage.distance_transform_edt(~live,return_distances=False,return_indices=True)
    result=result[tuple(nearest)]
    return ids,faces,uv,Image.fromarray(result),dict(atlas_size=size,covered_texels=int(live.sum()),
                                                    visible_fraction=float(observed.sum()/max(1,live.sum())),
                                                    source_views=[v[0] for v in views])
