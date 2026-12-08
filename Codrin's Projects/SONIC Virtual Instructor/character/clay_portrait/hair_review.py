"""Render the exported sculpt and face with actual mesh normals, cast shadows and calibrated framing."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from threadpoolctl import threadpool_limits
import trimesh

from character.clay_portrait.bind_source import read_glb,display_rgb
from character.clay_portrait.hair_guides import OUT
from character.clay_portrait.hair_surface import frames,unit
from character.stylized.clay_fit import sample
from character.stylized.clay_surface import raster


def check_hair(file):
    parts=list(read_glb(file))
    locks=[]
    for part in parts:
        if not all(np.isfinite(a).all() for a in (part.vertices,part.normals,part.uv)):
            raise ValueError("Nonfinite coordinates in "+part.name)
        if np.min(part.faces)<0 or np.max(part.faces)>=len(part.vertices):
            raise ValueError("Out-of-range triangle in "+part.name)
        if part.texture is None or part.colors is None or not np.allclose(np.linalg.norm(part.normals,axis=1),1,atol=.001):
            raise ValueError("Missing pigment or invalid normals in "+part.name)
        if part.name!="silver_continuous_scalp":
            mesh=trimesh.Trimesh(part.vertices,part.faces,process=False)
            if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume<=0:
                raise ValueError("Open or reversed hair lock "+part.name)
            locks.append(mesh)
    return dict(mesh_nodes=len(parts),closed_locks=len(locks),winding_consistent_locks=len(locks),
                outward_volume_locks=len(locks),lock_count=len(locks),finite_coordinates_normals_uvs=True,
                indices_in_range=True,vertices=sum(len(p.vertices) for p in parts),
                triangles=sum(len(p.faces) for p in parts),embedded_color_maps=len({p.texture for p in parts}),
                vertex_modulation_range=[float(min(p.colors.min() for p in parts)),float(max(p.colors.max() for p in parts))],
                sha256=hashlib.sha256(file.read_bytes()).hexdigest())


def scene(hair,face):
    records=[]
    texcache={}
    for file,ishair in ((face,False),(hair,True)):
        for obj in read_glb(file):
            base=obj.material.get("pbrMetallicRoughness",{}).get("baseColorFactor",[1,1,1,1])
            rgba=np.asarray(base,"f4")
            tex=None
            if obj.texture is not None:
                key=hash(obj.texture)
                if key not in texcache:
                    texcache[key]=np.asarray(Image.open(BytesIO(obj.texture)).convert("RGB"))
                tex=texcache[key]
            col=(obj.colors[:,:3] if obj.colors is not None else np.ones((len(obj.vertices),3),"f4"))*rgba[:3]
            records.append((obj,ishair,tex,col))
    vertices=[];normals=[];faces=[];material=[];uv=[];colors=[];offset=0
    for i,(part,hair_part,tex,col) in enumerate(records):
        vertices.append(part.vertices);normals.append(part.normals);faces.append(part.faces+offset)
        material.append(np.full(len(part.faces),i,"i4"));colors.append(col)
        uv.append(part.uv if part.uv is not None else np.zeros((len(col),2),"f4"))
        offset+=len(col)
    return dict(v=np.vstack(vertices).astype("f4"),n=np.vstack(normals).astype("f4"),
            f=np.vstack(faces).astype("i4"),m=np.concatenate(material),uv=np.vstack(uv),c=np.vstack(colors),parts=records)


def shadow_map(xyz,faces,world,light):
    right=unit(np.cross([0,1,0],light));up=np.cross(light,right)
    local=xyz@np.stack((right,up,light)).T
    lo,hi=local[:,:2].min(0),local[:,:2].max(0)
    zoom=744./max(hi-lo)
    px=(local[:,:2]-(lo+hi)*.5)*[zoom,-zoom]+384
    _,_,shadow=raster(px.astype("f4"),faces,local[:,2].astype("f4"),768,768)
    q=world@np.stack((right,up,light)).T
    pos=(q[:,:2]-(lo+hi)*.5)*[zoom,-zoom]+384
    depth=sample(shadow,pos,cv2.INTER_NEAREST)
    return np.clip((q[:,2]-depth+.0011)/.0007,0,1)


def render(mesh,rot,scale,shift,width,height,raking=False,neutral=False):
    v,f=mesh["v"],mesh["f"]
    xyz=v@rot.T
    uv=(xyz[:,:2]*[scale,-scale]+shift).astype("f4")
    ids,bary,_=raster(uv,f,xyz[:,2].astype("f4"),width,height)
    visible=ids>=0
    idx=ids[visible];tri=f[idx];w=bary[visible]
    point=np.einsum("ni,nij->nj",w,v[tri])
    normal=unit(np.einsum("ni,nij->nj",w,mesh["n"][tri]))
    mat=mesh["m"][idx];color=np.einsum("ni,nij->nj",w,mesh["c"][tri])
    texuv=np.einsum("ni,nij->nj",w,mesh["uv"][tri])
    hair=np.zeros(len(idx),bool)
    for k,(part,is_hair,texture,col) in enumerate(mesh["parts"]):
        which=mat==k
        if is_hair:
            hair|=which
        if texture is not None and which.any():
            h,ww=texture.shape[:2]
            rgb=sample(texture,texuv[which]*[ww-1,h-1]).astype("f4")/255
            color[which]*=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    if neutral:
        color[hair]=[.45,.40,.32]
    key=unit(np.array([-.84,.36,.37]) if raking else np.array([-.42,.62,.66]))
    light=key@rot
    fill=unit(np.array([.72,.32,.64]))@rot
    frontal=rot[2]
    exposure=np.zeros(len(color))
    tangent=unit(np.cross(light,[0,1,0]))
    for offset in (-.09,.09):
        l=unit(light+tangent*offset)
        shadow=shadow_map(v,f,point,l)
        exposure+=.5*np.maximum(0,normal@l)*(.24+.76*shadow)
    irradiance=(.38 if raking else .46)+(.77 if raking else .71)*exposure+.19*np.maximum(0,normal@fill)
    rgb=display_rgb(np.clip(color*irradiance[:,None],0,1))
    bg=np.full((height,width,3),[31,47,47],"u1")
    bg[visible]=np.rint(rgb*255).astype("u1")
    hmask=np.zeros((height,width),bool);hmask[visible]=hair
    return Image.fromarray(bg),hmask


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--hair",type=Path,default=OUT/"hair.glb")
    args.add_argument("--face",type=Path,default=OUT.parent/"face"/"face.glb")
    args.add_argument("--output",type=Path,default=OUT)
    opts=args.parse_args()
    target=opts.output;target.mkdir(parents=True,exist_ok=True)
    (target/"geometry-check.json").write_text(json.dumps(check_hair(opts.hair),indent=2)+"\n")
    mesh=scene(opts.hair,opts.face)
    _,_,views=frames()
    by={c.name:c for c in views}
    names=("clay-reverse-0","clay-reverse-1","clay-reverse-2","clay-reverse-3","clay-right-2","clay-crown-0")
    captions=("Front","Three-quarter","Profile","Rear","Opposite profile","Crown")
    row_names=("Original clay drawings","Textured three-dimensional sculpt","Uniform hair material under raking light")
    font=ImageFont.load_default(size=17)
    board=Image.new("RGB",(len(names)*253,3*376+32),(31,47,47));draw=ImageDraw.Draw(board)
    for j,title in enumerate(row_names):
        draw.text((7,29+j*376),title,font=font,fill=(200,217,215))
    metrics={}
    for i,name in enumerate(names):
        view=by[name]
        hh,ww=view.rgb.shape[:2]
        normal,predicted=render(mesh,view.R,view.scale,view.shift,ww,hh)
        raking,_=render(mesh,view.R,view.scale,view.shift,ww,hh,True,True)
        mask=view.mask
        iou=np.count_nonzero(mask&predicted)/np.count_nonzero(mask|predicted)
        metrics[name]=dict(visible_hair_silhouette_iou=round(iou,4))
        y,x=np.where(mask)
        cx=(x.max()+x.min())*.5
        w=max((x.max()-x.min())*1.15,(y.max()-y.min())*.90)
        top=y.min()-.08*w
        bounds=(round(cx-w*.5),round(top),round(cx+w*.5),round(top+w*1.31))
        images=(Image.fromarray(view.rgb),normal,raking)
        for j,img in enumerate(images):
            cut=img.crop(bounds)
            if j==1:
                cut.save(target/(name+"-portrait.jpg"),quality=96)
            board.paste(cut.resize((253,332),Image.Resampling.LANCZOS),(i*253,j*376+56))
        draw.text((i*253+6,5),captions[i],font=font,fill="white")
    board.save(target/"contact.jpg",quality=95)
    (target/"review.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    with threadpool_limits(2):
        main()
