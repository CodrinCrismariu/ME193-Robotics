"""Infer a new TripoSR field from one clay portrait and extract its colored density isosurface."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
import trimesh
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from omegaconf import OmegaConf
from tripo_clay.orientation import outward_faces
from tripo_clay.fetch import ROOT,WEIGHTS,SOURCE,MODEL_HASH,MODEL_REV,CODE_REV,adjust_cpu

OUT=ROOT/"assets/likeness/private/triposr"
GUIDE=ROOT/"assets/likeness/private/generated-angles/clay-reverse.png"

def foreground(panel,ratio=.86):
    rgb=np.asarray(Image.open(GUIDE).convert("RGB"))
    H,W=rgb.shape[:2];pic=rgb[:,round(panel*W/4):round((panel+1)*W/4)].copy()
    r,g,b=pic.astype(np.float32).transpose(2,0,1)
    # Preserve the full hair silhouette. The dark blue/teal stage and polo fabric stay outside the alpha.
    mask=(r>1.025*g)&(r>1.05*b)&(r>37)
    mask[round(H*.728):]=0
    cc,n=ndi.label(ndi.binary_closing(mask,iterations=2));sizes=np.bincount(cc.ravel());sizes[0]=0
    mask=ndi.binary_fill_holes(cc==sizes.argmax())
    soft=cv2.GaussianBlur(mask.astype('f4'),(0,0),.72)
    y,x=np.nonzero(mask);y0,y1=y.min(),y.max()+1;x0,x1=x.min(),x.max()+1
    crop=pic[y0:y1,x0:x1]*soft[y0:y1,x0:x1,None]+127.5*(1-soft[y0:y1,x0:x1,None])
    n=round(max(crop.shape[:2])/ratio);canvas=np.full((n,n,3),127.5,dtype="f4")
    a,b=(n-crop.shape[0])//2,(n-crop.shape[1])//2;canvas[a:a+crop.shape[0],b:b+crop.shape[1]]=crop
    return Image.fromarray(np.uint8(np.clip(canvas,0,255))),pic,mask

def run(a):
    if not (WEIGHTS/"model.ckpt").is_file():raise FileNotFoundError("Run python -m tripo_clay.fetch first.")
    adjust_cpu();sys.path.insert(0,str(SOURCE))
    from tsr.system import TSR
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    torch.manual_seed(0);dst=OUT/("front" if a.panel==0 else "three-quarter");dst.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    cfg=OmegaConf.load(WEIGHTS/"config.yaml");OmegaConf.resolve(cfg);cfg.image_tokenizer.pretrained_model_name_or_path=str(WEIGHTS/"dino-config.json")
    im,panel,alpha=foreground(a.panel);im.save(dst/"network-input.png")
    codepath=dst/"learned-triplane.pt"
    model=TSR(cfg)
    values=torch.load(WEIGHTS/"model.ckpt",map_location="cpu",weights_only=True,mmap=True)
    model.load_state_dict(values,strict=True,assign=True);model.eval();del values
    model.renderer.set_chunk_size(8192)
    print("Loaded real released TripoSR model",round(time.monotonic()-t0,1),"s",flush=True)
    with torch.inference_mode():
        if codepath.exists():
            cached=torch.load(codepath,map_location="cpu",weights_only=True)
            scene=cached["triplane"] if cached["input_sha256"]==hashlib.sha256(im.tobytes()).hexdigest() else None
        else:scene=None
        if scene is None:
            scene=model([im],device="cpu")[0]
            torch.save({"triplane":scene,"input_sha256":hashlib.sha256(im.tobytes()).hexdigest()},codepath)
        te=time.monotonic();print("Learned image embedding and triplane",scene.shape,round(te-t0,1),"s",flush=True)
        radius=float(model.renderer.cfg.radius);n=a.resolution;threshold=25.
        axis=torch.linspace(-radius,radius,n);y,z=torch.meshgrid(axis,axis,indexing="ij");yz=torch.column_stack((y.ravel(),z.ravel()))
        volume=np.empty((n,n,n),"f4")
        for i in range(n):
            q=torch.cat((torch.full((len(yz),1),axis[i]),yz),axis=1)
            density=model.renderer.query_triplane(model.decoder,q.contiguous(),scene)["density_act"].detach().numpy()
            volume[i]=density.reshape(n,n)
            if (i+1)%48==0:print("Decoded density",i+1,"/",n,round(time.monotonic()-te,1),"s",flush=True)
        v,f,_,_=marching_cubes(volume,level=threshold);v=(v/(n-1)*2-1)*radius
        c=model.renderer.query_triplane(model.decoder,torch.from_numpy(np.ascontiguousarray(v)),scene)["color"].detach().numpy()
    f=outward_faces(v,f)
    mesh=trimesh.Trimesh(vertices=v,faces=f,vertex_colors=np.clip(c*255,0,255).astype("u1"),process=False)
    # Axis conversion only. The network's scanner frame uses +X towards the camera, +Z up.
    native=mesh.copy();native.export(dst/"learned-native.ply")
    np.savez_compressed(dst/"surface-for-uv.npz",v=v.astype("f4"),f=f.astype("i4"))
    mesh.apply_transform(np.array([[0,1,0,0],[0,0,1,0],[1,0,0,0],[0,0,0,1.]]))
    mesh.export(dst/"learned-head.glb")
    report=dict(method="TripoSR neural triplane and learned density/RGB decoder",model="stabilityai/TripoSR",model_revision=MODEL_REV,code_revision=CODE_REV,
                checkpoint_sha256=MODEL_HASH,reference=GUIDE.name,source_panel=a.panel,input_sha256=hashlib.sha256(im.tobytes()).hexdigest(),
                vertex_colors="predicted by the network",image_encoder_size=512,cubic_grid=n,isosurface_density=threshold,
                vertices=len(mesh.vertices),triangles=len(mesh.faces),local_only=True,rigged=False,inference_seconds=round(time.monotonic()-t0,2))
    (dst/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(report,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--panel",type=int,choices=[0,1],default=0);p.add_argument("--threads",type=int,default=4);p.add_argument("--resolution",type=int,default=224)
    run(p.parse_args())

