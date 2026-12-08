"""Recover an independent head surface from four approved character views with Hunyuan3D-2mv."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes
import torch
import trimesh
import yaml
from accelerate import init_empty_weights
from safetensors import safe_open

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/"assets/worldmodel/Hunyuan3D-2"
WEIGHTS=ROOT/"assets/worldmodel/hunyuan-weights/hunyuan3d-dit-v2-mv-turbo"
REVISION="f8db63096c8282cb27354314d896feba5ba6ff8a"
VIEWS=(("front",0),("left",2),("back",3),("right",4))


def latent_cache(folder,steps):
    # A new set of references in the same folder must trigger a new reconstruction.
    digest=hashlib.sha256((ROOT/"hunyuan-assets.json").read_bytes())
    digest.update(f"{REVISION}:seed=193:guidance=5:steps={steps}".encode())
    for label,index in VIEWS:
        digest.update(label.encode())
        digest.update(hashlib.sha256((folder/f"cutout-{index}.png").read_bytes()).digest())
    return folder/f"hunyuan-{steps}step-{digest.hexdigest()[:20]}-latent.npy"


def fetch_models():
    from fetch_performance import download

    SOURCE.parent.mkdir(parents=True,exist_ok=True)
    if not SOURCE.exists():
        subprocess.run(["git","clone","--filter=blob:none","--no-checkout",
                        "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git",str(SOURCE)],check=True)
        subprocess.run(["git","-C",str(SOURCE),"checkout","--detach",REVISION],check=True)
    active=subprocess.check_output(["git","-C",str(SOURCE),"rev-parse","HEAD"],text=True).strip()
    if active!=REVISION:
        raise ValueError(f"The Hunyuan working copy must be at {REVISION}, found {active}")
    for target in json.loads((ROOT/"hunyuan-assets.json").read_text()):
        download(target)


def component(name,config,factory):
    # Load one inference stage at a time on the 32 GB laptop.
    with init_empty_weights(include_buffers=False):
        module=factory(config[name])
    if name=="vae":
        # Tencent's shape-generation checkpoint ships the decoder weights. The
        # encoder and its pre-KL projection are used only to train on point clouds.
        del module.encoder, module.pre_kl
    needed=module.state_dict()
    values={}
    prefix=name+"."
    with safe_open(str(WEIGHTS/"model.fp16.safetensors"),framework="pt",device="cpu") as f:
        for key in f.keys():
            local=key.removeprefix(prefix)
            if key.startswith(prefix) and local in needed:
                t=f.get_tensor(key)
                values[local]=t.float() if t.is_floating_point() else t
    missing=sorted(set(needed)-values.keys())
    if missing:
        raise ValueError(f"Missing {name} inference tensors: {missing[:5]}")
    module.load_state_dict(values,assign=True)
    print("Loaded",name,flush=True)
    return module.eval()


def shape_latent(folder,cfg,steps,api):
    pipeline=api.Hunyuan3DDiTFlowMatchingPipeline.__new__(api.Hunyuan3DDiTFlowMatchingPipeline)
    pipeline.image_processor=api.instantiate_from_config(cfg["image_processor"])
    views={name:Image.open(folder/f"cutout-{i}.png").convert("RGBA") for name,i in VIEWS}
    inputs=pipeline.prepare_image(views)
    encoder=component("conditioner",cfg,api.instantiate_from_config)
    cond=encoder(**inputs)
    del encoder
    gc.collect()
    model=component("model",cfg,api.instantiate_from_config)
    scheduler=api.instantiate_from_config(cfg["scheduler"])
    times,_=api.retrieve_timesteps(scheduler,steps,"cpu",sigmas=np.linspace(0,1,steps))
    dims=cfg["vae"]["params"]
    rng=torch.Generator(device="cpu").manual_seed(193)
    latent=torch.randn((1,dims["num_latents"],dims["embed_dim"]),generator=rng)*getattr(scheduler,"init_noise_sigma",1.)
    guidance=torch.tensor([5.],dtype=latent.dtype)
    for step,t in enumerate(times,1):
        out=model(latent,t.reshape(1).float()/scheduler.config.num_train_timesteps,cond,guidance=guidance)
        latent=scheduler.step(out,t,latent).prev_sample
        print("Shape diffusion",step,"of",steps,flush=True)
    return latent


def surface_grids(vae,latent,levels,batch):
    latents=vae(latent/vae.scale_factor)
    attention=vae.geo_decoder.cross_attn_decoder.attn
    attention.data=None
    attention.kv_cache=True
    grid=None
    for level in levels:
        if grid is None:
            grid=np.zeros((level+1,)*3,np.float32)
            query=np.ones_like(grid,dtype=bool)
        else:
            # Refine a one-coarse-cell shell around each sign change. Constant far-field
            # samples come from the preceding learned signed field.
            old=grid
            rng=np.arange(level+1,dtype=np.float32)*((old.shape[0]-1)/level)
            coords=np.array(np.meshgrid(rng,rng,rng,indexing="ij"))
            grid=ndimage.map_coordinates(old,coords,order=1,mode="nearest")
            positive=grid>0
            query=ndimage.maximum_filter(positive,size=7)!=ndimage.minimum_filter(positive,size=7)
        cells=np.column_stack(np.nonzero(query))
        print("Density queries at resolution",level,":",len(cells),flush=True)
        for i in range(0,len(cells),batch):
            pts=cells[i:i+batch]
            xyz=torch.from_numpy((pts.astype("f4")/level-.5)*2.02)
            field=vae.geo_decoder(queries=xyz[None],latents=latents)
            grid[tuple(pts.T)]=field.flatten().numpy()
        yield level,grid


def export_surface(density,level,path):
    verts,faces,_,_=marching_cubes(density,level=0.)
    mesh=trimesh.Trimesh(verts/level*2.02-1.01,faces,process=True)
    if mesh.volume<0:
        mesh.invert()
    if not np.isfinite(mesh.vertices).all() or len(mesh.faces)==0:
        raise ValueError("No finite surface recovered from the shape decoder")
    # glTF viewers otherwise use flat shading for a primitive without normals.
    path.write_bytes(trimesh.exchange.gltf.export_glb(mesh,include_normals=True))
    return mesh


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,
                        default=ROOT/"assets/likeness/private/world-study/clay-guides")
    parser.add_argument("--fetch",action="store_true",help="Fetch and verify upstream code and pretrained weights")
    parser.add_argument("--steps",type=int,default=5)
    parser.add_argument("--resolution",type=int,default=128,choices=(64,128,256))
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    if args.fetch:
        fetch_models()
        return
    torch.set_num_threads(args.threads)
    sys.path.insert(0,str(SOURCE))
    from hy3dgen.shapegen import pipelines
    cfg=yaml.safe_load((WEIGHTS/"config.yaml").read_text())
    cache=latent_cache(args.folder,args.steps)
    if cache.is_file():
        latent=torch.from_numpy(np.load(cache,allow_pickle=False))
        print("Using saved diffusion output",cache.name,flush=True)
    else:
        latent=shape_latent(args.folder,cfg,args.steps,pipelines)
        with tempfile.NamedTemporaryFile(dir=cache.parent,suffix=".part",delete=False) as f:
            draft=Path(f.name)
            try:
                np.save(f,latent.numpy(),allow_pickle=False)
            except BaseException:
                f.close()
                draft.unlink(missing_ok=True)
                raise
        try:
            draft.replace(cache)
        finally:
            draft.unlink(missing_ok=True)
    gc.collect()
    vae=component("vae",cfg,pipelines.instantiate_from_config)
    levels=[v for v in (32,64,128,256) if v<=args.resolution]
    for level,density in surface_grids(vae,latent,levels,2048):
        if level==args.resolution:
            mesh=export_surface(density,level,args.folder/"hunyuan-shape.glb")
        else:
            export_surface(density,level,args.folder/f"hunyuan-preview-{level}.glb")
    (args.folder/"hunyuan-shape.json").write_text(json.dumps(dict(model="Hunyuan3D-2mv Turbo",
        denoising_steps=args.steps,resolution=args.resolution,triangles=len(mesh.faces),vertices=len(mesh.vertices),
        inputs=["front","left","back","right"],material="untextured geometry",source="https://github.com/Tencent-Hunyuan/Hunyuan3D-2"),indent=2))
    print("Mesh",len(mesh.faces),"triangles",flush=True)


if __name__=="__main__":
    main()

