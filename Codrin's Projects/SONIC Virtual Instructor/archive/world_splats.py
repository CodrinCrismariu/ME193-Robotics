"""Run the inference branch of FaceLift's trained GS-LRM and save a 3D Gaussian PLY on CPU."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import torch
import torch.nn.functional as F
from einops import rearrange
from easydict import EasyDict
import yaml

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "assets/worldmodel/FaceLift"
WEIGHTS = ROOT / "assets/worldmodel/weights/gslrm"


def camera_parameters(size):
    frames = json.loads((SOURCE/"utils_folder/opencv_cameras.json").read_text())["frames"]
    cameras = [frames[i] for i in (2,1,0,5,4,3)]
    intrinsics = np.array([[c[key] for key in ("fx","fy","cx","cy")] for c in cameras], np.float32) * size/512
    cameras_world = np.linalg.inv(np.array([c["w2c"] for c in cameras],np.float32))
    return torch.from_numpy(intrinsics)[None], torch.from_numpy(cameras_world)[None]


def decode_views(paths, size):
    """The release uses six camera-tagged images and custom Plücker ray conditioning."""
    sys.path.insert(0,str(SOURCE))
    from gslrm.model.transform_data import TransformInput
    config = EasyDict(yaml.safe_load((SOURCE/"configs/gslrm.yaml").read_text()))
    network = config.model
    patch = network.image_tokenizer.patch_size
    if size % patch:
        raise ValueError(f"Image size must be divisible by {patch}")
    batch = np.stack([np.asarray(Image.open(p).convert("RGB").resize((size,size),Image.Resampling.LANCZOS)) for p in paths])
    rgb = torch.from_numpy(batch).float().permute(0,3,1,2)[None]/255
    intrinsic, c2w = camera_parameters(size)
    indices = torch.stack([torch.zeros(len(paths),dtype=torch.long), torch.arange(len(paths))],dim=-1)[None]
    data = TransformInput(config)(EasyDict(image=rgb,c2w=c2w,fxfycxcy=intrinsic,index=indices))
    nearest_depth = -(data.ray_o*data.ray_d).sum(2,keepdim=True)
    nearest = data.ray_o + nearest_depth*data.ray_d
    posed = torch.cat((2*rgb-1,data.ray_d,nearest),dim=2)
    pixels = rearrange(posed, "b v c (h p) (w q) -> b (v h w) (p q c)",p=patch,q=patch)

    # Reuse every inference tensor in the authors' checkpoint. The upstream renderer
    # and training losses import CUDA rasterizers. PyTorch SDPA runs the same
    # 24 pre-norm attention blocks here without importing the training modules.
    checkpoint = torch.load(next(WEIGHTS.rglob("*.pt")),map_location="cpu",mmap=True,weights_only=True)
    weights = {k:v for k,v in checkpoint["model"].items() if not k.startswith("loss_calculator.")}
    del checkpoint
    def linear(x, key):
        return F.linear(x,weights[key+".weight"])
    def norm(x, key):
        return F.layer_norm(x,(x.shape[-1],),weights[key+".weight"])
    image_tokens = linear(pixels,"patch_embedder.1")
    global_tokens = weights["gaussian_position_embeddings"][None]
    tokens = norm(torch.cat((global_tokens,image_tokens),1),"input_layer_norm")
    head = network.transformer.d_head
    for layer in range(network.transformer.n_layer):
        base = "transformer_layers."+str(layer)+"."
        query,key,value = linear(norm(tokens,base+"norm1"),base+"attn.to_qkv").chunk(3,dim=-1)
        q,k,v = [rearrange(t,"b n (h d) -> b h n d",d=head) for t in (query,key,value)]
        att = F.scaled_dot_product_attention(q,k,v)
        tokens = tokens + linear(rearrange(att,"b h n d -> b n (h d)"),base+"attn.fc")
        mlp = F.gelu(linear(norm(tokens,base+"norm2"),base+"mlp.mlp.0"))
        tokens = tokens + linear(mlp,base+"mlp.mlp.2")
        if (layer+1)%6==0:
            print("Transformer blocks",layer+1,"of",network.transformer.n_layer,flush=True)

    split = global_tokens.shape[1]
    special = linear(norm(tokens[:,:split],"gaussian_upsampler.layernorm"),"gaussian_upsampler.linear")
    dense = linear(norm(tokens[:,split:],"pixel_gaussian_decoder.0"),"pixel_gaussian_decoder.1")
    dense = dense.reshape(1,-1,special.shape[-1])
    raw_xyz,sh,scale,quat,opacity = torch.cat((special,dense),1).split((3,3,3,4,1),dim=-1)
    def flatten_rays(x):
        return rearrange(x,"b v c (h p) (w q) -> b (v h w p q) c",p=patch,q=patch)
    depth = (2*raw_xyz[:,split:].mean(-1,keepdim=True).sigmoid()-1)*1.8 + flatten_rays(nearest_depth)
    xyz = torch.cat((raw_xyz[:,:split],flatten_rays(data.ray_o)+depth*flatten_rays(data.ray_d)),dim=1)
    return [x[0].cpu().numpy() for x in (xyz,sh,(scale-2.3).clamp(max=-1.2),quat,opacity-2)]


def save_ply(path, fields):
    xyz,sh,scale,quat,opacity=fields
    # Explicitly retain all visible splats. The original PLY stores log scales
    # and pre-sigmoid opacities and uses scalar-first quaternions.
    mask = opacity[:,0] > np.log(.01/.99)
    arrays = [xyz,np.zeros_like(xyz),sh,opacity,scale,quat]
    names = ["x","y","z","nx","ny","nz","f_dc_0","f_dc_1","f_dc_2","opacity",
             "scale_0","scale_1","scale_2","rot_0","rot_1","rot_2","rot_3"]
    values = np.ascontiguousarray(np.concatenate(arrays,axis=1)[mask],dtype=np.float32)
    if not np.isfinite(values).all() or not len(values):
        raise ValueError("The reconstruction produced invalid Gaussians.")
    vertices = values.view(np.dtype([(key,"<f4") for key in names])).reshape(-1)
    PlyData([PlyElement.describe(vertices,"vertex")],text=False).write(path)
    print("Visible splats",len(vertices),"of",len(xyz),flush=True)
    return len(vertices)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path,help="Output folder from world_views.py")
    p.add_argument("--size",type=int,default=192)
    p.add_argument("--threads",type=int,default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    paths = sorted(args.folder.glob("view-*.png"))
    if len(paths)==7:
        paths=paths[1:]
    if len(paths)!=6:
        raise ValueError("FaceLift requires its six generated camera views.")
    fields = decode_views(paths,args.size)
    count = save_ply(args.folder/"inferred-head.ply",fields)
    (args.folder/"reconstruction.json").write_text(json.dumps(dict(method="FaceLift GS-LRM",image_size=args.size,
        views=[p.name for p in paths],retained_gaussians=count,cloud="inferred-head.ply",rigged=False),indent=2))
    print(args.folder/"inferred-head.ply",flush=True)


if __name__=="__main__":
    main()

