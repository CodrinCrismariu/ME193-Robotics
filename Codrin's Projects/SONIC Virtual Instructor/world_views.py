"""Local FaceLift multi-view diffusion study using the released head-specific checkpoint."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "assets/worldmodel/FaceLift"
WEIGHTS = ROOT / "assets/worldmodel/weights/mvdiffusion/pipeckpts"
OUTPUT = ROOT / "assets/likeness/private/world-study"


def fetch_models():
    from concurrent.futures import ThreadPoolExecutor
    import json
    import subprocess
    from fetch_performance import download
    revision="0a9420c1480db1e22daa6dee192b76a013295992"
    SOURCE.parent.mkdir(exist_ok=True,parents=True)
    if not SOURCE.is_dir():
        subprocess.run(["git","clone","--filter=blob:none","--no-checkout","https://github.com/weijielyu/FaceLift",str(SOURCE)],check=True)
        subprocess.run(["git","-C",str(SOURCE),"checkout","--detach",revision],check=True)
    if subprocess.check_output(["git","-C",str(SOURCE),"rev-parse","HEAD"],text=True).strip()!=revision:
        raise ValueError("Local FaceLift source differs from the pinned release.")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download,json.loads((ROOT/"world-assets.json").read_text())))
    print("FaceLift source and models ready.",flush=True)


def align_head(image, marks, labels, size):
    xy = marks[:, :2].copy()
    xy[:, 1] *= -1
    lo, hi = xy.min(0), xy.max(0)
    center = (lo+hi) / 2
    ratio = 194.275 / np.mean(hi-lo) * size / 512
    target = np.array([251.833, 280.013])*size/512
    # The authors use a foreground cutout and a standard face center/size.
    alpha = np.isin(labels, [1,2,3])
    yy = np.indices(labels.shape)[0]
    alpha &= yy < hi[1] + .18*(hi[1]-lo[1])
    clean = Image.fromarray(np.where(alpha[:,:,None],np.asarray(image),255).astype(np.uint8))
    offset = center - target / ratio
    return clean.transform((size,size),Image.Transform.AFFINE,
                           (1/ratio,0,offset[0],0,1/ratio,offset[1]),
                           resample=Image.Resampling.BICUBIC,fillcolor=(255,255,255))


def attention(q,k,v,attn_bias=None):
    # FaceLift's custom processors arrange cross-view keys before this operation.
    # PyTorch's SDPA is equivalent to xFormers for these [batch*heads, time, dimension] inputs.
    if q.ndim != 3:
        raise ValueError(f"Unexpected cross-view attention shape {q.shape}")
    return F.scaled_dot_product_attention(q[:,None], k[:,None], v[:,None],
            attn_mask=attn_bias[:,None] if attn_bias is not None and attn_bias.ndim==3 else attn_bias)[:,0]


def cpu_pipeline():
    sys.path.insert(0,str(SOURCE))
    import mvdiffusion.models.transformer_mv2d_image as mv
    from mvdiffusion.models.unet_mv2d_condition import UNetMV2DConditionModel
    from diffusers.models.attention_processor import AttnProcessor2_0
    mv.xformers = SimpleNamespace(ops=SimpleNamespace(memory_efficient_attention=attention))
    path = SOURCE / "mvdiffusion/pipelines/pipeline_mvdiffusion_unclip.py"
    # The release forces a half-precision VAE input even when the VAE is on CPU.
    code = path.read_text(encoding="utf-8").replace("image_pt.to(torch.float16)","image_pt.to(self.vae.dtype)")
    import mvdiffusion.pipelines
    import types
    module = types.ModuleType("mvdiffusion.pipelines.facelift_cpu")
    module.__package__ = "mvdiffusion.pipelines"
    exec(compile(code,str(path),"exec"),module.__dict__)
    unet = UNetMV2DConditionModel.from_pretrained(WEIGHTS / "unet",torch_dtype=torch.float32)
    for name, layer in unet.named_modules():
        if isinstance(layer,mv.CustomJointAttention):
            layer.set_processor(mv.XFormersJointAttnProcessor())
        elif isinstance(layer,mv.CustomAttention):
            layer.set_processor(mv.XFormersMVAttnProcessor())
        elif hasattr(layer,"processor") and hasattr(layer,"set_processor"):
            layer.set_processor(AttnProcessor2_0())
    pipe = module.StableUnCLIPImg2ImgPipeline.from_pretrained(WEIGHTS,unet=unet,torch_dtype=torch.float32,local_files_only=True)
    pipe.vae.enable_slicing()
    return pipe


@torch.inference_mode()
def main(args):
    torch.set_num_threads(args.threads)
    view = ROOT / "assets/likeness/private/views" / args.reference
    shot = Image.open(view.parent/(args.reference+".png")).convert("RGB")
    with np.load(view.parent/(args.reference+".npz")) as entries:
        crop = align_head(shot,entries["lm"],entries["labels"],args.size)
    dest = OUTPUT / args.reference
    dest.mkdir(exist_ok=True,parents=True)
    crop.save(dest/"input.png")
    model = cpu_pipeline()
    embeds = torch.load(SOURCE/"mvdiffusion/data/fixed_prompt_embeds_6view/clr_embeds.pt",map_location="cpu",weights_only=True).float()
    rng = torch.Generator(device="cpu").manual_seed(193)
    print("Running the published multiview UNet",args.size,args.steps,flush=True)
    images = model(crop,None,height=args.size,width=args.size,prompt_embeds=embeds,guidance_scale=3.,
                   num_images_per_prompt=1,num_inference_steps=args.steps,generator=rng,eta=1.).images
    for i,img in enumerate(images):
        img.save(dest/f"view-{i}.png")
    sheet = Image.new("RGB",(args.size*len(images),args.size),"white")
    for i,img in enumerate(images):
        sheet.paste(img,(i*args.size,0))
    sheet.save(dest/"multiview.jpg")
    print(dest,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size",type=int,default=384)
    p.add_argument("--steps",type=int,default=16)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--reference",default="interview-17.15")
    p.add_argument("--fetch",action="store_true",help="Download and verify the released model files and source")
    args = p.parse_args()
    if args.fetch:
        fetch_models()
    else:
        main(args)

