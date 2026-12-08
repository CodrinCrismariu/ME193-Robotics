"""Estimate camera-space surface normals from the nine clay references with Marigold."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MODEL = "prs-eth/marigold-normals-v1-1"
REVISION = "09cfdd258cb281fa006cf1afcd2284376d16687d"
WEIGHTS = ROOT / "assets/worldmodel/marigold-normals"
PRIVATE = ROOT / "assets/likeness/private"


def fetch():
    import requests
    from setup.fetch_performance import download
    repo = requests.get(f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true",timeout=30)
    repo.raise_for_status()
    jobs=[]
    for entry in repo.json()["siblings"]:
        name=entry["rfilename"]
        if not (name.endswith((".json",".txt",".fp16.safetensors")) or name in ("README.md","LICENSE")):
            continue
        job=dict(url=f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}",
                 size=entry["size"],local="worldmodel/marigold-normals/"+name)
        if entry.get("lfs"):
            job["sha256"]=entry["lfs"]["sha256"]
        else:
            job["git"]=entry["blobId"]
        jobs.append(job)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download,jobs))


def predict(names, resolution, steps, threads):
    import torch
    from diffusers import MarigoldNormalsPipeline
    from time import perf_counter
    torch.set_num_threads(threads)
    pipe=MarigoldNormalsPipeline.from_pretrained(str(WEIGHTS),variant="fp16",torch_dtype=torch.float32,
                                                use_safetensors=True,local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    guides=PRIVATE/"stylized/image-reconstruction/views"
    output=PRIVATE/"clay-portrait/normals"
    output.mkdir(parents=True,exist_ok=True)
    for name in names:
        src=guides/(name+".npz")
        target=output/(name+".npz")
        if target.exists():
            with np.load(target) as saved:
                if int(saved["resolution"])==resolution and int(saved["steps"])==steps:
                    continue
        with np.load(src) as data:
            rgb=Image.fromarray(data["rgb"]).convert("RGB")
        started=perf_counter()
        with torch.inference_mode():
            result=pipe(rgb,num_inference_steps=steps,ensemble_size=1,processing_resolution=resolution,
                        match_input_resolution=True,output_type="np",generator=torch.Generator().manual_seed(193))
        normal=np.asarray(result.prediction)[0].astype("f4")
        if normal.shape[:2]!= (rgb.height,rgb.width) or normal.shape[2]!=3 or not np.isfinite(normal).all():
            raise ValueError(f"Invalid prediction for {name}: {normal.shape}")
        normal/=np.maximum(.000001,np.linalg.norm(normal,axis=-1,keepdims=True))
        np.savez_compressed(target,normal=normal.astype("f2"),resolution=resolution,steps=steps)
        Image.fromarray(np.rint((.5+.5*normal).clip(0,1)*255).astype("u1")).save(output/(name+".png"))
        print(f"{name}: {perf_counter()-started:.1f}s, {normal.shape}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--views",nargs="+")
    p.add_argument("--resolution",type=int,default=624)
    p.add_argument("--steps",type=int,default=3)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    if args.fetch:
        fetch()
    if args.views:
        predict(args.views,args.resolution,args.steps,args.threads)

