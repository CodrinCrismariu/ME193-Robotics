"""Prepare approved Pocket TTS checkpoints for a local ARM64 Uno Q using a signed-in Hub account."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import tarfile

import requests
from huggingface_hub import get_token

REV="db04f0e653473e5c7333c69686ac92b7460b0c1d"
CODE="9c26eb08dcdc4b2bcec88036f0e97f55db676610"
PUBLIC="a7056f505a4a8ca72d8b5fb1440071d6f1a35739"


def fetch(url, dest, token=None, expected=None):
    if expected and dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest()==expected:
        return
    headers={"Authorization":"Bearer "+token} if token else {}
    with requests.get(url, headers=headers, stream=True, timeout=(15,120)) as response:
        response.raise_for_status()
        with dest.with_suffix(".partial").open("wb") as out:
            for chunk in response.iter_content(1<<20):
                out.write(chunk)
    tmp=dest.with_suffix(".partial")
    if expected and hashlib.sha256(tmp.read_bytes()).hexdigest()!=expected:
        raise ValueError("Checkpoint checksum mismatch")
    tmp.replace(dest)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--board-home",default="/home/arduino/sonic-instructor")
    ap.add_argument("--sizes",type=int,nargs="+",choices=[2,7,18],default=[2,7,18])
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    token=get_token()
    if not token:
        raise SystemExit("Sign in locally with huggingface_hub.login() using an approved account.")
    response=requests.get(f"https://huggingface.co/api/models/kyutai/pocket-tts/revision/{REV}",
                          params={"blobs":"true"},headers={"Authorization":"Bearer "+token},timeout=20)
    response.raise_for_status()
    files={v["rfilename"]:v for v in response.json()["siblings"]}
    def install(n):
        language=f"english_{n}m_refl_2026-10"
        path=f"languages/{language}/model.safetensors"
        target=args.out/f"pocket-{n}m"
        target.mkdir(exist_ok=True)
        fetch(f"https://huggingface.co/kyutai/pocket-tts/resolve/{REV}/{path}",target/"model.safetensors",token,files[path]["lfs"]["sha256"])
        for name in ("tokenizer.model","tokenizer.json"):
            fetch(f"https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/{PUBLIC}/languages/{language}/{name}",target/name)
        fetch(f"https://raw.githubusercontent.com/kyutai-labs/pocket-tts/{CODE}/pocket_tts/config/{language}.yaml",target/"config.yaml")
        base=f"{args.board_home}/models/pocket-{n}m"
        config=(target/"config.yaml").read_text(encoding="utf8")
        config=re.sub(r"(?m)^weights_path: .*$","weights_path: "+base+"/model.safetensors",config)
        config=re.sub(r"(?m)^(\s*tokenizer_path:) .*$",r"\1 "+base+"/tokenizer.model",config)
        (target/"config.yaml").write_text(config,encoding="utf8",newline="\n")
        print(f"Verified Pocket {n}M",flush=True)
        return target
    with ThreadPoolExecutor(max_workers=3) as pool:
        folders=list(pool.map(install,args.sizes))
    arc=args.out/"pocket-models.tar"
    with tarfile.open(arc,"w") as bundle:
        for folder in folders:
            bundle.add(folder,arcname="models/"+folder.name)
    print(arc)
if __name__=="__main__":
    main()

