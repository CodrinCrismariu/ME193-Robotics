"""Fetch the pinned SemTalk CPU assets and the portable neural narrator."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import json
import shutil
import subprocess
import time
import requests

ROOT=Path(__file__).resolve().parents[1]
SOURCE_REV="2095a66d31dce3abe2a3170d64162af4ff521354"


def verify(path,item):
    if not path.is_file() or path.stat().st_size!=item["size"]:
        return False
    if "sha256" in item:
        with path.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()==item["sha256"]
    data=path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==item["git"]


def download(item):
    dest=ROOT/"assets"/item["local"]
    dest.parent.mkdir(parents=True,exist_ok=True)
    if verify(dest,item):
        return
    part=dest.with_name(dest.name+".part")
    for retry in range(4):
        try:
            offset=part.stat().st_size if part.exists() else 0
            if offset==item["size"] and verify(part,item):
                part.replace(dest)
                return
            with requests.get(item["url"],stream=True,headers={"Range":f"bytes={offset}-"} if offset else {},
                              timeout=(15,60)) as response:
                if response.status_code==416:
                    part.unlink(missing_ok=True)
                    raise OSError("Invalid partial download")
                response.raise_for_status()
                resume=bool(offset and response.status_code==206)
                if resume and not response.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                    raise OSError("Wrong HTTP range")
                with part.open("ab" if resume else "wb") as f:
                    for block in response.iter_content(2**20):
                        f.write(block)
            if not verify(part,item):
                part.unlink(missing_ok=True)
                raise ValueError(f"Unverified file {dest.name}")
            part.replace(dest)
            print("Verified",item["local"],flush=True)
            return
        except (ValueError,OSError,requests.RequestException):
            if retry==3: raise
            time.sleep(2**retry)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--voice-only",action="store_true")
    args=ap.parse_args(argv)
    root=ROOT/"assets/semtalk"
    if not args.voice_only:
        source=root/"source"
        if not source.is_dir():
            subprocess.run(["git","clone","--filter=blob:none","--no-checkout","https://github.com/Xiangyue-Zhang/SemTalk.git",str(source)],check=True)
            subprocess.run(["git","-C",str(source),"checkout","--detach",SOURCE_REV],check=True)
        if subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()!=SOURCE_REV:
            raise ValueError("The SemTalk source differs from the pinned revision.")
    files=json.loads((ROOT/"setup/performance-assets.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(download,[i for i in files if not args.voice_only or i["local"].startswith("voice/")]))
    if args.voice_only: return
    with ZipFile(root/"weights.zip") as archive:
        for info in archive.infolist():
            rel=Path(info.filename)
            if info.is_dir() or rel.parts[0]!="weights" or ".." in rel.parts: continue
            output=root/rel
            if output.exists() and output.stat().st_size==info.file_size: continue
            output.parent.mkdir(parents=True,exist_ok=True)
            tmp=output.with_suffix(".tmp")
            with archive.open(info) as source,tmp.open("wb") as f:
                shutil.copyfileobj(source,f,length=2**20)
            tmp.replace(output)
    print("SemTalk source and model files ready.",flush=True)


if __name__=="__main__":
    main()

