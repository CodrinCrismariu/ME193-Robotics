"""Install the pinned ECHO-G release and verify its official model/encoder assets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import time
import requests

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"assets/echo_g"
SOURCE_REV="60b85fb932b124b1a2ddd0868f4917a73c383901"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def fetch(item):
    url,dest,sha=item
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and digest(dest)==sha:
        return
    part=dest.with_suffix(dest.suffix+".partial")
    for attempt in range(5):
        try:
            offset=part.stat().st_size if part.exists() else 0
            headers={"Range":f"bytes={offset}-"} if offset else {}
            with requests.get(url,headers=headers,stream=True,timeout=(12,45)) as response:
                if response.status_code==416 and part.exists() and digest(part)==sha:
                    part.replace(dest)
                    return
                response.raise_for_status()
                append=bool(offset and response.status_code==206)
                if append and not response.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                    raise OSError("Unexpected HTTP range")
                with part.open("ab" if append else "wb") as output:
                    for block in response.iter_content(2**20):
                        output.write(block)
            if digest(part)!=sha:
                part.unlink(missing_ok=True)
                raise OSError("File identity differs from the author's release")
            part.replace(dest)
            print("Verified",dest.relative_to(BASE),flush=True)
            return
        except (OSError,requests.RequestException):
            if attempt==4:
                raise
            time.sleep(2**attempt)


def main():
    source=BASE/"source"
    if not source.exists():
        subprocess.run(["git","clone","--quiet","--depth","1","--branch","v0.2.0",
                        "https://github.com/Mondo-Robotics/ECHO-G.git",str(source)],check=True)
    actual=subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()
    if actual!=SOURCE_REV:
        raise ValueError("ECHO-G source differs from the pinned release.")
    manifests=source/"manifests"
    motion=json.loads((manifests/"audio_text.json").read_text(encoding="utf-8"))
    encoders=json.loads((manifests/"condition_encoders.json").read_text(encoding="utf-8"))["encoders"]
    model=motion["hugging_face"]
    files=[(f"https://huggingface.co/{model['repo_id']}/resolve/{model['commit_sha']}/best.pt",BASE/"weights/best.pt",
            motion["checkpoint"]["sha256"])]
    for spec in encoders.values():
        base=f"https://huggingface.co/{spec['repo_id']}/resolve/{spec['revision']}/"
        files.extend((base+name,BASE/spec["local_dir"]/name,meta["sha256"]) for name,meta in spec["files"].items())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch,files))


if __name__=="__main__":
    main()

