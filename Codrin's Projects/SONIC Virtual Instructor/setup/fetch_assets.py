"""Download the public G1 simulation assets and the teaching motion dataset."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import requests

ROOT = Path(__file__).resolve().parents[1]
DEMO = "https://nvlabs.github.io/GEAR-SONIC/"
MOTION_REV = "3d5beac50fd7e740b9274a7c3b02a452195a9527"
DATASET = f"https://huggingface.co/datasets/cagataydev/kimodo-g1-motion-v1/resolve/{MOTION_REV}/"


LOCK = json.loads((ROOT/"setup/assets.lock.json").read_text()) if (ROOT/"setup/assets.lock.json").exists() else {}


def verify_file(path, target):
    key=target.relative_to(ROOT).as_posix()
    if key in LOCK and hashlib.sha256(path.read_bytes()).hexdigest()!=LOCK[key]:
        raise OSError(f"Checksum differs from the verified release for {key}")


def download(item):
    url, target = item
    if target.exists():
        verify_file(target,target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                with part.open("wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        output.write(chunk)
                length = response.headers.get("Content-Length")
                if length and not response.headers.get("Content-Encoding") and part.stat().st_size != int(length):
                    raise OSError(f"Incomplete download: {target}")
            verify_file(part,target)
            part.replace(target)
            print(f"Fetched {target.name} ({target.stat().st_size:,} bytes)", flush=True)
            return target
        except (OSError, requests.RequestException):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=3, choices=range(1, 12))
    parser.add_argument("--runtime-only",action="store_true",help="Only fetch the G1 meshes, scene and SONIC decoder.")
    args = parser.parse_args()
    assets = ROOT / "assets"
    scene = download((DEMO + "assets/robot/scene.xml", assets / "robot/scene.xml"))
    files = [(DEMO + "assets/robot/meshes/" + m.attrib["file"], scene.parent / "meshes" / m.attrib["file"])
             for m in ET.parse(scene).findall(".//mesh[@file]")]
    semantic_url="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
    files.extend([(semantic_url+"onnx/model.onnx",assets/"semantics/model.onnx"),(semantic_url+"tokenizer.json",assets/"semantics/tokenizer.json")])
    if args.runtime_only:
        files.extend((DEMO+"assets/policy/"+n,assets/n) for n in ("model_encoder.onnx","model_decoder.onnx"))
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(download,files))
        return
    files += [(DEMO + "assets/policy/" + name, assets / name)
              for name in ("model_encoder.onnx", "model_decoder.onnx")]
    files += [(DEMO + "assets/motions/squat_001__A359.json", assets / "reference_squat.json")]
    paths = ["meta/tasks.parquet", "meta/info.json"]
    paths += [f"data/chunk-000/file-{i:03d}.parquet" for i in range(args.shards)]
    files += [(DATASET + path, assets / "kimodo" / path) for path in paths]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(download, files))


if __name__ == "__main__":
    main()
