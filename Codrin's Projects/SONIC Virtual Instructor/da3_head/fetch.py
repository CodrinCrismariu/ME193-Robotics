"""Download the pinned DA3-Small inference code and public checkpoint, without transmitting any input image."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from pathlib import Path
import os
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD = ROOT / "assets/reconstruction/da3"
SOURCE = DOWNLOAD / "Depth-Anything-3"
VARIANT = os.environ.get("DA3_HEAD_VARIANT", "SMALL").strip().upper()
if VARIANT not in {"SMALL", "BASE"}:
    raise ValueError("DA3_HEAD_VARIANT must be SMALL or BASE")
HF_MODEL = "depth-anything/DA3-" + VARIANT
WEIGHTS = DOWNLOAD / ("weights" if VARIANT == "SMALL" else "weights-base")
OUT = ROOT / "assets/likeness/private/da3-head"
if VARIANT == "BASE":
    OUT = OUT / "base"
SOURCE_REV = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
MODEL_REV = {"SMALL": "e08cab65ca0ec38e7826075418411ab90cab4da3", "BASE": "f4a6c9b3c95e41c82048423d3493a81ec3fa810e"}[VARIANT]
MODEL_SHA = {"SMALL": "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf", "BASE": "e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5"}[VARIANT]


def fetch_source():
    if (SOURCE / "src/depth_anything_3/model/da3.py").exists():
        return
    url = f"https://codeload.github.com/ByteDance-Seed/Depth-Anything-3/zip/{SOURCE_REV}"
    response = requests.get(url, timeout=120); response.raise_for_status()
    with zipfile.ZipFile(BytesIO(response.content)) as source:
        for member in source.infolist():
            sub = Path(*Path(member.filename).parts[1:])
            if sub.parts and (sub.parts[0] == "src" or sub.name in {"LICENSE", "README.md", "requirements.txt", "pyproject.toml"}):
                target = SOURCE / sub
                if not member.is_dir():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read(member))
    print("Acquired upstream source", SOURCE_REV, flush=True)


def fetch_weights():
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    for name in ("config.json", "model.safetensors", "README.md"):
        target = WEIGHTS / name
        if target.exists():
            if name != "model.safetensors":
                continue
            with target.open("rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() == MODEL_SHA:
                    continue
        url = f"https://huggingface.co/{HF_MODEL}/resolve/{MODEL_REV}/{name}"
        partial = target.with_suffix(target.suffix + ".partial")
        with requests.get(url, stream=True, timeout=(25, 120)) as response:
            response.raise_for_status()
            with partial.open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
        if name == "model.safetensors":
            with partial.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != MODEL_SHA:
                    raise RuntimeError("DA3-Small SHA-256 verification failed")
        partial.replace(target)
    print("Verified", HF_MODEL, MODEL_SHA, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in (pool.submit(fetch_source), pool.submit(fetch_weights)):
            result.result()

