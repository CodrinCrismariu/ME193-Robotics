"""Fetch Blender Studio's original complete CC BY 4.0 Vincent rig for a reproducible local edit."""
import argparse
import hashlib
from pathlib import Path
import tempfile

import requests


ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/"assets/likeness/private/human-base/donors/studio/vincent"
PAGE="https://studio.blender.org/characters/vincent/v1/"
URL="https://studio.blender.org/download-source/files/07/07fc1f2630bf448a96ba4d086d160fc7/07fc1f2630bf448a96ba4d086d160fc7.blend"
SHA256="4b616d0f39c1e9b7547218d481c2b3486562005b35594ab8488735d47b2b79c0"


def fetch(folder):
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"vincent.blend"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==SHA256:
        return path
    digest=hashlib.sha256()
    with requests.get(URL,stream=True,timeout=(15,120)) as reply:
        reply.raise_for_status()
        with tempfile.NamedTemporaryFile(dir=folder,prefix="vincent-",suffix=".download",delete=False) as out:
            tmp=Path(out.name)
            try:
                for chunk in reply.iter_content(512*1024):
                    digest.update(chunk);out.write(chunk)
            except BaseException:
                out.close();tmp.unlink(missing_ok=True);raise
    try:
        if digest.hexdigest()!=SHA256:raise ValueError("The download did not match the original native asset.")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__);parser.add_argument("--destination",type=Path,default=FOLDER)
    print(fetch(parser.parse_args().destination))

