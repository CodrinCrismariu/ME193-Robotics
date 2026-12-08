"""Fetch the pinned, checked ARKit captures paired with the project's local BEAT2 recordings."""
import hashlib
from pathlib import Path
import tempfile
import requests
from character.stylized.sculpt import OUT

BASE="https://huggingface.co/datasets/prateek-0-gupta/beat-audio2blendshape/resolve/427aa8f5458f2da780f3e6c614d5e76d1305a874/"
FILES={
    "face_names.json":"9725a33fc3317c24916a7b35477ffc6d6421aba56ecd0a0b92df5289c168153f",
    "data/train-00000-of-00008.parquet":"c9be49095beebb937e8e7255c1b5f3c6699f46769596020747b993f4804c8291",
    "data/train-00001-of-00008.parquet":"2bcce54ff43205cc1ad512b9828a0c9da01931a0adfd55e9e21af2a788ab2396",
    "data/validation-00000-of-00001.parquet":"66bd2c0d6b8a252c9cf56190ebc104f3f433ee7e2a8a9ff57c9600827e09f888",
}
def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()
def main():
    dest=OUT/"training-cache";dest.mkdir(parents=True,exist_ok=True)
    for remote,sha in FILES.items():
        target=dest/Path(remote).name
        if target.exists() and checksum(target)==sha:continue
        with tempfile.NamedTemporaryFile(dir=dest,delete=False) as out:
            tmp=Path(out.name)
            try:
                with requests.get(BASE+remote,stream=True,timeout=(20,120)) as response:
                    response.raise_for_status()
                    for chunk in response.iter_content(2**20):out.write(chunk)
            except BaseException:
                out.close();tmp.unlink(missing_ok=True);raise
        try:
            if checksum(tmp)!=sha:raise RuntimeError("Checksum differs for "+remote)
            tmp.replace(target)
        finally:tmp.unlink(missing_ok=True)
if __name__=="__main__":main()

