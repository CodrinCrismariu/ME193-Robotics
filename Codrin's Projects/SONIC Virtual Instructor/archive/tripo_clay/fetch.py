"""Download TripoSR's pinned upstream code, checkpoint and DINO architecture description."""
import hashlib
import io
from pathlib import Path
import zipfile
import requests

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/"assets/reconstruction/triposr"
SOURCE=WEIGHTS/"source"
CODE_REV="107cefdc244c39106fa830359024f6a2f1c78871"
MODEL_REV="5b521936b01fbe1890f6f9baed0254ab6351c04a"
MODEL_HASH="429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee"
DINO_REV="f205d5d8e640a89a2b8ef0369670dfc37cc07fc2"

def adjust_cpu():
    # Keep all network layers/weights intact. These two libraries only implement optional preprocessing/export.
    util=SOURCE/"tsr/utils.py"
    code=util.read_text(encoding="utf-8")
    if "\nimport rembg\n" in code:
        util.write_text(code.replace("\nimport rembg\n","\n").replace("        image = rembg.remove","        import rembg\n        image = rembg.remove"),encoding="utf-8")
    iso=SOURCE/"tsr/models/isosurface.py";code=iso.read_text(encoding="utf-8")
    if "\nfrom torchmcubes import marching_cubes\n" in code:
        cpu="""try:
    from torchmcubes import marching_cubes
except ImportError:
    def marching_cubes(volume, threshold):
        from skimage.measure import marching_cubes as cpu_marching_cubes
        v, f, _, _ = cpu_marching_cubes(volume.detach().cpu().numpy(), level=threshold)
        return torch.from_numpy(np.ascontiguousarray(v[:, [2,1,0]])), torch.from_numpy(np.ascontiguousarray(f))
"""
        iso.write_text(code.replace("from torchmcubes import marching_cubes\n",cpu),encoding="utf-8")
    # Use the exact local encoder config. Its trained DINO encoder weights are inside model.ckpt.
    tok=SOURCE/"tsr/models/tokenizers/image.py";code=tok.read_text(encoding="utf-8")
    remote='''hf_hub_download(
                    repo_id=self.cfg.pretrained_model_name_or_path,
                    filename="config.json",
                )'''
    if remote in code:tok.write_text(code.replace(remote,"self.cfg.pretrained_model_name_or_path"),encoding="utf-8")

def main():
    SOURCE.mkdir(parents=True,exist_ok=True)
    if not (SOURCE/"tsr/system.py").is_file():
        z=requests.get("https://codeload.github.com/VAST-AI-Research/TripoSR/zip/"+CODE_REV,timeout=60);z.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(z.content)) as archive:
            for n in archive.namelist():
                rel=Path(*Path(n).parts[1:])
                if n.endswith("/") or not (n.endswith(".py") or rel.name in ["LICENSE","README.md","requirements.txt"]):continue
                dest=(SOURCE/rel).resolve()
                if SOURCE.resolve() not in dest.parents:raise ValueError("Unexpected source path")
                dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(archive.read(n))
    for remote,name,sha in ((f"https://huggingface.co/stabilityai/TripoSR/resolve/{MODEL_REV}/model.ckpt","model.ckpt",MODEL_HASH),
                            (f"https://huggingface.co/stabilityai/TripoSR/resolve/{MODEL_REV}/config.yaml","config.yaml",None),
                            (f"https://huggingface.co/facebook/dino-vitb16/resolve/{DINO_REV}/config.json","dino-config.json",None)):
        dst=WEIGHTS/name
        if dst.exists():
            if not sha:continue
            with dst.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()==sha:continue
        tmp=dst.with_suffix(dst.suffix+".part")
        with requests.get(remote,stream=True,timeout=(15,90)) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(2**20):f.write(chunk)
        if sha:
            with tmp.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=sha:raise RuntimeError("TripoSR checkpoint digest differs.")
        tmp.replace(dst)
    adjust_cpu()

if __name__=="__main__":main()

