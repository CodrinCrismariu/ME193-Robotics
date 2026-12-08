"""Activate a prepared external instructor for future prompts after checking its actual compiled model."""
import argparse,json,os,tempfile
from pathlib import Path
import mujoco
from character.avatar import display_model
from character.external_likeness.mount import BASE


def activate(folder):
    folder=folder.resolve()
    if folder.parent!=BASE.resolve():raise ValueError(f"Choose a prepared direct subfolder of {BASE}.")
    info=json.loads((folder/"external.json").read_text(encoding="utf-8"))
    previous=os.environ.get("INSTRUCTOR_EXTERNAL_CLAY")
    source=os.environ.pop("INSTRUCTOR_CLAY_SOURCE",None)
    try:
        os.environ["INSTRUCTOR_EXTERNAL_CLAY"]=str(folder)
        model=display_model(True,style="animated")
        if mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_NUMERIC,"external_generator_geometry")<0:
            raise ValueError("The compiled display model does not contain the external generator surface.")
    finally:
        if previous is None:os.environ.pop("INSTRUCTOR_EXTERNAL_CLAY",None)
        else:os.environ["INSTRUCTOR_EXTERNAL_CLAY"]=previous
        if source is not None:os.environ["INSTRUCTOR_CLAY_SOURCE"]=source
    doc=dict(folder=folder.name,generator=info["generator"],source_sha256=info["source_sha256"])
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=BASE,suffix=".part",delete=False) as f:
        json.dump(doc,f,indent=2);tmp=Path(f.name)
    try:tmp.replace(BASE/"selected.json")
    finally:tmp.unlink(missing_ok=True)
    print(f"Selected {info['generator']} for the simulated instructor.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);activate(p.parse_args().folder)
