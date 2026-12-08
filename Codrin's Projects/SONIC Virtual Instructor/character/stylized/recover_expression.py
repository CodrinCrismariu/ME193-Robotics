"""Recover the exact facial stream for archived SemTalk runs and verify every body joint."""
import argparse
import os
from pathlib import Path
import tempfile
import numpy as np
from motion.semtalk_motion import Performance,condition_path
from character.stylized.sculpt import ROOT,OUT

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directories",nargs="+",type=Path)
    a=ap.parse_args();model=Performance()
    for folder in a.directories:
        spoken=(folder/"reply.txt").read_text(encoding="utf-8").strip()
        condition=condition_path(spoken,folder/"voice.wav")
        if not condition.is_file():raise RuntimeError("No byte-identical cached utterance for "+str(folder))
        motion,_=model.decode_condition(spoken,condition)
        file=folder/"trajectory.npz"
        with np.load(file,allow_pickle=False) as source:
            record=dict(source.items())
        equal=np.array_equal(record["smplx_pose_30hz"],motion["poses"])
        t_equal=np.array_equal(record["smplx_translation_30hz"],motion["translation"])
        if not equal or not t_equal:
            raise RuntimeError(f"{folder}: exact equality failed, pose max {np.max(abs(record['smplx_pose_30hz']-motion['poses']))}, translation max {np.max(abs(record['smplx_translation_30hz']-motion['translation']))}. No archive changed.")
        if "smplx_expression_30hz" in record:
            if not np.array_equal(record["smplx_expression_30hz"],motion["expressions"]):
                raise RuntimeError("Existing expression stream differs; keep original.")
            print(folder.name,"already exact");continue
        record["smplx_expression_30hz"]=motion["expressions"].astype("f4")
        with tempfile.NamedTemporaryFile(dir=folder,suffix=".npz",delete=False) as stream:
            np.savez_compressed(stream,**record);tmp=Path(stream.name)
        try:
            with np.load(tmp) as check:
                if not all(np.array_equal(check[k],v) for k,v in record.items()):
                    raise RuntimeError("Atomic archive verification failed.")
            os.replace(tmp,file)
        finally:
            tmp.unlink(missing_ok=True)
        print(folder.name,record["smplx_expression_30hz"].shape,"bitwise-equal body and root, archive updated",flush=True)

if __name__=="__main__":main()

