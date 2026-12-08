"""Screen fine-tuning motions for accidental examples of the held-out geometries."""
import argparse
from collections import Counter
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

from professor_action.novel_eval import Landmarks,pose_margins
from sonic import ROOT,ASSETS


def tracks():
    data=ROOT/"data/professor-action"
    for entry in json.loads((ASSETS/"beat2/manifest.json").read_text()):
        if entry["split"]!="train":continue
        with np.load(ROOT/"data/action-head-fullbody"/(entry["id"]+".npz")) as arc:
            joints=arc["joints"].astype("f4")
        q=np.zeros((len(joints),36));q[:,3]=1;q[:,7:]=joints
        yield "BEAT2 retarget",entry["id"],12.5,q
    for f in sorted((data/"kimodo-validated").glob("*.npz")):
        with np.load(f) as arc:yield "Kimodo validated",f.stem,50.,arc["pose"]
    subset={int(f.stem.split("-")[-1]) for f in (data/"actions").glob("public-*.npz")}
    for f in (ASSETS/"kimodo/data/chunk-000").glob("file-*.parquet"):
        t=pq.read_table(f,columns=["episode_index","observation.state"])
        ids=t["episode_index"].to_numpy()
        x=t["observation.state"].combine_chunks().flatten().to_numpy().reshape(-1,65)[:,:36]
        for i in set(ids)&subset:yield "public G1",str(i),50.,x[ids==i]
    from prepare_motion import reflected
    for name in ("high","handshake"):
        with np.load(ROOT/"runs/professor-action"/(name+"-oracle.npz")) as arc:q=arc["reference"]
        for side,pose in [("left",reflected(q)),("right",q)]:yield "CMU",name+"-"+side,50.,pose


def scan(root):
    spec=json.loads((root/"protocol.json").read_text(encoding="utf-8-sig"))
    best={k:[] for k in spec["families"]};counts=Counter()
    geom=Landmarks()
    for family,label,fps,track in tracks():
        counts[family]+=1
        margins=pose_margins(np.stack([geom.features(q) for q in track]))
        for key in best:
            margin=margins[key]
            pos=np.flatnonzero(margin>=0.)
            duration=max((len(i) for i in np.split(pos,np.flatnonzero(np.diff(pos)!=1)+1)),default=0)/fps
            if duration>=.28:best[key].append(dict(source=family,clip=label,seconds=round(duration,3)))
    result=dict(clips=dict(counts),geometry="Same local palm tests and 280 ms holds as the frozen evaluation. BEAT2 uses its 12.5 Hz retargeted tracks.",accidental_examples=best)
    (root/"training-geometry.json").write_text(json.dumps(result,indent=2))
    print(dict(counts),{k:len(v) for k,v in best.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);scan(p.parse_args().root)

