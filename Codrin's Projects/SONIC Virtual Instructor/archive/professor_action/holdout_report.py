"""Combine only reachable action families with zero equivalent holds across the recorded training tracks."""
import argparse
import json
from pathlib import Path

from professor_action.novel_reel import render


def combine(base):
    out=base/"unseen-final";out.mkdir(exist_ok=True)
    read=lambda p:json.loads(p.read_text(encoding="utf-8-sig"))
    reach=read(base/"geometry-holdout/reachability.json")["results"]
    trials=[];excluded={};protocol={};frozen=None
    for group in ("novel-evaluation","geometry-holdout"):
        folder=base/group
        geometry=read(folder/"training-geometry.json")
        config=read(folder/"protocol.json")
        weights=read(folder/"frozen.json")
        if frozen is not None and frozen!=weights:raise RuntimeError("Mismatched holdout checkpoint")
        frozen=weights
        for k,found in geometry["accidental_examples"].items():
            if found:excluded[k]=len(found)
        for r in read(folder/"results.json")["trials"]:
            k=r["target"]
            if k in excluded or not reach[k]["geometrically_reachable"]:continue
            protocol[k]=config["objectives"][k]
            trials.append(dict(r,capture="../"+group+"/board/"+r["label"]))
    result=dict(passed=sum(r["passed"] for r in trials),total=len(trials),families=len(protocol),hold_seconds=.28,
                criteria=protocol,source_clips_screened=geometry["clips"],excluded_incidental_training_poses=excluded,
                reachable=reach,frozen_motion_weights=frozen,scope="Project fine-tuning sources, sampled at their recorded rates. Upstream proprietary or unlabeled pretraining is unknown.",trials=trials)
    (out/"results.json").write_text(json.dumps(result,indent=2))
    render(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("base",type=Path);combine(p.parse_args().base)

