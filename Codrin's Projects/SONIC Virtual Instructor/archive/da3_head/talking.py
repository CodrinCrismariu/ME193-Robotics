"""Bind the final DA3 material to an isolated G1 candidate, export its existing utterance and measure real deformations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from da3_head.fetch import ROOT

BASE = ROOT / "assets/likeness/private/da3-head/base"
LOOK = BASE / "fixed-uv/final"
BINDING = ROOT / "assets/likeness/private/external-clay/da3-base-uv"
OUTPUT = ROOT / "runs/phrasing-review/retarget/da3-base-g1"
TAKE = ROOT / "runs/phrasing-review/professor-feedback"


def prepare():
    BINDING.mkdir(parents=True,exist_ok=True)
    anchors = BINDING / "measured-surface-anchors.json"
    with np.load(LOOK/"surface-registration.npz") as archive:
        points = archive["mp_landmarks_gltf"]
        assert points.shape == (468,3) and np.isfinite(points).all()
        anchors.write_text(json.dumps({str(i):point.tolist() for i,point in enumerate(points)},indent=1),encoding="utf-8")
    # The original welded mesh gives articulation a connected lip surface. Its optional UVs
    # are supplied explicitly with the face-to-UV map, so the full material survives bone binding.
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"]="2";env["OMP_NUM_THREADS"]="2";env["MKL_NUM_THREADS"]="2"
    subprocess.run([sys.executable,"-m","external_likeness.prepare",str(BASE/"da3-aligned.glb"),
        "--generator","Depth Anything 3 Base","--front","+z","--up","+y","--keep-bust","--fit-mouth",
        "--continuous-lips","--appearance","approved-views","--anchors",str(anchors),
        "--source-detail",str(LOOK/"surface-registration.npz"),"--color-uv",str(LOOK/"surface-registration.npz"),
        "--color-image",str(LOOK/"clay-source-color.png"),"--output",str(BINDING)],env=env,cwd=ROOT,check=True)


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env["INSTRUCTOR_EXTERNAL_CLAY"]=str(BINDING)
    env["OPENBLAS_NUM_THREADS"]="2";env["OMP_NUM_THREADS"]="2";env["MKL_NUM_THREADS"]="2"
    env.pop("INSTRUCTOR_CLAY_SOURCE",None)
    glb=OUTPUT/"instructor.glb"
    for cmd in ([str(ROOT/"export_instructor.py"),str(TAKE),"--style","animated","--output",str(glb)],
                ["-m","external_likeness.verify",str(glb),str(BASE/"da3-aligned.glb"),str(BINDING),str(OUTPUT/"generator-identity.json")],
                ["-m","external_likeness.proof",str(TAKE),str(OUTPUT)]):
        subprocess.run([sys.executable,*cmd],env=env,cwd=ROOT,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("all","prepare","export"),default="all");args=parser.parse_args()
    if args.stage in ("all","prepare"):prepare()
    if args.stage in ("all","export"):run()

