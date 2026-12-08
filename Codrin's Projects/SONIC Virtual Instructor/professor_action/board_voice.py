"""Run an isolated tuned voice in the actual Uno Pocket binary and measure its output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import wave

import numpy as np
from head_display.pocket import Pocket,hashfile

def smoke(args):
    root=args.home.resolve();bundle=root/"models"/args.bundle
    model=bundle/"model.safetensors"
    if model.is_symlink() or not model.is_file():raise ValueError("Expected the staged student checkpoint")
    stock=root/"models"/f"pocket-{args.size}m"
    cfg=(stock/"config.yaml").read_text()
    cfg=re.sub(r"(?m)^weights_path:.*$",lambda m:"weights_path: "+str(model),cfg)
    config=bundle/"config.yaml";config.write_text(cfg)
    sha=hashfile(model)
    ref=args.reference.resolve() if args.reference else root/"private/reference.wav"
    reference_sha=hashfile(ref)
    state=bundle/("benchmark-state-"+reference_sha[:16]+".safetensors")
    subprocess.run([str(root/"bin/pocket-3.3/pocket-tts"),"export-voice","--config",str(config),str(ref),str(state)],
        check=True,env={**os.environ,"RAYON_NUM_THREADS":"2","OMP_NUM_THREADS":"2"},timeout=150)
    state.chmod(0o600)
    tts=Pocket(root,args.size,config,state)
    out=root/"runs"/"professor-action"/(args.label or args.bundle);out.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(s) for s in args.lines.read_text().splitlines()][:args.limit]
    results=[]
    try:
        tts.start()
        for row in rows:
            target=out/(row["id"]+".wav");meta=target.with_suffix(".json")
            if target.exists() and meta.exists() and (old:=json.loads(meta.read_text())).get("checkpoint_sha256")==sha and old.get("reference_sha256")==reference_sha:
                results.append(json.loads(meta.read_text()));continue
            t0=time.monotonic();onset=[]
            def audio(rate,raw):
                if not onset:
                    s=np.abs(np.frombuffer(raw,dtype="<i2").astype(np.float32))
                    if s.max()>250:onset.append(time.monotonic()-t0)
            samples,sr=tts.synthesize(row["text"],audio)
            if not onset or not len(samples):raise ValueError("No audible student output")
            with wave.open(str(target),"wb") as f:
                f.setparams((1,2,sr,0,"NONE","not compressed"));f.writeframes(samples.astype("<i2").tobytes())
            result=dict(**row,checkpoint_sha256=sha,reference_sha256=reference_sha,seconds=len(samples)/sr,
                        synth_wall_s=time.monotonic()-t0,first_audible_pcm_s=onset[0],rate=sr)
            meta.write_text(json.dumps(result));results.append(result)
            print(row["id"],round(onset[0],3),round(result["seconds"],2),flush=True)
    finally:tts.close()
    (out/"timings.json").write_text(json.dumps(results,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--home",type=Path,default=Path("."))
    p.add_argument("--size",type=int,required=True,choices=[2,7]);p.add_argument("--bundle",required=True)
    p.add_argument("--lines",type=Path,required=True);p.add_argument("--limit",type=int,default=30)
    p.add_argument("--label")
    p.add_argument("--reference",type=Path);smoke(p.parse_args())

