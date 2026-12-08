"""Build a controlled speech–silence–speech take from two existing board-generated phrases."""
import argparse
import hashlib
import json
from concurrent.futures import Future
from math import gcd
from pathlib import Path
import threading
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from head_display.block_runtime import BlockPolicy
from motion.speech_features import Meaning


def build(root,first,second,out):
    root,out=Path(root),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    state=BlockPolicy(root/"assets/edge-motion").start(np.random.default_rng(193))
    meaning=Meaning(1)
    f=Future();f.set_result(True)
    parts=[];sounds=[];weights=[];times=[];cuts=[];t=0.;sr=24000
    for i,source in enumerate((first,second)):
        if i:
            z=state.settle(8,ending=False)
            quiet=len(z)/50
            parts.append(z);sounds.append(np.zeros(round(sr*quiet),"f4"))
            clock=t+np.arange(round(quiet*25))/25
            times.extend(clock);weights.extend(np.zeros((len(clock),9)))
            cuts.append(["Quiet",t,t+quiet]);t+=quiet
        src=Path(source)
        text=json.loads((src/"voice.json").read_text())["spoken_text"]
        samples,rate=sf.read(src/"voice.wav",dtype="float32")
        g=gcd(sr,rate);samples=resample_poly(samples,sr//g,rate//g);duration=len(samples)/sr
        parts.append(state.phrase(text,meaning,src,f,lambda:None,threading.Event()))
        sounds.append(samples)
        face=json.loads((src/"face.json").read_text())
        clock=np.arange(len(face["weights"]))/face["fps"]
        keep=clock<duration
        times.extend(t+clock[keep]);weights.extend(np.asarray(face["weights"])[keep])
        cuts.append([text,t,t+duration]);t+=duration
    parts.append(state.settle())
    np.save(out/"sonic-tokens.npy",np.concatenate(parts))
    sf.write(out/"voice.wav",np.concatenate(sounds),sr)
    checksum=hashlib.sha256((out/"voice.wav").read_bytes()).hexdigest()
    axis=np.arange(1+int(np.ceil(t*25)))/25
    w=np.stack([np.interp(axis,times,col) for col in np.asarray(weights).T],axis=1)
    (out/"face.json").write_text(json.dumps(dict(fps=25,seconds=t,weights=w.round(5).tolist(),phrase_cuts=cuts,source_sha256=checksum)))
    (out/"voice.json").write_text(json.dumps(dict(spoken_text=" ".join(row[0] for row in cuts if row[0]!="Quiet"),seconds=t,output_sha256=checksum)))
    (out/"prompt.txt").write_text("Controlled pause test   /   2.56 seconds of silence between spoken phrases.",encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path);ap.add_argument("first",type=Path);ap.add_argument("second",type=Path);ap.add_argument("out",type=Path)
    args=ap.parse_args();build(args.root,args.first,args.second,args.out)

