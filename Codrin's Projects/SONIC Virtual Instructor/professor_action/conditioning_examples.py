"""Build alternate Pocket conditioning audio using only filtered Qwen training examples."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import soundfile as sf
import torch
from professor_action.speaker_distill import VoiceLoss
from professor_action.train_voice import ROOT,read_wave

def run(a):
    torch.set_num_threads(3);a.out.mkdir(exist_ok=True,parents=True)
    judge=VoiceLoss(ROOT/"assets/voice/qwen-base","cpu")
    real=ROOT/"assets/voice/private/reference.wav"
    with torch.no_grad():
        original=read_wave(real,24000,"cpu")[:,0];ref=judge.features(original)[0]
        rows=[json.loads(s) for s in a.manifest.read_text().splitlines()]
        eligible=[r for r in rows if r["split"]=="train" and r["accepted"] and r["word_error"]==0 and 2.7<r["seconds"]<6.2]
        candidates=random.Random(409).sample(eligible,min(64,len(eligible)));scores=[]
        for row in candidates:
            wave=read_wave(a.audio/(row["id"]+".wav"),24000,"cpu")[:,0]
            emb,_,_=judge.features(wave)
            scores.append((float((ref*emb).sum()),row,wave[0].numpy()))
    chosen=[];topics=set()
    for score,row,wave in sorted(scores,key=lambda s:s[0],reverse=True):
        if row["topic"] in topics:continue
        chosen.append((score,row,wave));topics.add(row["topic"])
        if len(chosen)==3:break
    pause=np.zeros(2400,"f4")
    for name,waves in [("qwen-training-prompt",[w for _,_,w in chosen]),("real-and-qwen-prompt",[original[0].numpy()]+[w for _,_,w in chosen[:2]])]:
        joined=np.concatenate([s for i,w in enumerate(waves) for s in ([pause,w] if i else [w])]);sf.write(a.out/(name+".wav"),joined,24000,subtype="PCM_16")
    (a.out/"sources.json").write_text(json.dumps(dict(real_sha256=hashlib.sha256(real.read_bytes()).hexdigest(),examples=[dict(id=r["id"],text=r["text"],cosine=s) for s,r,_ in chosen]),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True);p.add_argument("--audio",type=Path,required=True);p.add_argument("--out",type=Path,required=True);run(p.parse_args())

