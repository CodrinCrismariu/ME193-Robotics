"""Verify teacher speech using independent ASR and word alignment before distillation."""
import argparse
import json
from math import gcd
import os
from pathlib import Path
import re

os.environ["USE_TF"]="0";os.environ["USE_FLAX"]="0"
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from transformers import Wav2Vec2Processor,Wav2Vec2ForCTC
from action_head.evaluation_weights import load_evaluator
from word_alignment import align, letters

ROOT=Path(__file__).resolve().parents[1]
def word_error(a,b):
    old=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):
            new.append(min(old[j]+1,new[-1]+1,old[j-1]+(x!=y)))
        old=new
    return old[-1]/max(1,len(a))

def run(args):
    reader=args.reader
    pack=Wav2Vec2Processor.from_pretrained(reader,local_files_only=True)
    net=load_evaluator(Wav2Vec2ForCTC,reader).to(args.device)
    torch.set_num_threads(args.threads)
    vocab={k.lower():v for k,v in pack.tokenizer.get_vocab().items()}
    rows=[json.loads(x) for x in args.lines.read_text(encoding="utf-8").splitlines()]
    records={}
    audit=args.output.with_name(args.output.stem+"-audit.jsonl")
    if audit.exists():records={r["id"]:r for r in map(json.loads,audit.read_text(encoding="utf-8").splitlines())}
    with torch.inference_mode():
        for row in rows:
            wav=args.wavs/(row["id"]+".wav")
            if row["id"] in records or not wav.exists():continue
            if getattr(args,"require_receipt",True) and not wav.with_suffix(".json").is_file():continue
            y,sr=sf.read(wav,dtype="float32");g=gcd(sr,16000)
            x=resample_poly(y,16000//g,sr//g)
            speech=pack(x,sampling_rate=16000,return_tensors="pt").input_values.to(args.device)
            logits=net(speech).logits[0]
            heard=pack.decode(logits.argmax(-1)).lower()
            normalized=lambda line:[letters(w) for w in line.split() if letters(w)]
            wer=word_error(normalized(row["text"]),normalized(heard))
            words=align(row["text"],logits.log_softmax(-1).cpu().numpy(),vocab,len(y)/sr)
            accepted=bool(words and len(words)>=len(row["text"].split())*.9 and wer<=.20 and .8<=len(y)/sr<=22)
            item=dict(**row,heard=heard,word_error=round(wer,4),words=words,accepted=accepted,seconds=len(y)/sr)
            with audit.open("a",encoding="utf-8") as f:f.write(json.dumps(item)+"\n")
            records[row["id"]]=item
            print(row["id"],round(wer,2),heard,flush=True)
    approved_pilot=args.lines.parent/"pilot-text-approved.json"
    if args.lines.name=="voice-lines.jsonl" and approved_pilot.is_file():
        allowed=set(json.loads(approved_pilot.read_text()))
        for row in rows[:200]:
            if row["id"] in records and row["id"] not in allowed:
                records[row["id"]]["accepted"]=False
    good=[records[r["id"]] for r in rows if r["id"] in records and records[r["id"]]["accepted"]]
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x)+"\n" for x in good),encoding="utf-8");tmp.replace(args.output)
    print(f"{len(good)}/{len(records)} audited recordings accepted")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader",type=Path,default=ROOT/"assets/echo_g/models/wav2vec2-large-xlsr-53-english")
    p.add_argument("--lines",type=Path,default=ROOT/"data/professor-action/voice-lines.jsonl")
    p.add_argument("--wavs",type=Path,default=ROOT/"data/professor-action/teacher")
    p.add_argument("--output",type=Path,default=ROOT/"data/professor-action/accepted.jsonl")
    p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())

