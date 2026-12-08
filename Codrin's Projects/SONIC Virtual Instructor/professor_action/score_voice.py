"""Measure held-out speaker similarity and intelligibility on the same thirty texts."""
import argparse
import json
import os
os.environ["USE_TF"]="0"
os.environ["USE_FLAX"]="0"
from math import gcd
from pathlib import Path
import re

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from transformers import Wav2Vec2FeatureExtractor,WavLMForXVector

from action_head.evaluation_weights import load_evaluator
from professor_action.audit_voice import run as audit
from word_alignment import letters

ROOT=Path(__file__).resolve().parents[1]
TERMS={"encoder","yaw","gyroscope","accelerometer","quaternion","torque","motor","gear","wrist",
       "broker","matrix","milliamps","transformer","token","calibrated","feedback","microphone","latency"}
def run(a):
    a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(a.threads)
    lines=[json.loads(s) for s in a.lines.read_text().splitlines()];scores={}
    dirs={label:folder for label,folder in (("2M",a.two),("7M",a.seven),("Qwen",a.teacher)) if folder is not None}
    for spec in getattr(a,"take",[]):
        label,folder=spec.split("=",1);dirs[label]=Path(folder)
    if not dirs:raise ValueError("Supply at least one voice recording directory")
    for label,folder in dirs.items():
        output=a.out/(label+"-aligned.jsonl")
        audit(argparse.Namespace(reader=a.reader,device=a.device,threads=a.threads,lines=a.lines,wavs=folder,
                                 output=output,require_receipt=False))
    extractor=Wav2Vec2FeatureExtractor.from_pretrained(a.speaker,local_files_only=True)
    model=load_evaluator(WavLMForXVector,a.speaker).to(a.device)
    @torch.inference_mode()
    def voice(wav):
        y,sr=sf.read(wav,dtype="float32");g=gcd(sr,16000)
        x=resample_poly(y,16000//g,sr//g)
        z=extractor(x,sampling_rate=16000,return_tensors="pt").input_values.to(a.device)
        return torch.nn.functional.normalize(model(z).embeddings,dim=-1)[0]
    ref=voice(a.ref)
    paired = {line["id"]:voice(a.matched_teacher/(line["id"]+".wav")) for line in lines} if a.matched_teacher else {}
    for label,folder in dirs.items():
        rows=[json.loads(s) for s in (a.out/(label+"-aligned-audit.jsonl")).read_text().splitlines()]
        if len(rows)!=len(lines):raise ValueError(label+" is missing held-out audio")
        results=[]
        for r in rows:
            heard={letters(x) for x in r["heard"].split()};terms={letters(x) for x in r["text"].split()} & TERMS
            embedding=voice(folder/(r["id"]+".wav"))
            results.append(dict(id=r["id"],wer=r["word_error"],cosine=float(embedding@ref),
                                technical_terms=len(terms),matched_terms=len(terms&heard)))
            if paired:
                results[-1]["paired_teacher_cosine"] = float(embedding@paired[r["id"]])
        scores[label]=dict(mean_line_wer=float(np.mean([x["wer"] for x in results])),
            median_speaker_cosine=float(np.median([x["cosine"] for x in results])),
            technical_term_recall=sum(x["matched_terms"] for x in results)/max(1,sum(x["technical_terms"] for x in results)),
            lines=results)
        if paired:
            scores[label]["median_same_text_teacher_cosine"] = float(np.median([r["paired_teacher_cosine"] for r in results]))
    (a.out/"scores.json").write_text(json.dumps(scores,indent=2))
    print({k:{n:v for n,v in d.items() if n!="lines"} for k,d in scores.items()})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("two","seven","teacher"):p.add_argument("--"+n,type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--lines",type=Path,default=ROOT/"data/professor-action/voice-test.jsonl")
    p.add_argument("--ref",type=Path,default=ROOT/"assets/voice/private/held-out.wav")
    p.add_argument("--matched-teacher",type=Path,help="Qwen takes of the same texts for a paired speaker comparison")
    p.add_argument("--reader",type=Path,default=ROOT/"assets/echo_g/models/wav2vec2-large-xlsr-53-english")
    p.add_argument("--speaker",type=Path,default=ROOT/"assets/voice/evaluation/wavlm")
    p.add_argument("--threads",type=int,default=3);p.add_argument("--device",default="cpu")
    p.add_argument("--take",action="append",default=[]);run(p.parse_args())

