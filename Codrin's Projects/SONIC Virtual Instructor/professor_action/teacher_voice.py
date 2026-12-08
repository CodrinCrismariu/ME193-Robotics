"""Render Qwen reference-conditioned speech in a resumable private directory."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

ROOT = Path(__file__).resolve().parents[1]
def render(args):
    torch.set_num_threads(args.threads)
    model = Qwen3TTSModel.from_pretrained(str(args.model),device_map=args.device,
        dtype=torch.bfloat16 if args.device=="cuda" else torch.float32,
        local_files_only=True,attn_implementation="sdpa")
    profile=json.loads((args.ref/"profile.json").read_text(encoding="utf-8-sig"))
    ref=args.ref/"reference.wav"
    prompt=model.create_voice_clone_prompt(ref_audio=str(ref),ref_text=profile["transcript"],x_vector_only_mode=False)
    ref_sha=hashlib.sha256(ref.read_bytes()).hexdigest()
    args.out.mkdir(parents=True,exist_ok=True)
    queue=[]
    for line in args.lines.read_text(encoding="utf-8").splitlines()[:args.limit]:
        row=json.loads(line)
        wav=args.out/(row["id"]+".wav")
        if wav.exists() and wav.with_suffix(".json").exists():
            meta=json.loads(wav.with_suffix(".json").read_text())
            if meta["reference_sha256"]==ref_sha and meta["text"]==row["text"]:
                continue
        queue.append(row)
    for i in range(0,len(queue),args.batch):
        batch=queue[i:i+args.batch]
        texts=[r["text"] for r in batch]
        seed=int(batch[0]["id"][:7],16)
        torch.manual_seed(seed)
        caps=[max(90,math.ceil((len(t.split())*.90+3)*12.5)) for t in texts]
        with torch.inference_mode():
            waves,sr=model.generate_voice_clone(text=texts,language="English",voice_clone_prompt=prompt,
                max_new_tokens=max(caps),do_sample=True,temperature=.8,top_p=.95,
                subtalker_dosample=True,subtalker_temperature=.8)
        if len(waves)!=len(batch):raise RuntimeError("Incomplete teacher batch")
        for row,wave,cap in zip(batch,waves,caps):
            audio=np.asarray(wave,dtype=np.float32).reshape(-1)
            secs=len(audio)/sr
            if not len(audio) or not np.isfinite(audio).all() or np.abs(audio).max()<.005 or secs>=(cap-1)/12.5:
                print("Rejected invalid or truncated output",row["id"],flush=True)
                continue
            wav=args.out/(row["id"]+".wav")
            part=wav.with_suffix(".part.wav")
            sf.write(part,audio*(.95/max(float(np.abs(audio).max()),.95)),sr,subtype="PCM_16")
            os.replace(part,wav)
            meta=wav.with_suffix(".json")
            tmp=meta.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(**row,seconds=secs,sample_rate=sr,reference_sha256=ref_sha,
                teacher="Qwen3-TTS-12Hz-0.6B-Base",batch_seed=seed),indent=2))
            os.replace(tmp,meta)
            print(i+1,row["id"],round(secs,2),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model",type=Path,default=ROOT/"assets/voice/qwen-base")
    a.add_argument("--ref",type=Path,default=ROOT/"assets/voice/private")
    a.add_argument("--lines",type=Path,default=ROOT/"data/professor-action/voice-lines.jsonl")
    a.add_argument("--out",type=Path,default=ROOT/"data/professor-action/teacher")
    a.add_argument("--limit",type=int,default=10)
    a.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a.add_argument("--threads",type=int,default=4)
    a.add_argument("--batch",type=int,default=1)
    render(a.parse_args())

