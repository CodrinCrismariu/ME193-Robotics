"""Measure the audible ceiling imposed by each unchanged Pocket codec using Qwen takes."""
import argparse
import json
from pathlib import Path
import soundfile as sf
import torch
from professor_action.train_voice import ROOT,load_student,read_wave
from pocket_tts.modules.stateful_module import init_states

def run(a):
    torch.set_num_threads(a.threads)
    rows=list(map(json.loads,a.lines.read_text().splitlines()))[:a.limit]
    for size in map(int,a.sizes.split(",")):
        out=a.out/(str(size)+"M");out.mkdir(parents=True,exist_ok=True)
        m=load_student(ROOT/f"assets/voice/private/pocket-cache/pocket-{size}m",out).eval()
        if a.patches:
            from safetensors.torch import load_file
            patch=load_file(str(a.patches/f"decoder-{size}m/decoder.safetensors"))
            with torch.no_grad():
                pars=dict(m.named_parameters())
                for name,weight in patch.items():pars[name].copy_(weight)
        with torch.inference_mode():
            for row in rows:
                audio=read_wave(a.teacher/(row["id"]+".wav"),m.sample_rate,"cpu")
                z=m.mimi.encode_to_latent(audio);ratio=round(m.mimi.encoder_frame_rate/m.mimi.frame_rate)
                state=init_states(m.mimi,1,(len(z[0])+8)*ratio)
                reconstructed=m.mimi.decode_from_latent(z,state)[0,0,:audio.shape[-1]]
                sf.write(out/(row["id"]+".wav"),reconstructed.numpy(),m.sample_rate,subtype="PCM_16")
                (out/(row["id"]+".json")).write_text(json.dumps({"id":row["id"],"source":"matched Qwen take through Pocket Mimi"}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--lines",type=Path,required=True);p.add_argument("--teacher",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--limit",type=int,default=8);p.add_argument("--threads",type=int,default=2);p.add_argument("--sizes",default="2,7");p.add_argument("--patches",type=Path);run(p.parse_args())

