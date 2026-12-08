"""Pair a validated trajectory with its spoken explanation at a measured acoustic word boundary."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d
from professor_action.action_examples import prompt_vector
from professor_action.action_language import words
from professor_action.voice_lines import key
from speech_features import Meaning,acoustic,waveform

ANCHORS={"bow":"bow","handshake":"handshake","high_five":"five","step_back":"back","step_forward":"forward",
"sidestep":"sidestep","turn":"turn","clap":"clap","offer":"offer","receive":"receive","shrug":"shrug",
"present":"present","beckon":"beckon","stop":"stop","overhead":"overhead","crouch":"crouch","lean":"lean",
"weight_shift":"shift","count":"count","compare":"compare","trace":"trace","cradle":"cradle","listen":"listen",
"nod":"nod","point":"point","wave":"wave"}
def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    meaning=Meaning(threads=1)
    audited=[json.loads(x) for x in args.align.read_text().splitlines()]
    by_key={r["id"]:r for r in audited if r.get("words") and r["word_error"]<=.35}
    features={}
    for ident,row in by_key.items():
        samples=waveform(args.wavs/(ident+".wav"));times=np.arange(int(np.ceil(len(samples)/16000*12.5)))/12.5
        bound=[(w["start"],w["end"],w["text"].lower()) for w in row["words"]]
        sem=meaning.frames(bound,times);pros=acoustic(samples,times,bound)
        quiet=pros[:,0]<.006;sem[quiet]=0;pros[quiet,7:]=0
        features[ident]=(np.column_stack([sem,pros]),bound)
    prompts=[]
    for f in sorted(args.source.glob("*.npz")):
        dst=args.out/(f.stem+"-speaking.npz")
        if dst.exists():continue
        with np.load(f) as d:
            meta=json.loads(str(d["meta"]));z=d["fsq"];q=d["pose"].astype("f4")
        fam=meta["families"];side=meta["side"];ident=key(" ".join(words(g,side) for g in fam))
        if ident not in features:continue
        x,bounds=features[ident];term=ANCHORS[fam[0]]
        target=next((.5*(a+b) for a,b,w in bounds if term==re.sub(r"[^a-z]","",w)),None)
        if target is None:continue
        # Align the first action's strongest departure from its starting pose with the spoken cue.
        first=min(len(q),round(meta["seconds"][0]*50))
        departure=np.linalg.norm(q[:first,7:]-q[0,7:],axis=-1)
        peak=int(np.argmax(gaussian_filter1d(departure,3)))
        # Shift the real audio or motion onset. Neither stream is time-stretched.
        offset=round(target*12.5-peak/4)
        begin_audio=max(0,-offset);begin_motion=max(0,offset)
        n=max(begin_audio+len(x),begin_motion+len(z))
        padded=np.zeros((n,394),"f2");padded[begin_audio:begin_audio+len(x)]=x
        idx=np.clip(np.arange(n)-begin_motion,0,len(z)-1)
        text=" then ".join(meta["texts"])
        if len(fam)==1:
            label=("a "+fam[0].replace("_"," ")) if side=="none" else ("a "+side+"-handed "+fam[0].replace("_"," "))
            prompt=("Explain what "+label+" is." if meta["sample"]%2 else "Show me how to "+text+" while explaining it.")
        else:prompt="Show me how to "+text+"."
        np.savez_compressed(dst,fsq=z[idx],features=padded,prompt=prompt_vector(meaning,prompt),split="train",
                            source=str(f.name),text=prompt,audio_id=ident,audio_start=begin_audio,motion_start=begin_motion,motion_end=begin_motion+len(z))
    for fam in ANCHORS:
        label=fam.replace("_"," ")
        for text in ["Just explain "+label+" without demonstrating it.","Define "+label+" in words only.",
                    "Talk me through the concept. Please skip the demonstration of "+label+"."]:
            prompts.append(prompt_vector(meaning,text))
    for text in ["Explain why feedback control works.","How does a camera estimate depth?","What happens to the encoder signal?","Can you teach me something about robot balance?"]:
        prompts.append(prompt_vector(meaning,text))
    np.savez(args.out.parent/"speech-instructions.npz",prompts=np.array(prompts))
    print(len(list(args.out.glob("*.npz"))),"spoken motion examples",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",type=Path,required=True);p.add_argument("--wavs",type=Path,required=True)
    p.add_argument("--align",type=Path,required=True);p.add_argument("--out",type=Path,required=True);main(p.parse_args())

