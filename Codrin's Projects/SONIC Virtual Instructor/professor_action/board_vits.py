"""Render fresh evaluation text with the exact on-board Piper professor bundle."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from head_display.vits_voice import resident, signature


def render(args):
    root=args.home.resolve()
    model=resident(root,args.bundle)
    _,checkpoint,config=signature(root,args.bundle)
    args.out.mkdir(parents=True,exist_ok=True)
    model.synthesize("Ready.")
    rows=[json.loads(line) for line in args.lines.read_text(encoding="utf8").splitlines()][:args.limit]
    timings=[]
    for row in rows:
        start=time.monotonic()
        onset=[]
        def on_audio(rate, data):
            if not onset and np.max(np.abs(np.frombuffer(data,"<i2").astype(np.int32)))>250:
                onset.append(time.monotonic()-start)
        samples,rate=model.synthesize(row["text"],on_audio)
        elapsed=time.monotonic()-start
        if not onset:
            raise ValueError("The model returned no audible speech")
        sf.write(args.out/(row["id"]+".wav"),samples,rate,subtype="PCM_16")
        timings.append(dict(id=row["id"],text=row["text"],checkpoint_sha256=checkpoint,config_sha256=config,
                            seconds=len(samples)/rate,synth_wall_s=elapsed,first_audible_pcm_s=onset[0],rate=rate))
        print(row["id"],round(elapsed,3),round(len(samples)/rate,2),flush=True)
    (args.out/"timings.json").write_text(json.dumps(timings,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home",type=Path,default=Path("."))
    p.add_argument("--bundle",required=True)
    p.add_argument("--lines",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit",type=int,default=30)
    render(p.parse_args())

