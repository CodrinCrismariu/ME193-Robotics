"""Type an instruction, generate an answer and a motion, and render the simulated G1."""
import argparse
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import uuid
from datetime import datetime
import numpy as np
from engine import Instructor
from sonic import FPS, ROOT


def run(instructor,prompt,seed=None,directory=None,video=True,speak=True,progress=None,plan=None,
        prepared_voice=None,avatar_style=None,quality="quick"):
    def update(stage):
        if progress:
            progress(stage)
    seed=secrets.randbelow(2**31) if seed is None else seed
    if directory is None:
        directory=ROOT/"runs"/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6])
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    if video:
        from human_base.runtime import selected_character
        avatar_style=selected_character(avatar_style)
    update("Answering")
    plan=plan if plan is not None else instructor.plan(prompt)
    from speech import synthesize
    if prepared_voice is not None:
        update("Preparing narration")
        voice=directory/"voice.wav"
        provided=Path(prepared_voice)
        if provided.resolve()!=voice.resolve():
            shutil.copyfile(provided,voice)
            timing=provided.with_name("word-times.tsv")
            metadata=provided.with_name("voice.json")
            recorded=(json.loads(metadata.read_text(encoding="utf-8"))
                      if provided.name=="voice.wav" and metadata.is_file() else {})
            if recorded.get("output_sha256")==hashlib.sha256(voice.read_bytes()).hexdigest():
                shutil.copyfile(metadata,directory/"voice.json")
            else:
                (directory/"voice.json").unlink(missing_ok=True)
            if provided.name=="voice.wav" and timing.is_file():
                shutil.copyfile(timing,directory/"word-times.tsv")
            else:
                (directory/"word-times.tsv").unlink(missing_ok=True)
        (directory/"reply.txt").write_text(plan["reply"],encoding="utf-8")
    else:
        update("Synthesizing narration")
        voice=synthesize(plan["reply"],directory)
    update("Generating and simulating motion")
    extra={}
    tokens,poses,metrics=instructor.act(plan,seed,voice,prepared=True,archive=extra)
    np.savez_compressed(directory/"trajectory.npz",sonic_tokens=tokens,qpos=poses,fps=FPS,**extra)
    result={**plan,"seed":seed,"control_hz":FPS,"action_shape":list(tokens.shape),
            "metrics":metrics,"trajectory":"trajectory.npz"}
    if video:
        from render import render_video
        update("Rendering")
        result.update(render_video(plan,poses,directory,voice,include_audio=speak,detail=extra.get("avatar_detail"),
                                   avatar_style=avatar_style,word_spans=metrics.get("word_spans"),quality=quality,progress=progress))
    (directory/"result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    update("Done")
    return directory,result


def main():
    from human_base.runtime import CHARACTERS, QUALITIES
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompt")
    ap.add_argument("--seed",type=int)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--no-video",action="store_true")
    ap.add_argument("--avatar",choices=("auto",*CHARACTERS.values()),default=None,
                    help="Character in the second view. Auto uses the installed Vincent scene when available.")
    ap.add_argument("--quality",choices=tuple(QUALITIES),default="quick",
                    help="Vincent Cycles quality. Quick renders every frame at 15 fps, full at 25 fps.")
    ap.add_argument("--silent",action="store_true")
    args=ap.parse_args()
    dest,result=run(Instructor(),args.prompt,args.seed,args.output,not args.no_video,not args.silent,
                    avatar_style=args.avatar,quality=args.quality,progress=lambda message: print(message,flush=True))
    print(result["reply"])
    print(result["motion"])
    print(json.dumps(result["metrics"]))
    print((dest/result.get("video","result.json")).resolve())


if __name__=="__main__":
    main()

