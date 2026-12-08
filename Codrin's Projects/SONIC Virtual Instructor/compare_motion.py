"""Replay identical audio and prompts, then compare the same physical G1 view."""
import json
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw
from engine import MotionSimulator
from render import render_video,font,WIDTH,HEIGHT,PW,PH,VIDEO_FPS,PAPER,HINT
from sonic import ROOT,FPS
from motion_quality import measure

NAMES=("feedback","imu","attention","bow-speaking","still-speaking")
SHOW=("feedback","imu","bow-speaking")


def replay():
    base=ROOT/"runs/naturalness"
    actor=MotionSimulator()
    for name in NAMES:
        before=base/"before"/name
        new=base/"revised"/name
        new.mkdir(exist_ok=True,parents=True)
        old=json.loads((before/"result.json").read_text(encoding="utf-8"))
        plan={k:old[k] for k in ("prompt","reply","motion")}
        for f in ("voice.wav","word-times.tsv","reply.txt"):
            if (before/f).is_file():
                shutil.copyfile(before/f,new/f)
        extra={}
        tokens,poses,metrics=actor.act(plan,old["seed"],new/"voice.wav",prepared=True,archive=extra)
        np.savez_compressed(new/"trajectory.npz",sonic_tokens=tokens,qpos=poses,fps=FPS,**extra)
        result={**plan,"seed":old["seed"],"control_hz":FPS,"action_shape":list(tokens.shape),
                "trajectory":"trajectory.npz","metrics":metrics}
        print(name,measure(actor.robot,poses),flush=True)
        result.update(render_video(plan,poses,new,new/"voice.wav"))
        (new/"result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


def paired_segment(before,new,labels,seg):
    encoder=imageio_ffmpeg.get_ffmpeg_exe()
    readers=[imageio_ffmpeg.read_frames(str(p/"demo.mp4"),pix_fmt="rgb24") for p in (before,new)]
    sizes=[next(g)["size"] for g in readers]
    assert all(s==(WIDTH,HEIGHT) for s in sizes)
    work=new/"comparison-silent.mp4"
    write=imageio_ffmpeg.write_frames(str(work),(WIDTH,HEIGHT),fps=VIDEO_FPS,codec="libx264",
             quality=8,macro_block_size=2,ffmpeg_log_level="error",output_params=["-threads","2"])
    write.send(None)
    last=[None,None]
    frame_count=0
    try:
        while True:
            frames=[next(g,None) for g in readers]
            if all(b is None for b in frames):
                break
            for i,b in enumerate(frames):
                if b is not None:
                    last[i]=Image.frombytes("RGB",sizes[i],b)
            frame=last[1].copy()
            for col,view in enumerate(last):
                frame.paste(view.crop((4,122,4+PW,122+PH)),(4+col*(PW+8),122))
            draw=ImageDraw.Draw(frame)
            draw.rectangle((0,94,WIDTH,121),fill=PAPER)
            for x,label in zip((16,PW+20),labels):
                draw.text((x,99),label,font=font(16,True),fill=HINT)
            write.send(frame.tobytes())
            frame_count+=1
    finally:
        write.close()
        for reader in readers:
            reader.close()
    subprocess.run([encoder,"-v","error","-y","-i",str(work),"-i",str(before/"voice.wav"),
                    "-af",f"apad,atrim=duration={frame_count/VIDEO_FPS:.6f}","-t",f"{frame_count/VIDEO_FPS:.6f}","-c:v","copy","-c:a","aac",str(seg)],check=True)
    work.unlink()


def sample_again():
    base=ROOT/"runs/naturalness"
    first=base/"revised/feedback"
    second=base/"second-take"
    second.mkdir(exist_ok=True)
    row=json.loads((first/"result.json").read_text(encoding="utf-8"))
    plan={k:row[k] for k in ("prompt","reply","motion")}
    actor=MotionSimulator()
    _,pose,_=actor.act(plan,817,first/"voice.wav",prepared=True)
    render_video(plan,pose,second,first/"voice.wav")
    paired_segment(first,second,("SAMPLE 1  /  SEED 193","SAMPLE 2  /  SEED 817"),base/"two-takes.mp4")


def compare():
    base=ROOT/"runs/naturalness"
    encoder=imageio_ffmpeg.get_ffmpeg_exe()
    segments=[]
    for name in SHOW:
        before=base/"before"/name
        new=base/"revised"/name
        seg=new/"comparison.mp4"
        paired_segment(before,new,("EARLIER","REVISED"),seg)
        segments.append(seg)
    cmd=[encoder,"-v","error","-y"]
    for path in segments:
        cmd.extend(["-i",str(path)])
    chain="".join(f"[{i}:v][{i}:a]" for i in range(len(segments)))+f"concat=n={len(segments)}:v=1:a=1[v][a]"
    out=base/"before-and-after.mp4"
    subprocess.run(cmd+["-filter_complex",chain,"-map","[v]","-map","[a]","-c:v","libx264",
                        "-crf","19","-threads","2","-c:a","aac","-movflags","+faststart",str(out)],check=True)
    subprocess.run([encoder,"-v","error","-i",str(out),"-map","0:v","-map","0:a","-f","null","-"],check=True)
    print(out,flush=True)


if __name__=="__main__":
    import argparse
    options=argparse.ArgumentParser(description=__doc__)
    options.add_argument("--two-takes",action="store_true")
    if options.parse_args().two_takes:
        sample_again()
    else:
        replay()
        compare()
