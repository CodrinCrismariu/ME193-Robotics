"""Make the self-contained speaking inspector and mux the Blender performance with its recorded voice."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw
from make_model_viewer import build,glb_info
from render import font
from motion.sonic import ROOT

def inspector(out,voice,raw):
    target=out/"inspect.html"
    build(raw,out/"instructor.glb",voice,target,"Anatomically sculpted clay instructor · synthetic voice")
    doc=target.read_text(encoding="utf8")
    doc=doc.replace('>Generated surface</button>','>Head sculpt</button>')
    target.write_text(doc,encoding="utf8")

def movie(out,voice,frames):
    samples=sorted(frames.glob("frame-*.png"))
    info=glb_info(out/"instructor.glb");animation=info["animations"][0]
    expected=info["accessors"][animation["samplers"][0]["input"]]["count"]
    if len(samples)!=expected:raise ValueError(f"Expected {expected} samples from the recorded motion, received {len(samples)}")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        silent=Path(tmp)/"recorded-motion.mp4"
        writer=imageio_ffmpeg.write_frames(str(silent),(768,732),fps=25,codec="libx264",quality=8,
                macro_block_size=2,ffmpeg_log_level="error",output_params=["-threads","3"])
        writer.send(None)
        try:
            for i,path in enumerate(samples):
                if path.name!=f"frame-{i:04d}.png":raise ValueError(f"Missing or out-of-order rendered frame {i}")
                with Image.open(path) as render:frame=render.convert("RGB")
                if frame.size!=(768,690):raise ValueError(f"Unexpected frame geometry at {path}")
                page=Image.new("RGB",(768,732),(29,37,42));page.paste(frame,(0,0))
                draw=ImageDraw.Draw(page)
                draw.text((19,702),"Feedback control",font=font(17,True),fill=(242,239,227))
                draw.text((745,704),"SIMULATED INSTRUCTOR  ·  SYNTHETIC VOICE",font=font(12,True),
                          fill=(200,212,211),anchor="ra")
                writer.send(page.tobytes())
        finally:writer.close()
        result=out/"lesson.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y","-i",str(silent),"-i",str(voice),
            "-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-b:a","160k","-movflags","+faststart",str(result)],check=True)
    process=imageio_ffmpeg.read_frames(str(result))
    try:
        meta=next(process);count=sum(1 for _ in process)
    finally:process.close()
    if count!=expected or abs(meta['fps']-25)>.01 or not meta.get('audio_codec'):
        raise ValueError(f"Incomplete local playback verification: {count} frames, {meta}")
    checksum=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report=dict(frames=count,fps=meta["fps"],seconds=meta["duration"],size=meta["size"],audio_codec=meta["audio_codec"],
                source_voice_sha256=checksum(voice),source_glb_sha256=checksum(out/"instructor.glb"),
                movie_sha256=checksum(result),renderer="Blender Cycles CPU")
    (out/"film-verification.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("inspector","movie"))
    p.add_argument("--out",type=Path,default=ROOT/"runs/phrasing-review/clay-portrait")
    p.add_argument("--voice",type=Path,default=ROOT/"runs/phrasing-review/professor-feedback/voice.wav")
    p.add_argument("--raw",type=Path,default=ROOT/"assets/likeness/private/clay-portrait/portrait.glb")
    p.add_argument("--frames",type=Path)
    a=p.parse_args()
    if a.mode=="inspector":inspector(a.out,a.voice,a.raw)
    elif a.frames:movie(a.out,a.voice,a.frames)
    else:p.error("--frames is required when building the movie")
