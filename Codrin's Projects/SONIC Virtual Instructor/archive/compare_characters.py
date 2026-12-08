"""Render the same measured performance and voice on both selectable instructor characters."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from avatar import display_model, update_speech_mouth
from likeness.appearance_render import photographic_frame
from avatar_rig import Rig
from render import font
from sonic import ROOT, FPS
from speech import mouth_envelope
from stylized.facial_channels import read_performance, apply_performance

FRAMERATE = 25
WIDTH, HEIGHT = 640, 640
STYLES = ("realistic","animated")


def camera_for(data, head, pelvis, frame):
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = 169, -4
    if frame < round(3.15 * FRAMERATE):
        att = data.xmat[head].reshape(3,3)
        camera.lookat[:] = data.xpos[head] + att @ [0,0,.047]
        camera.distance = .69
    else:
        loc = data.xpos[pelvis]
        camera.distance = 2.05
        camera.lookat[:] = [loc[0],loc[1],.68]
    return camera


def mux(silent, voice, dest):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-y","-i",str(silent),"-i",str(voice),
                    "-map","0:v","-map","1:a","-c:v","copy","-c:a","aac","-b:a","144k","-movflags","+faststart",str(dest)],check=True)


def render(take, output):
    output.mkdir(parents=True,exist_ok=True)
    voice=take/"voice.wav"
    envelope=mouth_envelope(voice,FRAMERATE)
    with np.load(take/"trajectory.npz") as motion:
        poses=motion["qpos"]
        detail=motion["avatar_detail"]
        performance=read_performance(motion)
    with tempfile.TemporaryDirectory(dir=output) as scratch, ExitStack() as stack:
        scratch=Path(scratch)
        robot = display_model(False)
        actors=[]
        options=mujoco.MjvOption()
        options.geomgroup[3]=0
        options.sitegroup[:]=0
        writer_paths = {s:scratch/(s+".mp4") for s in (*STYLES,"comparison")}
        writers={}
        for s,path in writer_paths.items():
            writers[s]=imageio_ffmpeg.write_frames(str(path),(WIDTH*(2 if s=="comparison" else 1),HEIGHT+62),
                         fps=FRAMERATE,codec="libx264",quality=8,macro_block_size=2,ffmpeg_log_level="error",output_params=["-threads","2"])
            writers[s].send(None)
        try:
            for style in STYLES:
                model=display_model(True, style=style, studio=True)
                actors.append((model,mujoco.MjData(model),Rig(robot,model,poses,voice,"",detail=detail),
                               stack.enter_context(mujoco.Renderer(model,height=HEIGHT,width=WIDTH))))
                (output/style).mkdir(exist_ok=True)
            count=max(round((len(poses)-1)*FRAMERATE/FPS)+1,len(envelope))
            for f in range(count):
                panels=[]
                tick=min(round(f*FPS/FRAMERATE),len(poses)-1)
                for style,(model,data,rig,renderer) in zip(STYLES,actors):
                    rig.apply(data,tick,poses[tick])
                    update_speech_mouth(model,data,envelope[f] if f<len(envelope) else 0.)
                    if style=="animated":
                        apply_performance(model,data,performance,f/FRAMERATE)
                    mujoco.mj_forward(model,data)
                    camera=camera_for(data,model.body("instructor_head").id,model.body("pelvis").id,f)
                    renderer.update_scene(data,camera=camera,scene_option=options)
                    picture=Image.fromarray(photographic_frame(renderer,model))
                    panel=Image.new("RGB",(WIDTH,HEIGHT+62),(25,32,39))
                    panel.paste(picture,(0,62))
                    draw=ImageDraw.Draw(panel)
                    draw.text((18,13),style.title(),font=font(25,True),fill=(246,245,240))
                    draw.text((WIDTH-177,24),"SYNTHETIC INSTRUCTOR",font=font(12,True),fill=(178,195,198))
                    writers[style].send(panel.tobytes())
                    if f==round(.35*FRAMERATE):
                        picture.save(output/style/"portrait.jpg",quality=96)
                    panels.append(panel)
                paired=Image.new("RGB",(2*WIDTH,HEIGHT+62))
                for j,part in enumerate(panels):
                    paired.paste(part,(WIDTH*j,0))
                writers["comparison"].send(paired.tobytes())
                if f==round(.35*FRAMERATE):
                    paired.save(output/"choose-your-professor.jpg",quality=96)
        finally:
            for writer in writers.values():
                writer.close()
        for style,path in writer_paths.items():
            dest=output/"compare.mp4" if style=="comparison" else output/style/"lesson.mp4"
            mux(path,voice,dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--take",type=Path,default=ROOT/"runs/phrasing-review/professor-feedback")
    parser.add_argument("--output",type=Path,default=ROOT/"runs/phrasing-review/options")
    args=parser.parse_args()
    render(args.take,args.output)

