"""Render the real stylized mesh from multiple angles and in the spoken feedback performance."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from character.avatar import display_model
from character.avatar_rig import Rig
from voice.speech import mouth_envelope
from character.stylized.character import ASSET_DIR, eyes, speech
from character.stylized.facial_channels import read_performance,apply_performance

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--movie",action="store_true")
    ap.add_argument("--candidate",action="store_true",help="Render the separate multiview image reconstruction.")
    ap.add_argument("--source",type=Path,default=ROOT/"runs/phrasing-review/professor-feedback")
    ap.add_argument("--baseline",action="store_true",help="Render the preserved handcrafted model.")
    args=ap.parse_args()
    output_dir=ASSET_DIR
    import os
    from character.stylized.clay_views import CANDIDATE
    candidate=args.candidate or (not args.baseline and (CANDIDATE/"reconstruction.json").is_file())
    if candidate:
        os.environ["INSTRUCTOR_CLAY_CANDIDATE"]="1"
        output_dir=CANDIDATE
    else:
        os.environ["INSTRUCTOR_CLAY_CANDIDATE"]="0"
    model=display_model(True,style="animated",studio=True)
    robot=display_model(False)
    data=mujoco.MjData(model)
    head=model.body("instructor_head").id
    source=np.load(args.source/"trajectory.npz");poses=source["qpos"]
    facial=read_performance(source)
    voice=args.source/"voice.wav"
    details=source["avatar_detail"]
    envelope=mouth_envelope(voice,25)
    rig=Rig(robot,model,poses,voice,"gesture along with the spoken explanation",details)
    opts=mujoco.MjvOption();opts.geomgroup[3]=0
    W,H=576,576
    model.vis.global_.offwidth=max(model.vis.global_.offwidth,W)
    model.vis.global_.offheight=max(model.vis.global_.offheight,H)
    cam=mujoco.MjvCamera();cam.elevation=-1;cam.distance=.57
    model.vis.headlight.ambient[:]=[.58,.565,.555]
    model.vis.headlight.diffuse[:]=[.38,.37,.35]
    model.vis.headlight.specular[:]=[.10,.10,.09]
    with mujoco.Renderer(model,width=W,height=H) as renderer:
        def frame(yaw=0,tick=0,amount=0,blink=(0,0),geometry_only=False):
            rig.apply(data,tick,poses[tick])
            if geometry_only:
                data.qpos[rig.neck:rig.neck+4]=[1,0,0,0]
            speech(model,data,amount)
            eyes(model,data,blink=blink)
            if not geometry_only:
                apply_performance(model,data,facial,tick/50)
            mujoco.mj_forward(model,data)
            origin=data.xpos[head]; head_r=data.xmat[head].reshape(3,3)
            p=origin+head_r@np.array([.004,0,.135])
            # The camera orbits the avatar, leaving the character pose intact.
            heading=np.rad2deg(np.arctan2(head_r[1,0],head_r[0,0])) if geometry_only else np.rad2deg(np.arctan2(data.xmat[model.body("torso_link").id].reshape(3,3)[1,0],data.xmat[model.body("torso_link").id].reshape(3,3)[0,0]))
            cam.lookat[:]=p;cam.azimuth=180+heading+yaw
            cam.distance=.54 if geometry_only else .62
            renderer.update_scene(data,camera=cam,scene_option=opts)
            return Image.fromarray(renderer.render())
        views=[(-70,0),(-34,.45),(0,.0),(27,.33),(67,.08),(137,0)]
        sheet=Image.new("RGB",(3*320,2*320))
        for j,(angle,mouth) in enumerate(views):
            im=frame(angle,amount=mouth,geometry_only=True)
            if j==3:im.save(output_dir/"animated-portrait.png")
            if j==2:im.save(output_dir/"animated-front.png")
            sheet.paste(im.resize((320,320),Image.Resampling.LANCZOS),((j%3)*320,(j//3)*320))
        sheet.save(output_dir/"animated-turntable.jpg",quality=92)
        if not args.movie:
            return
        def encode(dest,n,hz,draw,add_audio=None):
            with tempfile.TemporaryDirectory(dir=output_dir) as d:
                silent=Path(d)/"quiet.mp4"
                out=imageio_ffmpeg.write_frames(str(silent),(W,H),fps=hz,codec="libx264",quality=8,macro_block_size=2,output_params=["-threads","2","-pix_fmt","yuv420p"])
                out.send(None)
                try:
                    for i in range(n):out.send(np.asarray(draw(i)).tobytes())
                finally:out.close()
                if add_audio:
                    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y","-i",str(silent),"-i",str(add_audio),"-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-b:a","128k","-movflags","+faststart",str(dest)],check=True)
                else:
                    silent.replace(dest)
        encode(output_dir/"animated-orbit.mp4",120,24,
               lambda i:frame(-26+360*i/120,geometry_only=True))
        encode(output_dir/"animated-speaking.mp4",len(envelope),25,
               lambda i:frame(13,tick=min(round(i*50/25),len(poses)-1),amount=envelope[i]),voice)


if __name__=="__main__":
    main()
