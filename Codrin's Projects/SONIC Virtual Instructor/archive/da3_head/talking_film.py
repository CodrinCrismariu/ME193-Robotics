"""Render the original speech-conditioned G1 performance with identical cameras for three candidate heads."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw

from avatar import display_model,update_speech_mouth
from avatar_rig import Rig
from da3_head.talking import BINDING,OUTPUT,TAKE
from render import font
from sonic import FPS
from speech import mouth_envelope
from stylized.facial_channels import apply_performance,read_performance


def make_renderer(folder, physical, expected, archive, plan, stack):
    os.environ["INSTRUCTOR_EXTERNAL_CLAY"]=str(folder)
    model=display_model(True,style="animated",studio=True)
    model.vis.global_.fovy=15.0
    model.vis.global_.offwidth=720;model.vis.global_.offheight=650
    data=mujoco.MjData(model)
    rig=Rig(physical,model,expected,TAKE/"voice.wav",plan["motion"],archive["avatar_detail"])
    renderer=stack.enter_context(mujoco.Renderer(model,height=600,width=640))
    return model,data,rig,renderer


def combine_video(silent,audio,output,seconds):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y",
        "-i",str(silent),"-i",str(audio),"-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac",
        "-b:a","128k","-t",str(seconds),"-movflags","+faststart",str(output)],check=True)


def main():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    prior_override=os.environ.get("INSTRUCTOR_EXTERNAL_CLAY")
    old_legacy=os.environ.pop("INSTRUCTOR_CLAY_SOURCE",None)
    sources=[("DA3-Base",BINDING),("TripoSR",BINDING.parent/"triposr-lip-continuity"),
             ("World Labs Atlas",BINDING.parent/"atlas-viewfinder-depth-continuous")]
    archive=np.load(TAKE/"trajectory.npz",allow_pickle=False)
    plan=json.loads((TAKE/"result.json").read_text());poses=archive["qpos"]
    controlled=read_performance(archive)
    envelope=mouth_envelope(TAKE/"voice.wav",25)
    with wave.open(str(TAKE/"voice.wav"),"rb") as audio:seconds=audio.getnframes()/audio.getframerate()
    count=round(seconds*25)+1
    camera=mujoco.MjvCamera();camera.distance=1.50;camera.elevation=-3;camera.azimuth=174
    options=mujoco.MjvOption();options.geomgroup[3]=0
    physical=display_model(False)
    stills={};selection=(17,63,167)
    try:
        with ExitStack() as stack, TemporaryDirectory(prefix="da3-speaking-") as td:
            actors=[make_renderer(folder,physical,poses,archive,plan,stack) for name,folder in sources]
            temp=Path(td);solo_silent=temp/"solo.mp4";all_silent=temp/"engines.mp4"
            def writer(path,size):
                stream=imageio_ffmpeg.write_frames(str(path),size,fps=25,codec="libx264",quality=8,macro_block_size=2,
                    output_params=["-threads","2","-movflags","+faststart"])
                stream.send(None);stack.callback(stream.close)
                return stream
            solo=writer(solo_silent,(640,600))
            tilew,tileh=352,330
            together=writer(all_silent,(3*tilew,tileh+40))
            bottom=Image.new("RGB",(3*tilew,tileh+40),(29,39,43));d=ImageDraw.Draw(bottom)
            for i,(name,_) in enumerate(sources):d.text((i*tilew+11,tileh+8),name,font=font(18,True),fill=(232,230,219))
            for frame in range(count):
                tick=min(round(frame*FPS/25),len(poses)-1);time=tick/FPS
                amount=envelope[min(frame,len(envelope)-1)]
                views=[]
                for idx,(model,data,rig,renderer) in enumerate(actors):
                    rig.apply(data,tick,poses[tick]);update_speech_mouth(model,data,float(amount))
                    apply_performance(model,data,controlled,time);mujoco.mj_forward(model,data)
                    if idx==0:
                        head=model.body("instructor_head").id
                        camera.lookat[:]=data.xpos[head]+data.xmat[head].reshape(3,3)@np.array([.022,0,.123])
                    renderer.update_scene(data,camera=camera,scene_option=options)
                    pic=Image.fromarray(renderer.render())
                    if idx==0:
                        solo.send(np.asarray(pic).tobytes())
                        if frame==63:pic.save(OUTPUT/"speaking-closeup.png")
                    views.append(pic)
                board=bottom.copy()
                for i,im in enumerate(views):board.paste(im.resize((tilew,tileh),Image.Resampling.LANCZOS),(i*tilew,0))
                together.send(np.asarray(board).tobytes())
                if frame in selection:stills[frame]=views
            solo.close();together.close()
            combine_video(solo_silent,TAKE/"voice.wav",OUTPUT/"speaking-closeup.mp4",seconds)
            combine_video(all_silent,TAKE/"voice.wav",OUTPUT/"three-engine-speaking.mp4",seconds)
    finally:
        if prior_override is None:os.environ.pop("INSTRUCTOR_EXTERNAL_CLAY",None)
        else:os.environ["INSTRUCTOR_EXTERNAL_CLAY"]=prior_override
        if old_legacy is not None:os.environ["INSTRUCTOR_CLAY_SOURCE"]=old_legacy
    w,h=262,246;can=Image.new("RGB",(3*w,len(selection)*(h+34)),(26,39,41));ink=ImageDraw.Draw(can)
    for j,frame in enumerate(selection):
        for i,(im,(name,_)) in enumerate(zip(stills[frame],sources)):
            x=i*w;y=j*(h+34);can.paste(im.resize((w,h),Image.Resampling.LANCZOS),(x,y))
            ink.text((x+8,y+h+6),f"{name}   {frame/25:.2f} s",font=font(15),fill=(236,232,218))
    can.save(OUTPUT/"matched-speaking-stills.jpg",quality=93)
    (OUTPUT/"closeup-manifest.json").write_text(json.dumps({"same_utterance":plan["reply"],"seconds":seconds,
        "samples":count,"fps":25,"source_track":str(TAKE.relative_to(TAKE.parents[2])),"engine_order":[n for n,_ in sources],
        "body":"Original recorded SONIC G1 trajectory","face":"Original utterance's learned facial channels and waveform jaw envelope",
        "camera":"Same per-frame world-space view for all candidates, following DA3's head center."},indent=2)+"\n",encoding="utf-8")
    print(OUTPUT/"speaking-closeup.mp4",OUTPUT/"three-engine-speaking.mp4",flush=True)


if __name__=="__main__":main()

