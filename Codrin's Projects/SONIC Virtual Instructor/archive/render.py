"""Render one physics trajectory twice, with robot meshes and a link-following instructor."""
from pathlib import Path
from contextlib import ExitStack, closing
import os
import subprocess
import tempfile
import numpy as np
import mujoco
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, ImageOps
import avatar
from avatar import display_model
from likeness.appearance_render import photographic_frame
from avatar_rig import Rig
from sonic import FPS, body_metrics
from speech import mouth_envelope

WIDTH,HEIGHT=1008,614
PW,PH=496,382
VIDEO_FPS=25
PAPER=(19,26,34)
INK=(238,242,241)
HINT=(159,181,184)
MINT=(107,216,191)


def font(size,bold=False):
    choices=[("C:/Windows/Fonts/seguisb.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
             "/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if bold else "")+".ttf"]
    for path in choices:
        if Path(path).exists():
            return ImageFont.truetype(path,size)
    return ImageFont.load_default()


def lines(draw,text,face,width):
    result=[]
    current=""
    for word in text.split():
        trial=(current+" "+word).strip()
        if current and draw.textlength(trial,font=face)>width:
            result.append(current)
            current=word
        else:
            current=trial
    return result+[current]


def layout(plan,synthetic_voice=True,instructor_label="INSTRUCTOR AVATAR"):
    base=Image.new("RGB",(WIDTH,HEIGHT),PAPER)
    draw=ImageDraw.Draw(base)
    heading="SIMULATED INSTRUCTOR  /  SYNTHETIC VOICE" if synthetic_voice else "SIMULATED INSTRUCTOR"
    draw.text((24,9),heading,font=font(16,True),fill=MINT)
    prompt_font=font(26,True)
    wrapped=lines(draw,plan["prompt"],prompt_font,WIDTH-48)
    if len(wrapped)>2:
        prompt_font=font(18,True)
        wrapped=lines(draw,plan["prompt"],prompt_font,WIDTH-48)
    draw.multiline_text((24,32),"\n".join(wrapped[:2]),font=prompt_font,fill=INK,spacing=1)
    for x,label in ((16,"UNITREE G1   /   SONIC"),(PW+20,instructor_label)):
        draw.text((x,99),label,font=font(14,True),fill=HINT)
    draw.line((18,508,WIDTH-18,508),fill=(56,71,78),width=1)
    draw.text((24,517),"SPOKEN REPLY",font=font(14,True),fill=MINT)
    face=font(21)
    reply=lines(draw,plan["reply"],face,WIDTH-48)
    if len(reply)>2:
        face=font(16)
        reply=lines(draw,plan["reply"],face,WIDTH-48)
    draw.multiline_text((24,540),"\n".join(reply),font=face,fill=INK,spacing=2)
    return base


def render_video(plan, poses, directory, voice=None, include_audio=True, detail=None, avatar_style=None,
                 word_spans=None, quality="quick", progress=None):
    directory=Path(directory)
    native=None
    if ((avatar_style or "").lower() in ("vincent","auto")
            or (avatar_style is None and os.environ.get("INSTRUCTOR_AVATAR","").lower()=="vincent")):
        from human_base.runtime import selected_character
        avatar_style=selected_character(avatar_style)
    if avatar_style=="vincent":
        from human_base.runtime import render_character
        native=render_character(plan,poses,directory,voice,include_audio,quality,word_spans,progress)
    fps=native["video_fps"] if native else VIDEO_FPS
    sim_fps=native["control_hz"] if native else FPS
    envelope=mouth_envelope(voice,fps) if not native else []
    count=native["video_frames"] if native else max(int(np.ceil((len(poses)-1)*fps/sim_fps))+1,len(envelope)+6)
    models=[display_model(False)]
    if not native:
        models.append(display_model(True,style=avatar_style))
    performance = None
    if not native and avatar.selected_style(avatar_style) == "animated" and (directory/"trajectory.npz").is_file():
        from stylized.facial_channels import read_performance, apply_performance
        with np.load(directory/"trajectory.npz",allow_pickle=False) as archive:
            performance = read_performance(archive)
    data=[mujoco.MjData(m) for m in models]
    rig=None if native else Rig(models[0],models[1],poses,voice,plan.get("motion",""),detail=detail,word_spans=word_spans)
    opt=mujoco.MjvOption()
    opt.geomgroup[3]=0
    cam=mujoco.MjvCamera()
    cam.azimuth=159
    cam.elevation=-9
    cam.distance=2.38
    base=layout(plan,synthetic_voice=voice is not None and include_audio,
                instructor_label="VINCENT  /  CLAY PROFESSOR" if native else "INSTRUCTOR AVATAR")
    features=body_metrics(models[0],poses)
    body=features["points"]-features["points"][:,:1,:]
    wrists=np.linalg.norm(body[:,4:6]-body[:1,4:6],axis=2).max(axis=1)
    active=wrists+.7*np.abs(features["pitch"]-features["pitch"][0])+.1*np.abs(features["yaw"]-features["yaw"][0])+np.abs(poses[:,2]-poses[0,2])
    featured=min(count-1,round(float(np.argmax(active))*fps/sim_fps))
    movie=directory/"demo.mp4"
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        scratch=Path(scratch)
        silent=scratch/"silent.mp4"
        encoding=["-threads","2"]
        if native:
            encoding.extend(["-metadata","comment="+native["character_credit"]])
        writer=imageio_ffmpeg.write_frames(str(silent),(WIDTH,HEIGHT),fps=fps,codec="libx264",
                 quality=8,macro_block_size=2,ffmpeg_log_level="error",output_params=encoding)
        with ExitStack() as stack:
            renderers=[stack.enter_context(mujoco.Renderer(m,height=PH,width=PW)) for m in models]
            if native:
                if progress:
                    progress("Combining Vincent with the matching G1 simulation")
                reader=stack.enter_context(closing(imageio_ffmpeg.read_frames(str(directory/native["character_video"]))))
                size=next(reader)["size"]
            writer.send(None)
            try:
                for frame in range(count):
                    tick=min(round(frame*sim_fps/fps),len(poses)-1)
                    pose=poses[tick]
                    cam.lookat[:]=[.40*pose[0],.40*pose[1],.77]
                    amount=envelope[frame] if frame<len(envelope) else 0
                    image=base.copy()
                    for col,(r,m,d) in enumerate(zip(renderers,models,data)):
                        if col:
                            rig.apply(d,tick,pose)
                            avatar.update_speech_mouth(m,d,amount)
                            if performance is not None:
                                apply_performance(m,d,performance,frame/fps)
                        else:
                            d.qpos[:]=pose
                        mujoco.mj_forward(m,d)
                        r.update_scene(d,camera=cam,scene_option=opt if col else None)
                        pixels=photographic_frame(r,m) if col else r.render()
                        image.paste(Image.fromarray(pixels),(4+col*(PW+8),122))
                    if native:
                        pixels=Image.frombytes("RGB",size,next(reader))
                        panel=ImageOps.pad(pixels,(PW,PH),method=Image.Resampling.LANCZOS,color=PAPER)
                        image.paste(panel,(PW+12,122))
                    if frame==featured:
                        image.save(scratch/"preview.png")
                    writer.send(np.asarray(image).tobytes())
            finally:
                writer.close()
        if voice is None or not include_audio:
            silent.replace(movie)
        else:
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y",
                    "-i",str(silent),"-i",str(voice),"-map","0:v:0","-map","1:a:0",
                    "-c:v","copy","-c:a","aac","-b:a","96k","-movflags","+faststart",str(scratch/"voiced.mp4")],check=True)
            (scratch/"voiced.mp4").replace(movie)
        (scratch/"preview.png").replace(directory/"preview.png")
    return {**(native or {}),"avatar_style":"vincent" if native else avatar.selected_style(avatar_style),
            "video":movie.name,"preview":"preview.png","video_fps":fps,"video_frames":count,
            "audio":voice.name if voice and include_audio else None,"peak_motion_frame":featured}

