"""Record completed Uno Q speech turns beside a locally integrated G1. Run as a module."""
import argparse
import base64
from contextlib import ExitStack, contextmanager
from functools import lru_cache, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import resample_poly
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
import soundfile as sf

from motion.sonic import ASSETS, rollout, session, summarize

ROOT = Path(__file__).resolve().parents[1]
FPS, AUDIO_RATE = 25, 48000
WIDTH, HEIGHT, PANE, VIEW_HEIGHT = 1280, 720, 639, 552
CAPTURE = """
import {createPortrait} from './portrait_scene.js';
const canvas=document.querySelector('canvas');
createPortrait(canvas).then(p=>{
  window.setTake=async url=>{window.take=await (await fetch(url)).json();};
  window.captureFrame=seconds=>{
    const speaking=seconds>=0 && seconds<take.seconds;
    if(!speaking)p.neutral();
    p.render(speaking ? take : null,seconds);
    return canvas.toDataURL('image/jpeg',.96).split(',')[1];
  };
  window.ready=true;
}).catch(e=>window.captureError=String(e));
"""
BUILD = """const es=require('esbuild'),fs=require('fs');
es.buildSync({stdin:{contents:fs.readFileSync(0,'utf8'),resolveDir:process.argv[1]},
bundle:true,nodePaths:[process.cwd()+'/node_modules'],outfile:process.argv[2]});"""


@contextmanager
def portrait_server(scratch, turns):
    (scratch/"index.html").write_text(
        f'<style>*{{margin:0}}canvas{{width:{PANE}px;height:{VIEW_HEIGHT}px;display:block}}</style><canvas></canvas>')
    shutil.copyfile(ROOT/"runs/uno-face/web/professor.glb",scratch/"professor.glb")
    for index, turn in enumerate(turns):
        shutil.copyfile(turn/"face.json",scratch/f"take-{index}.json")
    subprocess.run(["node","-e",BUILD,str(ROOT/"head_display"),str(scratch/"capture.js")],input=CAPTURE.encode(),
                   cwd=ASSETS/"tools/spark-renderer",check=True)
    with (scratch/"index.html").open("a") as html:
        html.write('<script src="/capture.js"></script>')
    class QuietFiles(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass
    server=ThreadingHTTPServer(("127.0.0.1",0),partial(QuietFiles,directory=str(scratch)))
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        options=Options()
        for flag in ("--headless=new","--window-size=840,740","--force-device-scale-factor=1",
                     "--no-proxy-server","--enable-unsafe-swiftshader","--autoplay-policy=no-user-gesture-required"):
            options.add_argument(flag)
        cache=Path.home()/".cache/selenium/chromedriver/win64"
        drivers=sorted(cache.glob("*/chromedriver.exe"),key=lambda f:f.stat().st_mtime,reverse=True)
        with webdriver.Chrome(options=options,service=Service(str(drivers[0])) if drivers else None) as browser:
            browser.get(f"http://127.0.0.1:{server.server_port}/")
            WebDriverWait(browser,90).until(lambda d:d.execute_script("return window.ready || window.captureError"))
            error=browser.execute_script("return window.captureError")
            if error:raise RuntimeError(error)
            yield browser
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@lru_cache(maxsize=8)
def font(size,bold=False):
    for name in (("segoeuib.ttf","DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf","DejaVuSans.ttf")):
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    return ImageFont.load_default(size=size)


def caption(draw, text, y):
    face=font(28)
    lines=[""]
    for word in text.split():
        line=(lines[-1]+" "+word).strip()
        if lines[-1] and draw.textlength(line,font=face)>WIDTH-100:lines.append(word)
        else:lines[-1]=line
    for i,line in enumerate(lines):
        draw.text((WIDTH/2,y+31*i),line,font=face,fill="#f4f3ed",anchor="ma")


def studio_lighting(model):
    # Only visual parameters change. All contacts, masses and controller inputs are original.
    for i in range(model.ntex):
        n=int(model.tex_width[i]*model.tex_height[i]*model.tex_nchannel[i])
        start=model.tex_adr[i]
        pixels=model.tex_data[start:start+n].reshape(-1,3)
        intensity=pixels.astype("float32").mean(axis=1,keepdims=True)
        lo,hi=np.min(intensity),np.max(intensity)
        normalized=(intensity-lo)/max(1,hi-lo)
        if model.texture(i).name=="groundplane":
            pixels[:]=np.array([77,89,87])+normalized*np.array([15,15,15])
        else:
            pixels[:]=np.array([40,54,57])+normalized*np.array([30,34,35])
    model.mat_reflectance[model.material("groundplane").id]=.025
    model.vis.rgba.haze[:]=[.18,.23,.24,1]
    model.vis.headlight.ambient[:]=[.45,.45,.45]
    model.light_dir[0]=[-.25,.38,-.89]


def sample_audio(path):
    audio,sr=sf.read(path,dtype="float32")
    g=math.gcd(sr,AUDIO_RATE)
    return resample_poly(audio,AUDIO_RATE//g,sr//g).astype("f4")


def conversation(turn,face,tokens,audio):
    # The uploaded WAV retains exactly nine 20 ms silent VAD windows at the end.
    trace=json.loads((turn/"presentation.json").read_text())
    mic=sample_audio(turn/"microphone.wav")
    speech_end=trace.get("prompt_speech_end_s",len(mic)/AUDIO_RATE-.18)
    cuts=face["phrase_cuts"]
    starts=np.asarray(trace["clip_starts_from_speech_end"])+speech_end
    if len(starts)==1:
        spans=[(starts[0],0.,len(audio)/AUDIO_RATE)]
    elif len(starts)==len(cuts):
        spans=[(start,a,b) for start,(_,a,b) in zip(starts,cuts)]
    else:raise ValueError("The browser did not schedule all the recorded phrases")
    with np.load(turn/"live.npz",allow_pickle=False) as live:
        indices=live["indices"]
        from head_display.proprioception import verify_references
        if np.any(np.diff(indices)<=0):raise ValueError("Out of order live references")
        verify_references(live,tokens)
        if "world_poses" in live:
            poses=live["world_poses"]
            ticks=live["world_epochs"]-trace["prompt_start_epoch"]
        else:
            poses=live["poses"]
            ticks=live["arrival_seconds"]+(float(live["first_epoch"])-trace["speech_end_epoch"])+speech_end
    end=max(spans[-1][0]+spans[-1][2]-spans[-1][1],ticks[-1]+.02)
    output=np.zeros(math.ceil(end*AUDIO_RATE)+1,dtype="f4")
    output[:len(mic)]=mic
    for at,a,b in spans:
        clip=audio[round(a*AUDIO_RATE):round(b*AUDIO_RATE)]
        offset=round(at*AUDIO_RATE)
        output[offset:offset+len(clip)]=clip
    return poses,ticks,spans,output,speech_end


def recorded_session(path,turns):
    from scipy.signal import correlate
    pcm=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(path),
                        "-ar",str(AUDIO_RATE),"-ac","1","-f","f32le","pipe:1"],stdout=subprocess.PIPE,check=True).stdout
    direct=np.frombuffer(pcm,"<f4")
    schedules=[json.loads((turn/"presentation.json").read_text()) for turn in turns]
    origin=schedules[0]["prompt_start_epoch"]
    starts=[s["prompt_start_epoch"]-origin for s in schedules]
    slots=[]
    end=0.
    for turn,view in zip(turns,schedules):
        slots.append((view["prompt_start_epoch"]-origin,turn/"microphone.wav"))
        for point in view["browser"]:
            slots.append((point["epoch"]-origin,turn/str(point["part"])/"voice.wav"))
        with np.load(turn/"live.npz") as live:
            end=max(end,float(live["first_epoch"])+live["arrival_seconds"][-1]+.02-origin)
    # A browser is allowed to suspend the recorder during digital silence.
    # Place its actual Opus-decoded samples at the original Web Audio times.
    # This preserves every measured wait, including those between the two questions.
    durations=[sf.info(file).duration for _,file in slots]
    end=max(end,max(at+dur for (at,_),dur in zip(slots,durations)))
    out=np.zeros(round(end*AUDIO_RATE)+1,dtype="f4");cursor=0;checks=[]
    direct=np.pad(direct,(0,AUDIO_RATE//4))
    for at,file in slots:
        reference=sample_audio(file)
        lo=max(0,cursor-round(.2*AUDIO_RATE))
        window=direct[lo:]
        corr=correlate(window.astype("f8"),reference.astype("f8"),mode="valid",method="fft")
        power=np.r_[0.,np.cumsum(window.astype("f8")**2)]
        length=len(reference)
        energy=(power[length:]-power[:-length])*np.dot(reference,reference)
        reference_power=float(np.dot(reference,reference))
        usable=energy>(.02*reference_power)**2
        if not usable.any():raise ValueError(f"Missing recorded audio for {file}")
        similarity=np.where(usable,corr/np.sqrt(np.maximum(1.e-12,energy)),-1.)
        peak=lo+int(np.argmax(similarity))
        fragment=direct[peak:peak+length]
        score=float(np.dot(fragment,reference)/max(1.e-10,np.linalg.norm(fragment)*np.linalg.norm(reference)))
        if score<.65:raise ValueError(f"Recorded audio does not match {file}: {score:.3f}")
        offset=round(at*AUDIO_RATE)
        out[offset:offset+len(fragment)]=fragment;cursor=peak+len(reference)
        checks.append(dict(part=str(file.relative_to(turns[0].parent)),browser_seconds=round(at,5),recorded_seconds=round(peak/AUDIO_RATE,5),waveform_correlation=round(score,4)))
    (Path(path).parent/"recording-sync.json").write_text(json.dumps(checks,indent=2))
    offsets=[row["recorded_seconds"]-row["browser_seconds"] for row in checks]
    origin_sample=round(offsets[0]*AUDIO_RATE)
    continuous=max(abs(delta-offsets[0]) for delta in offsets)<.12
    if continuous:
        length=len(out)
        out=direct[origin_sample:origin_sample+length]
        out=np.pad(out,(0,max(0,length-len(out))))
    (Path(path).parent/"mix-verification.json").write_text(json.dumps({
        "source": str(path), "continuous_opus": bool(continuous),
        "max_clock_deviation_s": round(max(abs(delta-offsets[0]) for delta in offsets),5),
        "minimum_waveform_correlation": min(row["waveform_correlation"] for row in checks)
    },indent=2))
    return out,starts


def record(turns, output, timed=False, direct_audio=None):
    output=output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    studio_lighting(model)
    visible=mujoco.MjvOption()
    visible.sitegroup[:]=0
    model.vis.global_.offwidth=max(PANE,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(VIEW_HEIGHT,model.vis.global_.offheight)
    camera=mujoco.MjvCamera()
    camera.azimuth=156
    camera.elevation=-7
    camera.distance=2.23
    data=mujoco.MjData(model)
    decoder=session("model_decoder")
    frame_base=Image.new("RGB",(WIDTH,HEIGHT),"#152323")
    d=ImageDraw.Draw(frame_base)
    d.text((30,18),"Professor face",font=font(27,True),fill="#f4f3ed")
    d.text((609,26),"UNO Q",font=font(15,True),fill="#bedbd1",anchor="ra")
    d.text((671,18),"Unitree G1",font=font(27,True),fill="#f4f3ed")
    d.text((1250,26),"SONIC  /  MuJoCo",font=font(15,True),fill="#bedbd1",anchor="ra")
    receipts=[]
    samples=[]
    direct,recorded_at=recorded_session(direct_audio,turns) if direct_audio is not None else (None,None)
    with TemporaryDirectory(dir=output.parent) as temp, ExitStack() as stack:
        scratch=Path(temp)
        browser=stack.enter_context(portrait_server(scratch,turns))
        renderer=stack.enter_context(mujoco.Renderer(model,height=VIEW_HEIGHT,width=PANE))
        writer=imageio_ffmpeg.write_frames(str(scratch/"pictures.mp4"),(WIDTH,HEIGHT),fps=FPS,
                    codec="libx264",quality=None,macro_block_size=2,ffmpeg_log_level="error",
                    output_params=["-crf","18","-preset","veryfast","-threads","3"])
        writer.send(None)
        stack.callback(writer.close)
        for j,turn in enumerate(turns):
            face=json.loads((turn/"face.json").read_text())
            voice=json.loads((turn/"voice.json").read_text())
            prompt=(turn/"prompt.txt").read_text(encoding="utf-8").strip() if (turn/"prompt.txt").is_file() else ""
            audio_file=turn/"voice.wav"
            if face["source_sha256"]!=hashlib.sha256(audio_file.read_bytes()).hexdigest():
                raise ValueError(f"Face/audio mismatch in {turn}")
            tokens=np.load(turn/"sonic-tokens.npy",allow_pickle=False)
            if tokens.ndim!=2 or tokens.shape[1]!=64 or not np.isfinite(tokens).all():
                raise ValueError(f"Invalid SONIC reference in {turn}")
            y=sample_audio(audio_file)
            if timed:
                poses,ticks,spans,y,speech_end=conversation(turn,face,tokens,y)
            else:
                poses=rollout(tokens,model,decoder)
                ticks=np.arange(1,len(poses))/50
                spans=[(0.,0.,face["seconds"])]
                speech_end=None
            count=math.ceil(max(ticks[-1],len(y)/AUDIO_RATE)*FPS-1e-7)
            if direct is not None:
                next_start=recorded_at[j+1] if j+1<len(turns) else len(direct)/AUDIO_RATE
                count=round(next_start*FPS)-round(recorded_at[j]*FPS)
            else:
                samples.append(np.pad(y,(0,count*(AUDIO_RATE//FPS)-len(y))))
            receipt=dict(source=turn.name,question=prompt,seconds=count/FPS,reference_frames=len(tokens),
                         first_video_frame=sum(r["video_frames"] for r in receipts),
                         video_frames=count,spoken_text=voice["spoken_text"],**summarize(model,poses))
            receipts.append(receipt)
            receipt["controller"]="live 50 Hz subscriber" if timed else "50 Hz rollout of board references"
            receipt["motion_after_speech_s"]=round(max(0,len(tokens)/50-face["seconds"]),3)
            loaded=browser.execute_async_script("const done=arguments[arguments.length-1];setTake(arguments[0]).then(()=>done(true)).catch(e=>done(String(e)))",f"/take-{j}.json")
            if loaded is not True:raise RuntimeError(loaded)
            cuts=face["phrase_cuts"]
            idle_panel=None
            for i in range(count):
                t=i/FPS
                source=next((a+t-at for at,a,b in spans if at<=t<at+b-a),-1.)
                if source>=0 or idle_panel is None:
                    face_jpg=browser.execute_script("return captureFrame(arguments[0])",source)
                    panel=Image.open(BytesIO(base64.b64decode(face_jpg))).convert("RGB")
                    if source<0:idle_panel=panel
                else:panel=idle_panel
                tick=int(np.searchsorted(ticks,t,side="right"))
                data.qpos[:]=poses[tick]
                mujoco.mj_forward(model,data)
                camera.lookat[:]=[.4*poses[tick,0],.4*poses[tick,1],.70]
                renderer.update_scene(data,camera=camera,scene_option=visible)
                img=frame_base.copy()
                img.paste(panel,(0,62))
                img.paste(Image.fromarray(renderer.render()),(WIDTH-PANE,62))
                line=next((line for line,a,b in cuts if a<=source<b),"")
                if timed and t<spans[0][0]:
                    line="Listening" if t<speech_end else f"Waiting for the first word   {t-speech_end:.1f} s"
                if timed and t>=spans[-1][0]+spans[-1][2]-spans[-1][1] and receipt["motion_after_speech_s"]>.1:
                    line="Speech ended · learned settling motion"
                elif not timed and t>=face["seconds"] and receipt["motion_after_speech_s"]>.1:
                    line="Speech ended · learned settling motion"
                if timed and t>ticks[-1]+.06:line="Listening"
                overlay=ImageDraw.Draw(img)
                if prompt:overlay.text((WIDTH/2,623),prompt,font=font(17),fill="#a9c9bf",anchor="ma")
                if line:caption(overlay,line,651 if prompt else 637)
                writer.send(np.asarray(img))
                if i==(round((spans[0][0]+1)*FPS) if timed else count//2):
                    img.save(output.with_name(output.stem+f"-{j+1}.jpg"),quality=90)
            print(turn.name,receipt,flush=True)
        writer.close()
        sf.write(scratch/"audio.wav",direct if direct is not None else np.concatenate(samples),AUDIO_RATE,subtype="PCM_16")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-v","error","-i",str(scratch/"pictures.mp4"),
                        "-i",str(scratch/"audio.wav"),"-map","0:v:0","-map","1:a:0","-c:v","copy",
                        "-c:a","aac","-b:a","160k","-movflags","+faststart",str(output)],check=True)
    output.with_suffix(".json").write_text(json.dumps(dict(fps=FPS,audio_rate=AUDIO_RATE,direct_audio=str(direct_audio) if direct_audio else None,takes=receipts),indent=2))
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("turns",type=Path,nargs="+",help="Completed board turn directories in playback order")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--conversation",action="store_true",help="Use the live controller trace, captured microphone and original browser playback times")
    parser.add_argument("--direct-audio",type=Path,help="Uncut, digitally recorded Web Audio mix for the whole session")
    args=parser.parse_args()
    print(record(args.turns,args.output,args.conversation,args.direct_audio))

