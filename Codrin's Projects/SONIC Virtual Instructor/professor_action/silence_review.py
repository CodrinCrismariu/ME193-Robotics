"""Render real-speed, audio-matched quiet-motion comparisons from retained G1 traces."""
from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import soundfile as sf

from head_display.record_simulation import (AUDIO_RATE, FPS, HEIGHT, PANE, VIEW_HEIGHT, WIDTH,
                                           font, portrait_server, sample_audio, studio_lighting)
from professor_action.silence_audit import TURN_ROOT, digest, phrase_spans, read, source_file
from motion.sonic import ASSETS

PHASE_NAMES = {
    "digital_question": "Digital question · listening", "response_wait": "Waiting for reply",
    "leading_reply_silence": "Before the first audible word", "audible_speech": "Professor speaking",
    "intra_phrase_pause": "Pause inside the reply", "inter_phrase_pause": "Pause between phrases",
    "unclassified_reply_pause": "Pause in the reply", "speech_tail": "Professor finished · listening",
    "listening_idle": "Listening",
}
CLOCK_FIELDS = ("folder","question_sha256","voice_sha256","question_start_s","question_duration_s",
                "response_start_s","response_duration_s","question_path","voice_path")


def load_trace(path, duration):
    with np.load(path,allow_pickle=False) as trace:
        hz,times,poses = int(trace["fps"]),trace["time"],trace["poses"].copy()
    if hz!=50 or len(times)+1!=len(poses) or abs(len(times)/hz-duration)>1.e-6 or abs(times[0])>1.e-7:
        raise ValueError("Expected the original continuous 50 Hz session clock")
    if not np.isfinite(poses).all() or not np.allclose(times,np.arange(len(times))/hz,rtol=0.,atol=5.e-6):
        raise ValueError("Invalid motion or physics clock")
    return poses


def original_audio(doc, root, frames):
    mix = np.zeros(frames*AUDIO_RATE//FPS,np.float32)
    notes = []
    takes = []
    for turn in doc["turns"]:
        folder = root / turn["folder"]
        takes.append(folder)
        for track,schedule in (("question","question"),("voice","response")):
            src = source_file(folder,turn,track)
            offset=round(turn[f"{schedule}_start_s"]*AUDIO_RATE)
            signal=sample_audio(src)
            if signal.ndim!=1 or offset+len(signal)>len(mix):
                raise ValueError("Expected a mono source within its original playback slot")
            mix[offset:offset+len(signal)]=signal
            notes.append(dict(track=track,case=turn["case"],source_sha256=digest(src),start_s=offset/AUDIO_RATE,
                              sample_count=len(signal)))
    return mix, notes, takes


def excerpts(doc, audit):
    # Select the pause by the baseline only. The candidate does not affect the edit.
    rows=[p for p in audit["intervals"] if p["kind"] in ("intra_phrase_pause","inter_phrase_pause")
          and p["end_s"]-p["start_s"]>=.20 and not p["selected_spatial_overlap_s"]]
    worst=max(rows,key=lambda row:row["palm_surface_world_p95_m_s"])
    tail_start=min(p["start_s"] for p in audit["intervals"] if p["kind"]=="speech_tail" and p["turn"]==len(doc["turns"])-1)
    sections=[("Question & answer wait",0.,doc["turns"][0]["response_start_s"]+.04),
              ("Reply pause",worst["start_s"]-.84,worst["end_s"]+.84),
              ("Reply ending & room quiet",tail_start-.48,doc["duration_s"])]
    return [(name,math.floor(a*FPS+1.e-8),math.ceil(b*FPS-1.e-8)) for name,a,b in sections]


def phase_for(audit, seconds):
    return next(row for row in audit["intervals"] if row["start_s"]-1.e-6<=seconds<row["end_s"])


def load_face(browser, take):
    result=browser.execute_async_script("const done=arguments[1];setTake(arguments[0]).then(()=>done(true)).catch(e=>done(String(e)))",
                                        f"/take-{take}.json")
    if result is not True:
        raise RuntimeError(result)


def portrait(browser, at):
    payload=browser.execute_script("return captureFrame(arguments[0])",at)
    return Image.open(BytesIO(base64.b64decode(payload))).convert("RGB")


def trusted_caption(draw, text):
    face=font(25)
    lines=[""]
    for word in text.split():
        candidate=(lines[-1]+" "+word).strip()
        if lines[-1] and draw.textlength(candidate,font=face)>WIDTH-100:
            lines.append(word)
        else:
            lines[-1]=candidate
    if len(lines)>2:
        raise ValueError("The subtitle would extend outside the image")
    for i,line in enumerate(lines):
        draw.text((WIDTH/2,665+25*i),line,font=face,fill="#f2f5f2",anchor="mm")


def draw_sections(staging, sections, before, after, doc, timeline, takes):
    comparison = before is not None
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    studio_lighting(model)
    model.vis.global_.offwidth=max(PANE,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(VIEW_HEIGHT,model.vis.global_.offheight)
    data=mujoco.MjData(model)
    display=mujoco.MjvOption()
    display.sitegroup[:]=0
    camera=mujoco.MjvCamera()
    camera.azimuth,camera.elevation,camera.distance=156,-7,2.20
    framebase=Image.new("RGB",(WIDTH,HEIGHT),"#142323")
    headings=ImageDraw.Draw(framebase)
    headings.text((25,13),"Earlier rollout" if comparison else "Professor face",font=font(27,True),fill="#f2f5f2")
    headings.text((PANE+28,13),"Revised rollout" if comparison else "Unitree G1",font=font(27,True),fill="#f2f5f2")
    headings.text((WIDTH-24,26),"MATCHED PCM  /  REAL SPEED" if comparison else "LAPTOP SONIC  /  MUJOCO",
                  font=font(15,True),fill="#bad9cf",anchor="ra")
    captions=[]
    for source,slot in zip(takes,doc["turns"]):
        info=read(source/"voice.json")
        captions.append([(p["source_start_s"],p["source_start_s"]+p["seconds"],p["text"]) for p in info.get("phrases",[])])
        if not captions[-1]:
            captions[-1]=[(a,b,"") for a,b in phrase_spans(source,slot)]
    with ExitStack() as stack:
        browser=stack.enter_context(portrait_server(staging,takes)) if not comparison else None
        scene=stack.enter_context(mujoco.Renderer(model,width=PANE,height=VIEW_HEIGHT))
        writer=imageio_ffmpeg.write_frames(str(staging/"pictures.mp4"),(WIDTH,HEIGHT),fps=FPS,codec="libx264",
                                           quality=None,macro_block_size=2,ffmpeg_log_level="error",
                                           output_params=["-crf","20","-preset","veryfast","-threads","3"])
        writer.send(None);stack.callback(writer.close)
        active_take=-2
        neutral=None
        for title,start,stop in sections:
            for frame in range(start,stop):
                seconds=frame/FPS
                idx=frame*50//FPS
                row=phase_for(timeline,seconds+.0001)
                take=max(0,row["turn"])
                turn=doc["turns"][take]
                local=seconds-turn["response_start_s"]
                img=framebase.copy()
                labels=ImageDraw.Draw(img)
                if comparison:
                    camera.lookat[:]=[.35*before[idx,0],.35*before[idx,1],.70]
                    robots=(before[idx],after[idx]); starts=(0,WIDTH-PANE)
                else:
                    camera.lookat[:]=[.35*after[idx,0],.35*after[idx,1],.70]
                    if take!=active_take:
                        load_face(browser,take)
                        active_take=take
                    if 0<=local<turn["response_duration_s"]:
                        face=portrait(browser,local)
                    else:
                        if neutral is None:
                            neutral=portrait(browser,-1.)
                        face=neutral
                    img.paste(face,(0,55))
                    robots=(after[idx],); starts=(WIDTH-PANE,)
                for pose,x in zip(robots,starts):
                    data.qpos[:]=pose
                    mujoco.mj_forward(model,data)
                    scene.update_scene(data,camera=camera,scene_option=display)
                    img.paste(Image.fromarray(scene.render()),(x,55))
                label=PHASE_NAMES[row["kind"]]
                if title:
                    label=f"{title}  /  {label}  /  Original clock {seconds:.2f} s"
                labels.text((WIDTH/2,625),label,font=font(17,True),fill="#b8d9ca",anchor="mm")
                text=turn["question"] if row["kind"]=="digital_question" else ""
                if row["kind"]=="audible_speech":
                    text=next((line for a,b,line in captions[take] if a<=local<b),"")
                trusted_caption(labels,text)
                writer.send(np.asarray(img))
            print(f"Rendered {title or 'full continuous review'}",flush=True)


def encode_and_check(staging, output, mix, frames):
    wav=staging/"mix.wav"
    sf.write(wav,mix,AUDIO_RATE,subtype="PCM_16")
    target=staging/"verified.mp4"
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff,"-y","-v","error","-i",str(staging/"pictures.mp4"),"-i",str(wav),
                    "-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-b:a","160k","-movflags","+faststart",str(target)],check=True)
    probe=subprocess.run([ff,"-hide_banner","-v","info","-i",str(target),"-f","null",os.devnull],capture_output=True,text=True,check=True).stderr
    decoded_frames=int(re.findall(r"frame=\s*(\d+)",probe)[-1])
    if decoded_frames!=frames or f"{WIDTH}x{HEIGHT}" not in probe or "48000 Hz" not in probe:
        raise ValueError("Decoded media does not match the review timeline")
    raw=subprocess.check_output([ff,"-v","error","-i",str(target),"-vn","-ac","1","-ar",str(AUDIO_RATE),"-f","f32le","pipe:1"])
    samples=np.frombuffer(raw,"<f4")[:len(mix)]
    corr=float(np.dot(samples,mix)/(np.linalg.norm(samples)*np.linalg.norm(mix)))
    if corr<.99:
        raise ValueError(f"Decoded audio differs from the original clock ({corr:.5f})")
    target.replace(output)
    return dict(video_frames=decoded_frames,duration_s=frames/FPS,audio_rate_hz=AUDIO_RATE,dimensions=[WIDTH,HEIGHT],
                decoded_pcm_correlation=round(corr,6),video_bytes=output.stat().st_size,video_sha256=digest(output))


def build(args):
    old,new=read(args.baseline_timeline),read(args.candidate_timeline)
    a,b=([tuple(turn.get(field) for field in CLOCK_FIELDS) for turn in doc["turns"]] for doc in (old,new))
    if a!=b or old["duration_s"]!=new["duration_s"]:
        raise ValueError("Before and after must use the same unaltered audio clocks")
    before,after=load_trace(args.baseline_trace,old["duration_s"]),load_trace(args.candidate_trace,new["duration_s"])
    audit=read(args.baseline_audit)
    expected=audit["input_sha256"]
    if expected!={"timeline":digest(args.baseline_timeline),"trace":digest(args.baseline_trace)}:
        raise ValueError("The clip selection audit must belong to the earlier rollout")
    frames=round(old["duration_s"]*FPS)
    audio,sources,takes=original_audio(old,args.turns_root,frames)
    args.out.mkdir(parents=True,exist_ok=True)
    notes={"audio_sources":sources,"clock":"Original speed and common scheduled question/reply PCM",
           "earlier_trace_sha256":digest(args.baseline_trace),"revised_trace_sha256":digest(args.candidate_trace),"renders":{}}
    requests=[("quiet-comparison.mp4",before,excerpts(old,audit))]
    if not args.comparison_only:
        requests.append(("quiet-two-turn.mp4",None,[(None,0,frames)]))
    for filename, prior, sections in requests:
        with TemporaryDirectory(prefix="quiet-render-",dir=args.out) as workspace:
            stage=Path(workspace)
            draw_sections(stage,sections,prior,after,old,audit,takes)
            cuts=np.concatenate([audio[lo*AUDIO_RATE//FPS:hi*AUDIO_RATE//FPS] for _,lo,hi in sections])
            proof=encode_and_check(stage,args.out/filename,cuts,sum(hi-lo for _,lo,hi in sections))
            proof["source_sections"]=[dict(title=title,start_s=lo/FPS,end_s=hi/FPS) for title,lo,hi in sections]
            notes["renders"][filename]=proof
    (args.out/"verification.json").write_text(json.dumps(notes,indent=2)+"\n",encoding="utf-8")
    return notes


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("baseline-timeline","baseline-trace","baseline-audit","candidate-timeline","candidate-trace","out"):
        parser.add_argument("--"+option,type=Path,required=True)
    parser.add_argument("--turns-root",type=Path,default=TURN_ROOT)
    parser.add_argument("--comparison-only",action="store_true")
    build(parser.parse_args())
