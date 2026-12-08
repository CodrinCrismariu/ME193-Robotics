"""Render fresh voice-motion recordings at their observed playback timestamps."""
from argparse import ArgumentParser
from contextlib import ExitStack, closing
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from head_display.record_simulation import (
    AUDIO_RATE, FPS, WIDTH, HEIGHT, PANE, VIEW_HEIGHT, font, portrait_server, sample_audio, studio_lighting,
)
from professor_action.silence_review import encode_and_check, load_face, portrait
from motion.sonic import ASSETS


LABELS = {
    "explanation": "Feedback control",
    "narrated-bow": "Bow during an explanation",
    "left-high-five": "Left-handed high five and step back",
    "long-explanation": "Stereo camera depth",
    "matrix-and-mqtt": "LED matrix and MQTT",
    "yaw-text": "Read yaw",
}


def sections(turn, clock, trace_turns, owners, end_cap):
    start = turn["start"]
    motion = turn["result"].get("motion_turn")
    active = clock[(owners == "kimodo") & (trace_turns == motion)] if motion else []
    clips = turn.get("captured_clips", [])
    begin = min((clip["start"] for clip in clips), default=math.inf)
    onset = min(begin, float(active[0]) if len(active) else math.inf, turn["completed"])
    stop = min(end_cap, turn["completed"] + 1.1)
    prompt_end = start + turn["question_s"]
    # Preserve the prompt, audio gaps inside the answer and actual motion.
    # A single labeled cut removes the idle time before the first response.
    if onset - prompt_end > 3.:
        return [(start, prompt_end + .24), (onset - .55, stop)], True
    return [(start, stop)], False


def fit_caption(draw, text, width, y):
    typeface = font(23)
    row = ""
    for word in text.split():
        candidate = (row + " " + word).strip()
        if row and draw.textlength(candidate,font=typeface) > width:
            draw.text((WIDTH/2,y),row,font=typeface,fill="#f1f5f2",anchor="mt")
            y += 26
            row = word
        else:
            row = candidate
    draw.text((WIDTH/2,y),row,font=typeface,fill="#f1f5f2",anchor="mt")


def add_track(mix, clip, source_at, part_offset, interval, output_frame):
    lo, hi = interval
    first = max(source_at, lo)
    last = min(source_at + len(clip)/AUDIO_RATE - part_offset, hi)
    if last <= first:
        return
    dst = output_frame * (AUDIO_RATE//FPS) + round((first-lo)*AUDIO_RATE)
    src = round((first-source_at+part_offset)*AUDIO_RATE)
    count = min(round((last-first)*AUDIO_RATE),len(clip)-src,len(mix)-dst)
    if count>0:
        mix[dst:dst+count] += clip[src:src+count]


def status_for(turn, elapsed, ready, owner, at_end, shortened):
    if at_end:
        result=turn["result"]
        if result["state"]!="done":
            return result.get("error","Request incomplete")
        if result.get("displayed") and turn.get("independent_mqtt_ack"):
            return 'LED matrix confirmed “Hi” · MQTT reply received'
        if result.get("yaw_deg") is not None:
            return f"Simulated IMU yaw {result['yaw_deg']:.2f}°"
        return "Request completed"
    if elapsed<turn["question_s"]:
        return "Scripted digital input" if turn["input_transport"]=="scripted digital audio" else "Scripted command preview"
    if owner=="kimodo":
        return "Kimodo motion · SONIC"
    if owner=="speech":
        return "ECHO-G body language · SONIC"
    if ready:
        return "Uno Q professor speaking"
    seconds=turn.get("first_audible_seconds_after_input")
    if shortened and seconds is not None:
        return f"{seconds:.1f} s to first word · initial wait shortened"
    if shortened:
        return f"{turn['completed']-turn['start']-turn['question_s']:.1f} s after the command · initial wait shortened"
    return "Waiting for the response"


def record(capture, recording, output):
    report=json.loads((recording/"report.json").read_text(encoding="utf8"))
    turns=report["turns"]
    with np.load(recording/"physics/session.npz",allow_pickle=False) as source:
        clock,poses,owners,trace_turns=(source[key] for key in ("clock","poses","owners","turns"))
    if np.any(np.diff(clock)<=0):
        raise ValueError("Expected a strictly monotonic SONIC clock")
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    studio_lighting(model)
    model.vis.global_.offwidth=max(PANE,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(VIEW_HEIGHT,model.vis.global_.offheight)
    view=mujoco.MjvOption()
    view.sitegroup[:]=0
    camera=mujoco.MjvCamera()
    camera.azimuth,camera.elevation,camera.distance=135,-4,2.25
    data=mujoco.MjData(model)
    takes=list(dict.fromkeys(capture/clip["source"] for turn in turns for clip in turn.get("captured_clips",[])))
    output.mkdir(parents=True,exist_ok=True)
    output_receipts={}
    with TemporaryDirectory(prefix="stack-recording-") as tmp, ExitStack() as stack:
        scratch=Path(tmp)
        browser=stack.enter_context(portrait_server(scratch,takes))
        renderer=stack.enter_context(mujoco.Renderer(model,width=PANE,height=VIEW_HEIGHT))
        neutral=portrait(browser,-1.)
        loaded=None
        for index,turn in enumerate(turns):
            name=turn["case"]
            if turn["result"]["state"]!="done":
                print(f"{name} · {turn['result'].get('error','incomplete')}",flush=True)
            end_cap=turns[index+1]["start"] if index+1<len(turns) else clock[-1]
            spans,shortened=sections(turn,clock,trace_turns,owners,end_cap)
            frames=[max(1,round((b-a)*FPS)) for a,b in spans]
            mix=np.zeros(sum(frames)*(AUDIO_RATE//FPS),dtype="f4")
            clips=turn.get("captured_clips",[])
            pcm=[sample_audio(capture/(name+".wav")),*(sample_audio(capture/x["source"]/"voice.wav") for x in clips)]
            cursor=0
            for interval,count in zip(spans,frames):
                # A rounded video boundary also defines the exact output audio slice.
                fitted=(interval[0],interval[0]+count/FPS)
                add_track(mix,pcm[0],turn["start"],0.,fitted,cursor)
                for clip,samples in zip(clips,pcm[1:]):
                    add_track(mix,samples,clip["start"],clip["offset"],fitted,cursor)
                cursor+=count
            canvas=Image.new("RGB",(WIDTH,HEIGHT),"#152323")
            title=ImageDraw.Draw(canvas)
            title.text((25,13),"Uno Q professor",font=font(27,True),fill="#eef5ef")
            title.text((PANE+28,13),"Unitree G1 · SONIC simulation",font=font(27,True),fill="#eef5ef")
            fit_caption(title,turn["prompt"],WIDTH-120,657)
            writer=imageio_ffmpeg.write_frames(str(scratch/"pictures.mp4"),(WIDTH,HEIGHT),fps=FPS,
                    codec="libx264",quality=None,macro_block_size=2,ffmpeg_log_level="error",
                    output_params=["-crf","22","-preset","veryfast","-threads","3"])
            with closing(writer):
                writer.send(None)
                for (start,stop),count in zip(spans,frames):
                    for i in range(count):
                        t=start+i/FPS
                        active=next((clip for clip in clips if clip["start"]<=t<clip["start"]+clip["seconds"]),None)
                        face=neutral
                        if active:
                            take=takes.index(capture/active["source"])
                            if loaded!=take:
                                load_face(browser,take)
                                loaded=take
                            face=portrait(browser,t-active["start"]+active["offset"])
                        row=int(np.clip(np.searchsorted(clock,t,side="right")-1,0,len(clock)-1))
                        pose=poses[row]
                        data.qpos[:]=pose
                        mujoco.mj_forward(model,data)
                        camera.lookat[:]=[.35*pose[0],.35*pose[1],.71]
                        renderer.update_scene(data,camera=camera,scene_option=view)
                        image=canvas.copy()
                        image.paste(face,(0,55))
                        image.paste(Image.fromarray(renderer.render()),(WIDTH-PANE,55))
                        line=status_for(turn,t-turn["start"],active,owners[row],t>=turn["completed"],shortened)
                        ImageDraw.Draw(image).text((WIDTH/2,631),line[:106],font=font(17,True),
                                                   fill="#b9dcce",anchor="mm")
                        writer.send(np.asarray(image))
            clip=output/(name+".mp4")
            media=encode_and_check(scratch,clip,mix,sum(frames))
            output_receipts[name]=dict(file=clip.name,title=LABELS.get(name,name),media=media,
                                      initial_wait_shortened=shortened,status=turn["result"]["state"],
                                      first_audible_s=turn.get("first_audible_seconds_after_input"),
                                      source_intervals_s=[[a-turn["start"],b-turn["start"]] for a,b in spans])
            (output/"videos.json").write_text(json.dumps(output_receipts,indent=2)+"\n",encoding="utf8")
            print(name,media,flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--capture",type=Path,required=True)
    parser.add_argument("--recording",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    record(args.capture,args.recording,args.output)


if __name__=="__main__":
    main()
