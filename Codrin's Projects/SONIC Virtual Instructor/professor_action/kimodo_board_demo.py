"""Capture scripted digital input, Uno playback, and the laptop's actual SONIC session."""
import argparse
import hashlib
import io
import json
from contextlib import ExitStack
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlparse
from urllib.request import Request,urlopen
from uuid import uuid4

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw
import soundfile as sf
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

from head_display.record_simulation import AUDIO_RATE,FPS,HEIGHT,PANE,VIEW_HEIGHT,WIDTH,font,portrait_server,sample_audio,studio_lighting
from professor_action.silence_review import encode_and_check,load_face,portrait,trusted_caption
from motion.sonic import ASSETS,ROOT
from head_display.mqtt_service import DEFAULT_BROKER


DEMO_QUESTIONS = {
    "explanation":"In two sentences, explain why a robot uses feedback control.",
    "narrated-bow":"Bend forward from the waist into a bow and return upright, while you explain feedback control. "
                   "Reach the bottom of your bow when you say the words corrects the error.",
    "left-high-five":"Give a left-handed high five, lower your left arm, then take one step back.",
    "matrix-and-mqtt":'Type "Hi" on the LED matrix and reply on MQTT topic {topic} with message "I am done".',
}
STACK_QUESTIONS = dict(DEMO_QUESTIONS,**{
    "long-explanation": "Explain how a robot uses cameras, encoders and feedback control. Give at least five complete sentences.",
    "stationary": "Explain why feedback is useful. Keep still without gesturing.",
    "yaw": "Read the current yaw and tell me the result aloud.",
    "yaw-text": "Read the current yaw from the IMU.",
    "interrupt": "Explain in three sentences how ultrasound measures distance.",
})
PAYLOAD = ("head_display/service.py","head_display/tutor.py","head_display/tutor_tools.py",
           "head_display/kimodo_turn.py","head_display/streaming.py","head_display/speech_activity.py",
           "head_display/phrases.py","head_display/voice.py","head_display/vits_voice.py",
           "head_display/tutor_preview.py","head_display/playback_cancel.py","head_display/mqtt_service.py")
NATIVE_PAYLOAD = ("motion/__init__.py","motion/speech_features.py","head_display/block_runtime.py","head_display/token_runtime.py",
                  "head_display/listening_control.py","head_display/standing-reference.npy","head_display/remote_tokens.py")
WINDOWLESS = getattr(subprocess,"CREATE_NO_WINDOW",0)


def http(base,path,body=None,timeout=5,*,raw=False):
    headers={}
    if isinstance(body,dict):
        body=json.dumps(body).encode()
        headers["Content-Type"]="application/json"
    elif body is not None:
        headers["Content-Type"]="audio/wav"
    with urlopen(Request(base+path,data=body,headers=headers),timeout=timeout) as response:
        if not raw and response.headers.get_content_type()=="application/json":
            return json.load(response)
        return response.read()


def connect_board():
    sys.path.insert(0,str(Path.home()/"Documents/ArduinoApps/tools"))
    import deploy
    try:
        transport,target=deploy.find_board()
    except SystemExit as error:
        raise ConnectionError(str(error)) from error
    if transport!="ssh":
        raise RuntimeError("The private demo tunnel needs the existing SSH connection to the Uno")
    return ["ssh",*deploy.SSH_OPTS,target]


def isolate_board(ssh,identity,name,port,bridge,log,*,segments=False,telemetry_port=None,broker=DEFAULT_BROKER,
                  broker_forward_port=None,stream_tutor=True,display_asr=False,mqtt=True,sentence_speech=False,
                  voice_threads=2,fast_phrases=False,private_tutor_nice=None,private_tutor_threads=4,
                  tutor_preview=False,display_voice=False,sentence_continuations="0",native=False,
                  display_words=False,display_instruction=False,display_motion_tokens=False,lifetime=960):
    if type(lifetime) is not int or lifetime<60:
        raise ValueError("Expected an isolated service lifetime of at least one minute")
    path=f"/tmp/sonic-kimodo-{identity}"
    buffer=io.BytesIO()
    from head_display.package import WEB,build_face_player
    build_face_player()
    with tarfile.open(fileobj=buffer,mode="w") as tar:
        tar.add(WEB/"face.js","web/face.js")
        tar.add(ROOT/"head_display/index.html","web/index.html")
        payload=PAYLOAD+NATIVE_PAYLOAD if native else PAYLOAD
        for name_of_file in payload:
            tar.add(ROOT/name_of_file,name_of_file)
    native_links=('for f in language character data; do '
                  'ln -s "$data/$f" "$f"; done && ') if native else ''
    command=(
        f"umask 077 && mkdir -m 700 {path} && cd {path} && tar -mxf - && mkdir turns logs && "
        'data="$HOME/sonic-instructor" && '
        'for f in models private calibration.npz bin assets vendor; do ln -s "$data/$f" "$f"; done && '
        + native_links +
        'for f in "$data/head_display/"*; do '
        'n=$(basename "$f"); test -e "head_display/$n" || ln -s "$f" "head_display/$n"; done && '
        'for f in professor.glb speech-input.js; do ln -s "$data/web/$f" "web/$f"; done && '
        'ln -s "$data/turns/welcome" turns/welcome' 
    )
    subprocess.run([*ssh[:-1],"-T",ssh[-1],command],input=buffer.getvalue(),check=True,creationflags=WINDOWLESS)
    broker_args=f"--mqtt --broker {shlex.quote(broker)}" if mqtt else ""
    tutor_launch='''llm=$(ps -C llama-server -o args= | awk '/LFM2.5-1.2B/{ for (i=1; i<NF; i++) if ($i=="--port") print $(i+1) }' | head -1)
test -n "$llm"'''
    service_prefix="exec "
    service_wait=""
    if private_tutor_nice is not None:
        from head_display.tutor import MODEL
        tutor_launch=f'''
if ! awk '/^MemAvailable:/ {{ok=($2>=1100000)}} END {{exit !ok}}' /proc/meminfo; then
    echo 'Insufficient available memory to start a separate benchmark tutor' >&2
    exit 1
fi
mkdir prefix
llm={port+100}
timeout {lifetime} nice -n {int(private_tutor_nice)} "$data/bin/llama-b12847/llama-server" \
    -m "$data/models/{MODEL}" --host 127.0.0.1 --port "$llm" \
    -t {int(private_tutor_threads)} -tb 4 -c 2048 -np 1 -b 128 --no-webui --poll 0 --poll-batch 0 \
    --no-warmup --slot-save-path "$PWD/prefix" --log-disable >logs/benchmark-tutor.log 2>&1 &
tutor_pid=$!
echo "$tutor_pid" > tutor.pid
trap 'kill -TERM "$tutor_pid" 2>/dev/null || true; wait "$tutor_pid" 2>/dev/null || true' EXIT
for attempt in $(seq 1 80); do
    if curl --silent --fail --max-time 1 "http://127.0.0.1:$llm/health" >/dev/null; then break; fi
    kill -0 "$tutor_pid"
    sleep .25
done
curl --silent --fail --max-time 1 "http://127.0.0.1:$llm/health" >/dev/null
'''
        service_prefix=""
        service_wait=''' &
service_pid=$!
trap 'kill -TERM "$service_pid" 2>/dev/null || true; exit 143' TERM INT HUP
wait "$service_pid"'''
    motion_env = f'''export INSTRUCTOR_ACTION_HEAD=tokens
export INSTRUCTOR_TOKEN_BUNDLE=tokens-native
export INSTRUCTOR_PARTIAL_OPENING=1
export INSTRUCTOR_NATIVE_VOICE_PORT={bridge if display_voice else "''"}''' if native else (
        f"export INSTRUCTOR_KIMODO_BRIDGE=http://127.0.0.1:{bridge}")
    launch=f'''
set -eu
cd {path}
data="$HOME/sonic-instructor"
{tutor_launch}
export PYTHONPATH="$PWD:$data"
{motion_env}
export INSTRUCTOR_TUTOR_LOCAL_SERVER="http://127.0.0.1:$llm"
export INSTRUCTOR_VITS_BUNDLE=piper-professor-070-clock
export INSTRUCTOR_ASR={"whisper" if segments else "moonshine-base"}
export INSTRUCTOR_MOTION_SEGMENTS={int(segments)}
export INSTRUCTOR_STREAM_TUTOR={int(stream_tutor)}
export INSTRUCTOR_DISPLAY_ASR={int(display_asr)}
export INSTRUCTOR_SENTENCE_SPEECH={int(sentence_speech)}
export INSTRUCTOR_SENTENCE_CONTINUATIONS={shlex.quote(sentence_continuations)}
export INSTRUCTOR_VOICE_THREADS={int(voice_threads)}
export INSTRUCTOR_FAST_PHRASES={int(fast_phrases)}
export INSTRUCTOR_TUTOR_PREVIEW={int(tutor_preview)}
export INSTRUCTOR_DISPLAY_VOICE={int(display_voice)}
export INSTRUCTOR_DISPLAY_MOTION_WORDS={int(display_words)}
export INSTRUCTOR_DISPLAY_INSTRUCTION_WORDS={int(display_instruction)}
export INSTRUCTOR_DISPLAY_MOTION_TOKENS={int(display_motion_tokens)}
export INSTRUCTOR_G1_STATE={shlex.quote(f'tcp://127.0.0.1:{telemetry_port}' if telemetry_port else '')}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo $$ > supervisor.pid
{service_prefix}timeout {lifetime} "$data/.venv/bin/python" -m head_display.service --home "$PWD" --port {port} --name {shlex.quote(name)} {broker_args}{service_wait}
'''
    options=["-T","-o","ExitOnForwardFailure=yes","-L",f"127.0.0.1:{port}:127.0.0.1:{port}",
             "-R",f"127.0.0.1:{bridge}:127.0.0.1:{bridge}"]
    for forward in (telemetry_port,broker_forward_port):
        if forward:
            options+=["-R",f"127.0.0.1:{forward}:127.0.0.1:{forward}"]
    return subprocess.Popen([*ssh[:-1],*options,ssh[-1],launch],stdin=subprocess.DEVNULL,
                            stdout=log,stderr=subprocess.STDOUT,creationflags=WINDOWLESS)


def stop_isolated_board(ssh, identity):
    path=shlex.quote(f"/tmp/sonic-kimodo-{identity}")
    script=f"""
stage={path}
owned() {{
    test -r "/proc/$1/cmdline" && grep -a -F -q -- "$stage" "/proc/$1/cmdline" 2>/dev/null
}}
pids=""
for file in tutor.pid supervisor.pid; do
    pid=$(cat "$stage/$file" 2>/dev/null) || continue
    case "$pid" in ''|*[!0-9]*) continue ;; esac
    if owned "$pid"; then
        for child in $(ps --ppid "$pid" -o pid=); do
            if owned "$child"; then pids="$pids $child"; fi
        done
        pids="$pids $pid"
    fi
done
for pid in $pids; do
    if owned "$pid"; then kill -TERM "$pid" 2>/dev/null || true; fi
done
for attempt in $(seq 1 25); do
    running=0
    for pid in $pids; do
        if owned "$pid"; then running=1; fi
    done
    if test "$running" = 0; then exit 0; fi
    sleep .15
done
for pid in $pids; do
    if owned "$pid"; then kill -KILL "$pid" 2>/dev/null || true; fi
done
sleep .2
for pid in $pids; do
    if owned "$pid"; then
        echo 'A private Uno benchmark process did not exit.' >&2
        exit 1
    fi
done
"""
    subprocess.run([*ssh[:-1],"-T",ssh[-1],"bash -s"],input=script.encode(),check=True,
                   timeout=12,creationflags=WINDOWLESS)


def wait_ready(base,process,*,wait_for_models=False):
    for _ in range(150 if wait_for_models else 80):
        if process.poll() is not None:
            raise RuntimeError("The Uno demo service exited during startup")
        try:
            state=http(base,"/api/state")
            if state["app"]=="sonic-instructor" and (not wait_for_models or state.get("tutor_ready")):
                return
        except (OSError,ValueError,KeyError):
            pass
        time.sleep(.5)
    raise TimeoutError("The isolated Uno service did not come online")


def questions(scratch,topic,contents=DEMO_QUESTIONS):
    manifest=scratch/"prompts.json"
    manifest.write_text(json.dumps({k:v.format(topic=topic) for k,v in contents.items()}),encoding="utf-8")
    subprocess.run(["powershell.exe","-NoProfile","-File",str(ROOT/"professor_action/scripted_questions.ps1"),
                    "-Folder",str(scratch),"-PromptsFile",str(manifest)],check=True,creationflags=WINDOWLESS)
    result={}
    for k in contents:
        file=scratch/(k+"-source.wav")
        audio=sample_audio(file)
        from scipy.signal import resample_poly
        pcm=resample_poly(audio,1,3).astype("f4")
        sf.write(scratch/(k+".wav"),pcm,16000,subtype="PCM_16")
        result[k]=scratch/(k+".wav")
    return result,json.loads(manifest.read_text())


def browser_window(stack,base):
    options=Options()
    for flag in ("--headless=new","--no-proxy-server","--enable-unsafe-swiftshader",
                 "--autoplay-policy=no-user-gesture-required","--window-size=900,740"):
        options.add_argument(flag)
    cache=Path.home()/".cache/selenium/chromedriver/win64"
    drivers=sorted(cache.glob("*/chromedriver.exe"),key=lambda p:p.stat().st_mtime,reverse=True)
    browser=stack.enter_context(webdriver.Chrome(options=options,service=Service(str(drivers[0])) if drivers else None))
    browser.get(base+"/?welcome=off&playback=continuous")
    WebDriverWait(browser,30).until(lambda b:b.execute_script("return document.body.dataset.ready === 'true'"))
    browser.find_element("id","gate").click()
    return browser


def turns(base,bridge,scratch,identity,timeout,cases=None,contents=DEMO_QUESTIONS,broker=DEFAULT_BROKER,capture_media=False):
    import paho.mqtt.client as mqtt
    reply_topic=f"ME193/demo/{identity}/receipt"
    captures,prompts=questions(scratch,reply_topic,{k:v for k,v in contents.items() if not cases or k in cases})
    mqtt_receipt=[]
    from threading import Event
    subscribed=Event()
    from head_display.mqtt_service import InstructorMQTT
    endpoint=urlparse(broker)
    websocket=endpoint.scheme in ("ws","wss")
    mqtt_client=InstructorMQTT(mqtt.CallbackAPIVersion.VERSION2,transport="websockets" if websocket else "tcp")
    if websocket:
        mqtt_client.ws_set_options(path=endpoint.path or "/mqtt")
    if endpoint.scheme=="wss":
        mqtt_client.tls_set()
    mqtt_client.on_connect=lambda client,userdata,flags,reason,properties:client.subscribe(reply_topic,qos=1) if not reason.is_failure else None
    mqtt_client.on_subscribe=lambda *_:subscribed.set()
    mqtt_client.on_message=lambda client,userdata,message:mqtt_receipt.append((time.monotonic(),message.topic,message.payload.decode()))
    with ExitStack() as stack:
        if "matrix-and-mqtt" in captures:
            mqtt_client.connect_async(endpoint.hostname,endpoint.port or (443 if endpoint.scheme=="wss" else 1883),30)
            mqtt_client.loop_start()
            stack.callback(mqtt_client.loop_stop)
            stack.callback(mqtt_client.disconnect)
            if not subscribed.wait(12):
                raise RuntimeError("The MQTT test reply subscription did not open")
        browser=browser_window(stack,base)
        attempts=[]
        for key,wav in captures.items():
            if cases and key not in cases:
                continue
            question=sample_audio(wav)
            start=time.monotonic()
            uploaded=None
            wall_offset=time.time()-start
            # The prerecorded input is heard for its full natural duration before upload.
            time.sleep(len(question)/AUDIO_RATE)
            if key=="matrix-and-mqtt":
                previous=(http(base,"/api/state").get("last") or {}).get("id")
                command=dict(prompt=prompts[key],reply_to=reply_topic,done_message="I am done")
                sent=mqtt_client.publish(f"ME193/q/codrin-kimodo-{identity}/cmd",json.dumps(command),qos=1)
                sent.wait_for_publish(5)
                if not sent.is_published():
                    raise RuntimeError("The isolated instructor did not receive the MQTT command")
                turn_id=None
            else:
                previous=None
                uploaded=time.monotonic()
                accepted=(http(base,"/api/cmd",dict(prompt=prompts[key]))
                          if key=="yaw-text" else http(base,"/api/mic/upload?fresh=1",wav.read_bytes()))
                turn_id=accepted["id"]
            limit=time.monotonic()+timeout
            end=None
            played=None
            heard=None
            cancelled=False
            while time.monotonic()<limit:
                payload=http(base,"/api/state?listening="+(turn_id or ""))
                if turn_id is None:
                    current=payload.get("current") or (payload.get("last") or {}).get("id")
                    if current!=previous:
                        turn_id=current
                heard=payload.get("heard") or heard
                entries=browser.execute_script("return window.instructorPlayback || []")
                last=payload.get("last") or {}
                active=payload.get("stream") or {}
                if (key=="interrupt" and not cancelled and entries and active.get("id")==turn_id
                        and time.time()-entries[0]["epoch"]>.55):
                    player=browser.execute_script("return sessionStorage.getItem('instructor-display')")
                    cancelled=http(base,"/api/cancel",dict(turn=turn_id,player=player)).get("ok",False)
                if turn_id and last.get("id")==turn_id:
                    end=last
                    if last.get("speech_turn") and entries:
                        played=float(entries[0]["epoch"])-wall_offset
                    break
                time.sleep(.14)
            if end is None:
                raise TimeoutError("Uno did not finish "+key)
            record=dict(case=key,id=turn_id,prompt=prompts[key],start=start,completed=time.monotonic(),
                        question_s=len(question)/AUDIO_RATE,heard=heard,result=end,
                        input_transport={"matrix-and-mqtt":"mqtt","yaw-text":"text tool probe"}.get(key,"scripted digital audio"),
                        question_sha256=hashlib.sha256(wav.read_bytes()).hexdigest())
            record.update(browser_schedule=entries if played is not None else [],cancel_confirmed=cancelled)
            if played is not None and end.get("playback")=="confirmed":
                take=scratch/key
                take.mkdir()
                turn_base=f"/turn/{end['speech_turn']}/"
                for file in ("voice.wav","face.json"):
                    (take/file).write_bytes(http(base,turn_base+file,raw=True))
                record["uno_stages"]=http(base,turn_base+"timings.json")
                record["reply_start"]=played
                if capture_media:
                    clips=[]
                    for clip in entries:
                        part=clip["part"]
                        if part=="whole" or part is None:
                            location=take
                        else:
                            if type(part) is not int or part<0:
                                raise ValueError("Invalid browser recording part")
                            location=take/str(part)
                            location.mkdir(exist_ok=True)
                            for name in ("voice.wav","face.json"):
                                (location/name).write_bytes(http(base,turn_base+f"{part}/{name}",raw=True))
                        duration=sf.info(location/"voice.wav").duration
                        offset=float(clip.get("offset",max(0.,duration-clip["seconds"])))
                        if abs(duration-offset-clip["seconds"])>.045:
                            raise ValueError("Browser clock does not match recorded speech segment")
                        clips.append(dict(source=location.relative_to(scratch).as_posix(),
                                          start=float(clip["epoch"])-wall_offset,seconds=float(clip["seconds"]),
                                          offset=offset))
                    record["captured_clips"]=clips
                record["scheduled_gap_max_s"]=max((entry.get("gap",0.) for entry in entries),default=0.)
                accumulated=longest=0.
                for clip in entries:
                    if clip.get("gap",0.)>.04:
                        accumulated=0.
                    accumulated+=clip["seconds"]
                    longest=max(accumulated,longest)
                record["continuous_media_s"]=longest
                audio=sample_audio(take/"voice.wav")
                widths=AUDIO_RATE//100
                windows=audio[:len(audio)//widths*widths].reshape(-1,widths)
                voiced=np.flatnonzero(np.sqrt(np.mean(windows**2,axis=1))>.003)
                if len(voiced):
                    record["first_audible_seconds_after_input"]=round(played-(uploaded or start+len(question)/AUDIO_RATE)+voiced[0]/100,3)
            attempts.append(record)
            (scratch/"turns.json").write_text(json.dumps(attempts,indent=2))
            print(key,end.get("state"),end.get("error") or end.get("motion_error") or "",end.get("raw_tools",[]),flush=True)
            time.sleep(.5)
        matrix=next((row for row in attempts if row["case"]=="matrix-and-mqtt"),None)
        if matrix:
            if matrix["result"].get("mqtt_acknowledgement"):
                until=time.monotonic()+3
                while not mqtt_receipt and time.monotonic()<until:
                    time.sleep(.05)
            matrix["independent_mqtt_ack"]=any(
                topic==reply_topic and message=="I am done" for _,topic,message in mqtt_receipt)
        http(bridge,"/snapshot",{})
        return attempts,mqtt_receipt


def render(scratch,attempts,poses_file,out):
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    studio_lighting(model)
    model.vis.global_.offwidth=max(PANE,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(VIEW_HEIGHT,model.vis.global_.offheight)
    with np.load(poses_file,allow_pickle=False) as tape:
        clock,poses,ticks=tape["clock"],tape["poses"],tape["ticks"]
    start,stop=attempts[0]["start"],attempts[-1]["completed"]+2.15
    frames=int(np.ceil((stop-start)*FPS))
    audio=np.zeros(frames*AUDIO_RATE//FPS,"f4")
    taken=[]
    for turn in attempts:
        tracks=[(turn["start"],scratch/(turn["case"]+".wav"))]
        if "reply_start" in turn:
            tracks.append((turn["reply_start"],scratch/turn["case"]/"voice.wav"))
            taken.append(scratch/turn["case"])
        for at,file in tracks:
            samples=sample_audio(file)
            offset=int(round((at-start)*AUDIO_RATE))
            end=min(len(audio),offset+len(samples))
            audio[offset:end]=samples[:end-offset]
    if not taken:
        raise ValueError("No Uno professor reply was played")
    base=Image.new("RGB",(WIDTH,HEIGHT),"#152323")
    label=ImageDraw.Draw(base)
    label.text((25,13),"Uno Q professor",font=font(27,True),fill="#eef5ef")
    label.text((PANE+28,13),"Unitree G1 · SONIC simulation",font=font(27,True),fill="#eef5ef")
    camera=mujoco.MjvCamera()
    camera.azimuth,camera.elevation,camera.distance=135,-4,2.25
    view=mujoco.MjvOption()
    view.sitegroup[:]=0
    data=mujoco.MjData(model)
    with ExitStack() as stack:
        browser=stack.enter_context(portrait_server(scratch,taken))
        renderer=stack.enter_context(mujoco.Renderer(model,width=PANE,height=VIEW_HEIGHT))
        writer=imageio_ffmpeg.write_frames(str(scratch/"pictures.mp4"),(WIDTH,HEIGHT),fps=FPS,
            codec="libx264",quality=None,macro_block_size=2,ffmpeg_log_level="error",
            output_params=["-crf","20","-preset","veryfast","-threads","3"])
        writer.send(None)
        stack.callback(writer.close)
        load_face(browser,0)
        neutral=portrait(browser,-1.)
        loaded=0
        voice_lengths={path:sf.info(path/"voice.wav").duration for path in taken}
        for i in range(frames):
            t=start+i/FPS
            turn=next((a for a in reversed(attempts) if a["start"]<=t),attempts[0])
            result=turn["result"]
            image=base.copy()
            status="Processing on the Uno Q"
            face=neutral
            if t<turn["start"]+turn["question_s"]:
                status="MQTT command preview" if turn["input_transport"]=="mqtt" else "Digital question"
            elif "reply_start" in turn and t>=turn["reply_start"]:
                source=scratch/turn["case"]
                take=taken.index(source)
                if take!=loaded:
                    load_face(browser,take)
                    loaded=take
                reply_time=t-turn["reply_start"]
                if reply_time<voice_lengths[source]:
                    face=portrait(browser,reply_time)
                    status="Professor reply"
            trace_index=min(len(poses)-1,max(0,int(np.searchsorted(clock,t,side="right")-1)))
            if ticks[trace_index]>=0 and status=="Processing on the Uno Q":
                status="Kimodo motion / SONIC simulation"
            if t>=turn["completed"]:
                status="Finished" if result["state"]=="done" else result.get("error","Motion could not be confirmed")
                if result.get("displayed") and turn.get("independent_mqtt_ack"):
                    text=result["displayed"]
                    message=result["mqtt_acknowledgement"]["message"]
                    status=f'LED matrix confirmed "{text}" / MQTT subscriber received "{message}"'
            pose=poses[trace_index]
            data.qpos[:]=pose
            mujoco.mj_forward(model,data)
            camera.lookat[:]=[.3*pose[0],.3*pose[1],.70]
            renderer.update_scene(data,camera=camera,scene_option=view)
            image.paste(face,(0,55))
            image.paste(Image.fromarray(renderer.render()),(WIDTH-PANE,55))
            draw=ImageDraw.Draw(image)
            draw.text((WIDTH/2,630),str(status)[:100],font=font(15,True),fill="#b9dcce",anchor="mm")
            trusted_caption(draw,turn["prompt"])
            writer.send(np.asarray(image))
    return encode_and_check(scratch,out,audio,frames)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--physics",type=Path,required=True)
    p.add_argument("--port",type=int,default=18088)
    p.add_argument("--bridge",type=int,default=18089)
    p.add_argument("--no-video",action="store_true")
    p.add_argument("--ready-only",action="store_true")
    p.add_argument("--case",choices=STACK_QUESTIONS,action="append")
    p.add_argument("--segments",action="store_true",help="Exercise segmented speech and late ECHO-G motion")
    p.add_argument("--telemetry-port",type=int)
    a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    identity=uuid4().hex[:10]
    with TemporaryDirectory(prefix="kimodo-demo-") as work,a.out.with_suffix(".log").open("w",encoding="utf-8") as log:
        scratch=Path(work)
        ssh=connect_board()
        child=isolate_board(ssh,identity,"codrin-kimodo-"+identity,a.port,a.bridge,log,segments=a.segments,
                            telemetry_port=a.telemetry_port)
        try:
            base=f"http://127.0.0.1:{a.port}"
            wait_ready(base,child)
            print("Private Uno Q profile ready",flush=True)
            if a.ready_only:
                print(http(base,"/api/state"),flush=True)
                return
            report,ack=turns(base,f"http://127.0.0.1:{a.bridge}",scratch,identity,150,cases=a.case,
                             contents=STACK_QUESTIONS if a.segments else DEMO_QUESTIONS)
        finally:
            try:
                stop_isolated_board(ssh,identity)
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=5)
        receipt=dict(turns=report,mqtt_receipts=ack)
        a.out.with_suffix(".json").write_text(json.dumps(receipt,indent=2))
        if not a.no_video:
            receipt["media"]=render(scratch,report,a.physics/"session.npz",a.out)
            a.out.with_suffix(".json").write_text(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()
