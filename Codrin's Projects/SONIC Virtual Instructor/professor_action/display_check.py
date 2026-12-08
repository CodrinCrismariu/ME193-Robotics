"""Exercise the display with file-backed browser audio and video."""
from argparse import ArgumentParser
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from io import BytesIO
from math import gcd
from collections import Counter
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Thread
import time
from urllib.error import HTTPError
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image, ImageOps
from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
import soundfile as sf

from head_display.display_server import serve
from head_display.package import WEB, build_face_player
from professor_action.kimodo_board_demo import questions


SOUND_ANNOTATIONS = re.compile(
    r"\[(?:sound|static|buzzer|buzzing|ringing)(?:\]|$)|\((?:sound|static|buzzer|buzzing|ringing)(?:\)|$)",
    re.I,
)


class UnoFixture(BaseHTTPRequestHandler):
    text_calls=[]
    preparations=[]
    preview_enabled=False

    def log_message(self,*_):
        pass

    def json(self,data):
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        self.json(dict(app="sonic-instructor",state="idle",queued=0,last=(
            dict(id="fixture-turn",state="done") if self.text_calls else None),
            tutor_preview=self.preview_enabled))

    def do_POST(self):
        data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path=="/api/prepare":
            self.preparations.append(data)
            return self.json(dict(accepted=data["prompt"] is not None))
        self.text_calls.append(dict(path=self.path,body=data))
        self.json(dict(id="fixture-turn"))


def reply_audio_metrics(uno, speech_turn, clips, speech_end, *, recognizer=None, reply=None):
    windows=[]
    output=[]
    internal_pause=0.
    for clip in clips:
        if clip.get("id",speech_turn)!=speech_turn:
            continue
        part=clip["part"]
        prefix="" if part in (None,"whole") else f"{part}/"
        source="?source=display" if clip.get("displayVoice") else ""
        with urlopen(f"{uno}/turn/{speech_turn}/{prefix}voice.wav{source}",timeout=8) as wav:
            audio,rate=sf.read(BytesIO(wav.read()),dtype="float32")
        offset=round(clip["offset"]*rate)
        audio=audio[offset:offset+round(clip["seconds"]*rate)]
        if recognizer is not None:
            output.append((clip["start"],audio,rate))
        width=rate//100
        frames=audio[:len(audio)//width*width].reshape(-1,width)
        voiced=np.flatnonzero(np.sqrt(np.mean(frames*frames,axis=1))>.003)
        if len(voiced)>1:
            internal_pause=max(internal_pause,(np.diff(voiced).max()-1)*width/rate)
        if len(voiced):
            windows.append((clip,voiced[0]*width/rate,(voiced[-1]+1)*width/rate))
    if not windows:
        raise ValueError("No audible professor audio was scheduled")
    first,onset,_=windows[0]
    gaps=[max(0.,b["start"]+next_onset-a["start"]-last_end)
          for (a,_,last_end),(b,next_onset,_) in zip(windows,windows[1:])]
    metrics=dict(first_audible_after_speech_end_s=round(first["epoch"]+onset-speech_end,3),
                 estimated_output_after_speech_end_s=round(first.get("outputEpoch",first["epoch"])+onset-speech_end,3),
                 max_playback_gap_s=max((row.get("gap",0.) for row in clips),default=0.),
                 max_voiced_gap_s=round(max(gaps,default=0),3),voiced_gaps_s=[round(gap,3) for gap in gaps],
                 max_speech_pause_s=round(max([internal_pause,*gaps]),3),played_clips=len(windows))
    if output:
        from professor_action.compare_voice_whisper import edit_count, normalized

        from scipy.signal import resample_poly

        rate=output[0][2]
        positions=[]
        for start,audio,source_rate in output:
            if source_rate!=rate:
                divisor=gcd(source_rate,rate)
                audio=resample_poly(audio,rate//divisor,source_rate//divisor)
            positions.append((round((start-output[0][0])*rate),audio))
        mixed=np.zeros(max(start+len(audio) for start,audio in positions),dtype="<f4")
        for start,audio in positions:
            mixed[start:start+len(audio)]+=audio
        # The offline decoder has a fixed audio window. Split long replies at an
        # existing clip boundary close to the end of that window.
        limits=[0]
        while len(mixed)-limits[-1]>28*rate:
            start=limits[-1]
            boundary=max((at for at,_ in positions if start+18*rate<at<=start+28*rate),
                         default=start+28*rate)
            limits.append(boundary)
        limits.append(len(mixed))
        heard=" ".join(recognizer.decode(mixed[a:b].tobytes(),rate)["text"]
                       for a,b in zip(limits,limits[1:]))
        expected=normalized(reply)
        # Whisper may emit repeated bracketed sound annotations in quiet tails.
        # Keep them in the raw readback, separate from recognized words.
        words,annotations=SOUND_ANNOTATIONS.subn(" ",heard)
        metrics.update(heard_reply=heard, reply_words=len(expected), reply_decode_windows=len(limits)-1,
                       reply_word_errors=edit_count(expected,normalized(words)),
                       reply_sound_annotations=annotations)
    return metrics


def sample_video(source,path):
    face=ImageOps.fit(Image.open(source).convert("RGB"),(144,180))
    width,height=320,240
    segments=[(5,41),(6,155),(2,None)]
    with path.open("wb") as out:
        out.write(b"YUV4MPEG2 W320 H240 F15:1 Ip A1:1 C420jpeg\n")
        for seconds,left in segments:
            image=Image.new("RGB",(width,height),"#273331")
            if left is not None:
                image.paste(face,(left,21))
            frame=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2YUV_I420).tobytes()
            for _ in range(15*seconds):
                out.write(b"FRAME\n")
                out.write(frame)


def active(stack,server):
    worker=Thread(target=server.serve_forever,daemon=True)
    worker.start()
    stack.callback(server.server_close)
    stack.callback(worker.join,5)
    stack.callback(server.shutdown)


def browser_check(args):
    args.out.mkdir(parents=True,exist_ok=True)
    build_face_player()
    with TemporaryDirectory(prefix="instructor-display-check-") as tmp, ExitStack() as stack:
        scratch=Path(tmp)
        fixture = args.pause_source or getattr(args, "input_wav", None)
        if fixture:
            from math import gcd
            from scipy.signal import resample_poly
            raw,rate=sf.read(fixture,dtype="float32")
            divisor=gcd(rate,16000)
            raw=resample_poly(raw,16000//divisor,rate//divisor)
            rate=16000
        else:
            wav,_=questions(scratch,"unused",{"prompt":args.prompt})
            raw,rate=sf.read(wav["prompt"],dtype="float32")
        mic=scratch/"mic.wav"
        # The prerecorded track starts before the browser finishes arming the worklet.
        preroll = 3.5 if fixture else 1.5
        sf.write(mic,np.r_[np.zeros(round(preroll*rate)),raw,np.zeros(rate*5)],rate,subtype="PCM_16")
        camera=scratch/"gaze.y4m"
        if args.face:
            sample_video(args.face,camera)
        upstream=args.uno
        if not upstream:
            UnoFixture.text_calls.clear()
            UnoFixture.preparations.clear()
            UnoFixture.preview_enabled=args.expect_preview
            fixture=ThreadingHTTPServer(("127.0.0.1",0),UnoFixture)
            fixture.daemon_threads=True
            active(stack,fixture)
            upstream=f"http://127.0.0.1:{fixture.server_port}"
        recognizer=None
        if args.native_asr:
            from head_display.display_asr import LocalWhisper
            recognizer=LocalWhisper(WEB,threads=args.asr_threads)
        display,url=serve(WEB,upstream,"127.0.0.1",0,recognizer=recognizer,voice_media=args.voice_media)
        active(stack,display)
        flags=["--headless=new","--no-proxy-server","--enable-unsafe-swiftshader",
               "--window-size=1024,800","--use-fake-ui-for-media-stream","--use-fake-device-for-media-stream",
               f"--use-file-for-fake-audio-capture={mic}%noloop","--autoplay-policy=no-user-gesture-required"]
        if args.face:
            flags.append(f"--use-file-for-fake-video-capture={camera}")
        options=Options()
        for option in flags:options.add_argument(option)
        options.set_capability("goog:loggingPrefs",{"browser":"ALL","performance":"ALL"})
        cache=Path.home()/".cache/selenium/chromedriver/win64"
        drivers=sorted(cache.glob("*/chromedriver.exe"),key=lambda f:f.stat().st_mtime,reverse=True)
        driver=stack.enter_context(webdriver.Chrome(options=options,service=Service(str(drivers[0])) if drivers else None))
        wait=WebDriverWait(driver,32,.12)
        if args.pause_source:
            driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument",{"source":"""
window.captureTimeline=[];
const AudioInput=window.AudioWorkletNode;
window.AudioWorkletNode=class extends AudioInput {
  constructor(...args) {
    super(...args);
    this.port.addEventListener('message',({data})=>{
      window.captureTimeline.push({type:data.type,t:performance.now(),heard:document.querySelector('#heard')?.textContent});
    });
    this.port.start();
  }
};
const originalFetch=window.fetch.bind(window);
window.fetch=(url,...args)=>{
  if(url==='/api/cmd')window.captureTimeline.push({type:'command',t:performance.now()});
  return originalFetch(url,...args);
};
"""})
        query="?welcome=off"
        if args.playback!="default":
            query+="&playback="+args.playback
        driver.get(url+query)
        wait.until(lambda d:d.execute_script("return document.body.dataset.ready==='true'"))
        if args.uno:
            WebDriverWait(driver,95,.3).until(lambda d:d.execute_async_script("""
const done=arguments[0];
fetch('/api/state').then(r=>r.json()).then(x=>done(x.tutor_ready!==false),()=>done(false));
"""))
        time.sleep(2.6)
        driver.find_element("id","gate").click()
        heard=driver.find_element("id","heard")
        try:
            wait.until(lambda _:heard.get_attribute("data-decode-ms"))
        except TimeoutException as error:
            capture=driver.execute_script("""return {
                mic:document.querySelector('#micStatus')?.textContent,
                timeline:window.captureTimeline||[]
            };""")
            raise AssertionError(f"The scripted microphone turn did not commit: {capture}") from error
        text=heard.text
        stats=driver.execute_script("return {...arguments[0].dataset}",heard)
        if args.native_asr and stats.get("backend")!="native":
            raise AssertionError("The live browser did not use the laptop Whisper runtime")
        print(text,stats,flush=True)
        status={"transcript":text,"recognizer":stats,"camera":{}}
        if recognizer is not None:
            status["asr_threads"]=recognizer.threads
        if args.uno:
            longer=WebDriverWait(driver,95,.16)
            def has_audio(d):
                model=d.execute_async_script("""
const done=arguments[0];
if(window.instructorPlayback?.length){done({entries:window.instructorPlayback});return;}
fetch('/api/state').then(r=>r.json()).then(x=>done(x.state==='idle' && x.last?.state==='error'
  ? {error:x.last.error} : {}),()=>done({}));
""")
                if model.get("error"):
                    raise RuntimeError(model["error"])
                return model.get("entries")
            entries=longer.until(has_audio)
            status["scheduled_playback_after_speech_end_s"]=round(entries[0]["epoch"]-float(stats["speechEndEpochMs"])/1000,3)
            status["first_clip_seconds"]=entries[0]["seconds"]
        if args.face:
            toggle=driver.find_element("id","cameraToggle")
            assert toggle.get_attribute("aria-pressed")=="false"
            toggle.click()
            before=wait.until(lambda d:d.execute_script("const c=document.querySelector('canvas');return c.dataset.following==='true'&&Number(c.dataset.gazeYaw)>.04 && Number(c.dataset.gazeYaw);"))
            driver.save_screenshot(str(args.out/"look-right.png"))
            after=wait.until(lambda d:d.execute_script("const c=document.querySelector('canvas');return Number(c.dataset.gazeYaw)<-.04 && Number(c.dataset.gazeYaw);"))
            driver.save_screenshot(str(args.out/"look-left.png"))
            # The fixture leaves the frame and then returns on its next loop.
            wait.until(lambda d:d.execute_script(
                "const c=document.querySelector('canvas');"
                "return c.dataset.following==='false'&&Math.abs(Number(c.dataset.gazeYaw))<.04;"))
            wait.until(lambda d:d.execute_script(
                "return document.querySelector('canvas').dataset.following==='true';"))
            toggle.click()
            wait.until(lambda d:d.execute_script(
                "return document.querySelector('canvas').dataset.following==='false';"))
            status["camera"]=dict(detected=True,returned_to_idle=True,reacquired=True,lost_after_off=True,
                                  yaw_radians=[before,after],frames=["look-right.png","look-left.png"])
        if args.interrupt:
            stop=driver.find_element("id","stopReply")
            longer.until(lambda d:stop.is_displayed() and d.find_element("id","micStatus").text=="Speaking")
            driver.execute_script("""
document.querySelector('#stopReply').addEventListener('click', () => {
  window.interruptProbe={clicked:performance.now()};
  const button=document.querySelector('#stopReply');
  const status=document.querySelector('#micStatus');
  const observer=new MutationObserver(()=>{
    if(button.hidden && !window.interruptProbe.hidden)window.interruptProbe.hidden=performance.now();
    if(status.textContent==='Listening'){
      window.interruptProbe.listening=performance.now();
      observer.disconnect();
    }
  });
  observer.observe(button,{attributes:true});
  observer.observe(status,{childList:true,characterData:true,subtree:true});
}, {once:true,capture:true});
""")
            stop.click()
            outcome=wait.until(lambda d:d.execute_async_script("""
const done=arguments[0];
fetch('/api/state').then(r=>r.json()).then(x=>done(
  x.state==='idle' && x.last?.state==='cancelled' && x.last.playback==='cancelled'
  && window.interruptProbe?.listening ? x.last : null),()=>done(null));
"""))
            probe=driver.execute_script("return window.interruptProbe")
            status["interrupt"]={
                "result":outcome,
                "button_hidden_ms":round(probe["hidden"]-probe["clicked"]),
                "listening_again_ms":round(probe["listening"]-probe["clicked"]),
            }
        elif args.uno:
            turn=entries[0]["id"]
            done=longer.until(lambda d:d.execute_async_script("""
const [turn,done]=arguments;
fetch('/api/state').then(r=>r.json()).then(x=>done(
  x.state==='idle' && (x.last?.speech_turn ?? x.last?.id)===turn ? x.last : null),()=>done(null));
""",turn))
            if done["state"]!="done":
                raise AssertionError(f"The real Uno Q did not finish the speech turn: {done}")
            status["speech_turn"]=turn
            clips=driver.execute_script("return window.instructorPlayback||[]")
            status["preloaded_display_parts"]=[clip["part"] for clip in clips if clip.get("preloaded")]
            status["spoken_reply"]=done.get("reply")
            if "reference_frames" in done:
                status["reference_frames"]=done["reference_frames"]
            status.update(reply_audio_metrics(url.removesuffix("/talk"),turn,clips,
                           float(stats["speechEndEpochMs"])/1000,
                           recognizer=recognizer,reply=status["spoken_reply"]))
            with urlopen(f"{args.uno}/turn/{turn}/timings.json",timeout=6) as report:
                status["uno_stages"]=json.load(report)
            if args.voice_media:
                rendered=[e for e in status["uno_stages"] if e["event"]=="voice_ready"]
                if len(rendered)!=len(clips):
                    raise AssertionError("A completed speech clip was not heard")
                hosted={e["part"] for e in rendered if e.get("location")=="display"}
                played_hosted={clip["part"] for clip in clips if clip.get("displayVoice")}
                if hosted!=played_hosted:
                    raise AssertionError("Browser playback used the wrong source for a clip")
                if args.expect_voice_fallback:
                    fallback=[e for e in status["uno_stages"] if e["event"]=="display_voice_fallback"]
                    if len(fallback)!=1 or not 0<len(hosted)<len(clips):
                        raise AssertionError("Expected one failure that switched the source mid-reply")
                    status["display_voice_fallback_verified"]=True
                elif len(hosted)!=len(clips):
                    raise AssertionError("The selected profile sent synthesis back to the Uno")
                for part in hosted:
                    try:
                        with urlopen(f"{args.uno}/turn/{turn}/{part}/voice.wav",timeout=4):
                            raise AssertionError("The Uno has a copy of display-synthesized PCM")
                    except HTTPError as error:
                        if error.code!=404:
                            raise
                status["display_voice_verified"]=True
            if args.expect_preview:
                status["preview_lead_s"]=done.get("preview_lead_s",0)
                if status["preview_lead_s"]<=0:
                    raise AssertionError("The Uno did not use its prepared tutor stream.")
        routes=[]
        for entry in driver.get_log("performance"):
            event=json.loads(entry["message"])["message"]
            if event["method"]!="Network.requestWillBeSent":continue
            request=event["params"]["request"]
            if request["method"]=="POST":
                routes.append(dict(url=request["url"].removeprefix(url.removesuffix("/talk")),body=request.get("postData")))
        commands=[route for route in routes if route["url"]=="/api/cmd"]
        if len(commands)!=1 or any("mic/upload" in route["url"] for route in routes):
            raise AssertionError(f"Expected one text-only command, received {routes}")
        if args.interrupt:
            turn=status["interrupt"]["result"]["id"]
            cancelled=[json.loads(route["body"]) for route in routes if route["url"]=="/api/cancel"]
            if len(cancelled)!=1 or cancelled[0].get("turn")!=turn or not cancelled[0].get("player"):
                raise AssertionError("The display did not stop its own playback reservation.")
            after_cancel=False
            for route in routes:
                if route["url"]=="/api/cancel":
                    after_cancel=True
                elif after_cancel and route["url"] in ("/api/play","/api/ended") and json.loads(route["body"]).get("turn")==turn:
                    raise AssertionError("The display resumed a phrase after stopping the reply.")
        payload=json.loads(commands[0]["body"])
        keys={"prompt","voice","tutor","preview"} if args.expect_preview else {"prompt","voice","tutor"}
        if payload.keys()!=keys or text!="You said “"+payload["prompt"]+"”":
            raise AssertionError(f"The microphone did not send only the displayed transcript: {payload}")
        def words(prompt):
            numbers=dict(zip("123456789","one two three four five six seven eight nine".split()))
            return [numbers.get(word,word) for word in re.findall(r"\w+",prompt.lower())]
        if words(payload["prompt"])!=words(args.prompt):
            status.update(expected_prompt=args.prompt, recognized_prompt=payload["prompt"])
            (args.out/"capture-mismatch.json").write_text(json.dumps(status,indent=2)+"\n",encoding="utf8")
            raise AssertionError(f"Display recognition changed the spoken test prompt: {payload['prompt']}")
        if not args.uno and UnoFixture.text_calls!=[dict(path="/api/cmd",body=payload)]:
            raise AssertionError("The proxy forwarded an unexpected request")
        if args.pause_source:
            timeline=driver.execute_script("return window.captureTimeline")
            expected=["onset","preview","resumed","preview","utterance","command"]
            observed=[e["type"] for e in timeline if e["type"] in expected]
            if observed!=expected or any(e.get("heard") for e in timeline if e["type"]!="command"):
                raise AssertionError(f"The resumed audio was published early or cut short: {timeline}")
            if args.expect_preview:
                before_commit=routes[:routes.index(commands[0])]
                events=[json.loads(route["body"]) for route in before_commit if route["url"]=="/api/prepare"]
                if not args.uno and events!=UnoFixture.preparations:
                    raise AssertionError("The fixture received different preparations than the browser sent.")
                if len(events)!=3 or any(route["url"] in {"/api/play","/api/playback","/api/ended"}
                                          for route in before_commit):
                    raise AssertionError("Expected two drafts and one discard before any playback.")
                first,cancel,last=events
                if (not first["prompt"] or cancel!={"id":first["id"],"prompt":None}
                        or last!={"id":payload["preview"],"prompt":payload["prompt"]}
                        or words(first["prompt"])==words(last["prompt"])):
                    raise AssertionError("The first incomplete transcript survived the resumed speech.")
                status["discarded_then_replaced_preview"]=True
            status["capture_timeline"]=timeline
        status.update(text_command_received=True,posted_routes=dict(Counter(route["url"] for route in routes)))
        (args.out/"display.json").write_text(json.dumps(status,indent=2)+"\n",encoding="utf8")
        print(status,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--uno",help="Omit for a fixture that records the accepted text")
    parser.add_argument("--face",type=Path)
    parser.add_argument("--native-asr",action="store_true")
    parser.add_argument("--asr-threads",type=int,default=3,help="Native laptop Whisper thread count")
    parser.add_argument("--voice-media",help="Loopback bridge that serves the display's synthesized audio")
    parser.add_argument("--expect-voice-fallback",action="store_true",help="Require a verified mid-reply switch to Uno synthesis")
    parser.add_argument("--interrupt",action="store_true",help="Stop the spoken reply and verify that listening resumes")
    parser.add_argument("--expect-preview",action="store_true")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--pause-source",type=Path)
    inputs.add_argument("--input-wav", type=Path, help="Replay a fixed digital microphone recording")
    parser.add_argument("--playback",choices=("default","continuous","early","responsive","prepared"),default="continuous")
    parser.add_argument("--prompt",default="In two sentences, explain why a robot uses feedback control.")
    args=parser.parse_args()
    if (args.interrupt or args.voice_media) and not args.uno:
        parser.error("Playback checks require an Uno service")
    if args.expect_voice_fallback and not args.voice_media:
        parser.error("--expect-voice-fallback requires --voice-media")
    if args.asr_threads < 1:
        parser.error("--asr-threads must be positive")
    browser_check(args)
