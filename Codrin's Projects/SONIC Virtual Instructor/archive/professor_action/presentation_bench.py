"""Exercise the real board HTTPS entry from Chrome with scripted digital input."""
import argparse
from base64 import b64encode
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
import soundfile as sf

from professor_action.display_check import reply_audio_metrics
from professor_action.kimodo_board_demo import questions
from professor_action.presentation_sim import REPORT


def get_json(url):
    with urlopen(url, timeout=3) as response:
        return json.load(response)


def run_case(name, prompt, microphone):
    access = json.loads((REPORT/"phone/phone-access.json").read_text())
    openssl = "C:/Program Files/Git/usr/bin/openssl.exe"
    cert = REPORT/"phone/tls/display.pem"
    pub = subprocess.check_output([openssl,"x509","-in",str(cert),"-pubkey","-noout"])
    key = subprocess.check_output([openssl,"pkey","-pubin","-outform","der"],input=pub)
    pin = b64encode(sha256(key).digest()).decode()
    board = "http://127.0.0.1:18485"
    monitor = "http://127.0.0.1:8774"
    with ExitStack() as stack:
        folder = Path(stack.enter_context(TemporaryDirectory()))
        flags = ["--headless=new","--no-proxy-server","--enable-unsafe-swiftshader",
                 "--autoplay-policy=no-user-gesture-required",f"--ignore-certificate-errors-spki-list={pin}"]
        if microphone:
            paths, _ = questions(folder,"",{name:prompt})
            mic = paths[name]
        options=Options()
        for flag in flags:
            options.add_argument(flag)
        drivers = list((Path.home()/".cache/selenium/chromedriver/win64").glob("*/chromedriver.exe"))
        driver = stack.enter_context(webdriver.Chrome(options=options,service=Service(str(max(drivers,key=lambda f:f.stat().st_mtime)))))
        if microphone:
            driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument",{"source":"""
const RealWorker=window.Worker;
window.Worker=class extends RealWorker {
 constructor(...args){super(...args);this.addEventListener('message',e=>{
  if(e.data?.type==='ready')window.rehearsalASRReady=true;
 });}
};
const media=MediaDevices.prototype;
const realGetUserMedia=media.getUserMedia;
media.getUserMedia=async function(constraints){
 if(!constraints?.audio || constraints.video)return realGetUserMedia.call(this,constraints);
 const context=new AudioContext();
 const destination=context.createMediaStreamDestination();
 const silence=context.createConstantSource();
 silence.offset.value=0;
 silence.connect(destination);
 silence.start();
 await context.resume();
 window.rehearsalMic={context,destination,silence};
 return destination.stream;
};
"""})
        url=access["hands_free_whisper_url" if microphone else "keyboard_dictation_url"]
        driver.get(url+"&welcome=off&playback=prepared")
        wait=WebDriverWait(driver,55,.2)
        wait.until(lambda d:d.execute_script("return document.body.dataset.ready==='true'"))
        if microphone:
            WebDriverWait(driver,100,.25).until(lambda d:d.execute_script("return window.rehearsalASRReady===true"))
        old = (get_json(board+"/api/state").get("last") or {}).get("id")
        driver.find_element("id","gate").click()
        if not microphone:
            field=wait.until(lambda d:d.find_element("css selector","#dictation textarea"))
            field.send_keys(prompt)
            started=time.time()
            driver.find_element("css selector","#dictation button").click()
            submit_status=WebDriverWait(driver,12,.1).until(lambda d:d.execute_script("""
const value=document.querySelector('#dictation output').value;
return value && value!=='Sending…' ? value : null;
"""))
            if submit_status != "Question sent.":
                raise RuntimeError(f"The phone relay did not accept the typed request. Browser reported {submit_status}")
        else:
            wait.until(lambda d: d.execute_script("""
return Boolean(window.rehearsalMic && document.querySelector('#micToggle').getAttribute('aria-pressed')==='true'
 && document.querySelector('#micStatus').textContent==='Listening');
"""))
            fixture = driver.execute_async_script("""
const [payload,complete]=arguments;
const rig=window.rehearsalMic;
const bytes=Uint8Array.from(atob(payload),character=>character.charCodeAt(0));
rig.context.decodeAudioData(bytes.buffer).then(buffer=>{
 const source=rig.context.createBufferSource();
 source.buffer=buffer;
 source.connect(rig.destination);
 const lead=0.35;
 const at=rig.context.currentTime+lead;
 const wall=performance.timeOrigin+performance.now();
 source.start(at);
 complete({gate:'Listening',played_s:buffer.duration,scheduled_start_epoch_ms:wall+1000*lead});
},error=>complete({error:String(error)}));
""", b64encode(mic.read_bytes()).decode())
            if fixture.get("error"):
                raise RuntimeError(fixture["error"])
            fixture["pcm_sha256"] = sha256(mic.read_bytes()).hexdigest()
            fixture["input_rate_hz"] = sf.info(mic).samplerate
            started=fixture["scheduled_start_epoch_ms"]/1000
        owners=set()
        phases={}
        observed = []
        deadline=time.monotonic()+150
        while time.monotonic()<deadline:
            s=get_json(monitor+"/rehearsal/status")
            owners.add(s["owner"])
            phases.setdefault(s["state"],round(time.time()-started,3))
            observed.append((s["ticks"],s["interval_p95_ms"],s["pelvis_m"]))
            if s["last_id"] and s["last_id"]!=old and s["state"]=="idle":
                break
            time.sleep(.15)
        else:
            diag=driver.execute_script("return {mic:document.querySelector('#micStatus').textContent, heard:document.querySelector('#heard').textContent,notice:document.querySelector('#notice').textContent, form:document.querySelector('#dictation output')?.textContent}")
            raise TimeoutError(f"No completed turn. Last simulator status {s}. Browser {diag}")
        full=get_json(board+"/api/state")
        last=full["last"]
        clips=driver.execute_script("return window.instructorPlayback||[]")
        asr=driver.execute_script("const e=document.querySelector('#heard');return {...e.dataset,text:e.textContent}")
        event= float(asr["speechEndEpochMs"])/1000 if microphone and asr.get("speechEndEpochMs") else started
        evidence=dict(input="scripted PCM through a Web Audio microphone stream after Listening, laptop Chrome"
                      if microphone else "typed through the phone text form, laptop Chrome",
                      prompt=prompt,asr=asr,owners_observed=sorted(owners),phases_s_after_start=phases,
                      poll_count=len(observed),min_observed_pelvis_m=min(row[2] for row in observed),
                      max_observed_rolling_p95_tick_ms=max(row[1] for row in observed),
                      result=last,decision=full.get("decision"),total_s_after_input=round(time.time()-event,3))
        if microphone:
            heard=(full.get("decision") or {}).get("request","")
            word_pattern=re.compile(r"[a-z0-9]+")
            evidence["input_fixture"]=dict(**fixture, transcript=heard,
                                           normalized_transcript_exact=(word_pattern.findall(heard.casefold())
                                                                        ==word_pattern.findall(prompt.casefold())))
        elif (full.get("decision") or {}).get("request") != prompt:
            raise RuntimeError("The completed turn does not match the typed test prompt")
        if clips:
            evidence["audio"] = reply_audio_metrics(monitor,last.get("speech_turn") or last["id"],clips,event)
            evidence["audio_time_zero"] = "browser ASR speech end" if microphone else "typed submit"
        out=REPORT/"browser"
        out.mkdir(parents=True,exist_ok=True)
        (out/(name+".json")).write_text(json.dumps(evidence,indent=2),encoding="utf8")
        print(name,last.get("state"),last.get("error"),evidence.get("audio"),sorted(owners),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",choices=("speech","speech-armed","wave","wave-standalone","unsupported"))
    case=parser.parse_args().case
    prompt={"speech":"What is feedback control?","wave":"Wave with your left hand. Then say goodbye to the class.",
            "speech-armed":"In two sentences, explain why a robot uses feedback control.",
            "wave-standalone":"Wave with your left hand.",
            "unsupported":"Do a cartwheel."}[case]
    run_case(case,prompt,case.startswith("speech"))
