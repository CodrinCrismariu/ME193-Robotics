"""Exercise the production phrase player on a real output clock with scripted digital audio."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock, Thread
import time

import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

from head_display.speech_activity import PlaybackActivity, browser_window, samples_mask

PLAYER = Path(__file__).resolve().parents[1]/"head_display/player.js"
RATE = 16_000
VOICED = ((.14,.56),(1.10,1.75))
EXPECTED = {"waiting_for_audio":False, "first_voiced":True, "suspended_midword":False,
            "resumed_midword":True, "internal_pcm_gap":False, "second_voiced":True,
            "trailing_pcm_silence":False, "finished":False}
PAGE = """<!doctype html><body><script type="module">
import {PhrasePlayer} from '/player.js';
window.runTrial = async () => {
  const audio = new AudioContext({sampleRate:16000});
  await audio.resume();
  const post = async (path,value) => (await fetch(path,{method:'POST',body:JSON.stringify(value)})).json();
  const player = new PhrasePlayer(audio,post,()=>{});
  player.reset('trial');
  const buffer = audio.createBuffer(1,2*audio.sampleRate,audio.sampleRate);
  const samples = buffer.getChannelData(0);
  for(let i=0;i<samples.length;i++){
    const t=i/audio.sampleRate;
    if((t>=.14&&t<.56)||(t>=1.10&&t<1.75))samples[i]=.1*Math.sin(2*Math.PI*230*t);
  }
  const start = audio.currentTime+.18;
  player.schedule('trial',0,{wav:buffer,data:{}},start,0,true,0);
  const sleep = ms=>new Promise(resolve=>setTimeout(resolve,ms));
  const until = async t=>{while(audio.currentTime-start<t)await sleep(5);};
  const probes = [];
  async function probe(label){
    const render = audio.currentTime-start, output = player.outputTime()-start;
    const result = await post('/probe',{label});
    probes.push({label,speaking:result.speaking,audio_s:render,output_clock_s:output});
  }
  await probe('waiting_for_audio');
  await until(.30); await probe('first_voiced');
  await audio.suspend(); await sleep(120); await probe('suspended_midword');
  await audio.resume(); await until(.44); await probe('resumed_midword');
  await until(.86); await probe('internal_pcm_gap');
  await until(1.36); await probe('second_voiced');
  await until(1.95); await probe('trailing_pcm_silence');
  await until(2.15); await probe('finished');
  await audio.close();
  return probes;
};
window.runCancel = async () => {
  const audio = new AudioContext({sampleRate:16000});
  await audio.resume();
  const events = [];
  let finishReservation;
  const post = async (path,body) => {
    events.push({path,body});
    if(path==='/api/play'){
      if(body.part)await new Promise(resolve=>{finishReservation=resolve;});
      return {play:true,activity:true,start_in:.035};
    }
    return {ok:true};
  };
  const player = new PhrasePlayer(audio,post,()=>{});
  const buffer = audio.createBuffer(1,audio.sampleRate*.4,audio.sampleRate);
  player.fetchClip=async()=>({data:{},wav:buffer});
  const snapshot = {stream:{id:'cancel-test',ready:2,ended:-1}};
  const playing=player.sync(snapshot,false);
  const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  while(!finishReservation)await sleep(5);
  while(!player.current())await sleep(5);
  const accepted=await player.cancelCurrent();
  finishReservation();
  await playing;
  await player.sync(snapshot,false);
  await sleep(600);
  const didNotRestart=player.clips.length===0 && player.acknowledge.length===0 && !player.id;
  await player.sync({stream:{...snapshot.stream,id:'other',owned:true}},false);
  await audio.close();
  return {accepted,didNotRestart,stillOwned:player.owns('other'),
          played:events.filter(e=>e.path==='/api/play').map(e=>e.body.part),
          cancellation:events.filter(e=>e.path==='/api/cancel').map(e=>e.body.turn),
          acknowledged:events.some(e=>e.path==='/api/ended'),
          lastClock:events.filter(e=>e.path==='/api/playback').at(-1)?.body.playing};
};
window.runLateReservations = async () => {
  const results = [];
  const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  for(const segmented of [true,false]){
    const audio = new AudioContext({sampleRate:16000});
    await audio.resume();
    const events = [];
    const post = async (path,body) => {
      events.push({path,body});
      if(path==='/api/play'){
        await sleep(285);
        return {play:true,activity:true,start_in:-.2};
      }
      return {ok:true};
    };
    const player = new PhrasePlayer(audio,post,()=>{});
    player.strict=!segmented;
    const wav = audio.createBuffer(1,audio.sampleRate*.24,audio.sampleRate);
    player.fetchClip=async(_id,_part,displayVoice)=>({data:{},wav,displayVoice});
    const snapshot = {stream:{id:'late-'+segmented,segmented,complete:true,ready:1,ended:-1,
                              display_clips:segmented?[0]:[]}};
    await player.sync(snapshot,false);
    const acknowledgedEarly=player.acknowledge.length>0;
    await sleep(420);
    await player.sync(snapshot,false);
    const clock=events.filter(e=>e.path==='/api/playback').map(e=>e.body);
    results.push({segmented,acknowledgedEarly,
                  lead:events.find(e=>e.path==='/api/play')?.body.lead ?? null,
                  offset:player.log[0]?.offset ?? null,
                  seconds:player.log[0] ? +player.log[0].seconds.toFixed(3) : null,
                  audibleClock:clock.some(e=>e.playing&&e.offset<.16),
                  lastClock:clock.at(-1)?.playing ?? null,
                  acknowledged:events.some(e=>e.path==='/api/ended')});
    player.reset();
    await audio.close();
  }
  return results;
};
</script>"""


def run(output):
    pcm = np.zeros(2*RATE,"f4")
    for start,end in VOICED:
        i = np.arange(round(start*RATE),round(end*RATE))
        pcm[i] = .1*np.sin(2*np.pi*230*i/RATE)
    mask = samples_mask(pcm,RATE)
    activity,lock,events = PlaybackActivity(),Lock(),[]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def respond(self,body,mime):
            self.send_response(200)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path=="/player.js":
                self.respond(PLAYER.read_bytes(),"text/javascript")
            else:
                self.respond(PAGE.encode(),"text/html")

        def do_POST(self):
            obj = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                now = time.monotonic()
                if self.path=="/api/playback":
                    activity.update("trial",0,browser_window(mask,2.,obj,now))
                    events.append([obj["playing"],round(obj["offset"],3),bool(obj.get("clockHeartbeat"))])
                state = activity.speaking(now)
            self.respond(json.dumps({"speaking":state}).encode(),"application/json")

    server = ThreadingHTTPServer(("127.0.0.1",0),Handler)
    worker = Thread(target=server.serve_forever,daemon=True)
    worker.start()
    try:
        options = Options()
        for flag in ("--headless=new","--no-proxy-server","--autoplay-policy=no-user-gesture-required","--mute-audio"):
            options.add_argument(flag)
        cache = Path.home()/".cache/selenium/chromedriver/win64"
        drivers = sorted(cache.glob("*/chromedriver.exe"),key=lambda f:f.stat().st_mtime,reverse=True)
        with webdriver.Chrome(options=options, service=Service(str(drivers[0])) if drivers else None) as browser:
            browser.get(f"http://127.0.0.1:{server.server_port}/")
            WebDriverWait(browser,10).until(lambda b:b.execute_script("return !!window.runTrial"))
            probes = browser.execute_async_script("const done=arguments[0];runTrial().then(done,e=>done(String(e)))")
            cancellation = browser.execute_async_script("const done=arguments[0];runCancel().then(done,e=>done(String(e)))")
            late = browser.execute_async_script(
                "const done=arguments[0];runLateReservations().then(done,e=>done(String(e)))"
            )
            version = browser.capabilities["browserVersion"]
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
    if not isinstance(probes,list) or {p["label"]:p["speaking"] for p in probes}!=EXPECTED:
        raise AssertionError(f"Web Audio and motion activity disagree: {probes}")
    if cancellation != dict(accepted=True,didNotRestart=True,stillOwned=False,played=[0,1],
                            cancellation=["cancel-test"],acknowledged=False,lastClock=False):
        raise AssertionError(f"Stopping did not release the browser audio clock: {cancellation}")
    late_expected = [dict(segmented=segmented,acknowledgedEarly=False,offset=0,seconds=.24,
                          lead=.04 if segmented else None,
                          audibleClock=True,lastClock=False,acknowledged=True) for segmented in (True,False)]
    if late != late_expected:
        raise AssertionError(f"Late reservations did not play the entire clip: {late}")
    report = dict(chrome=version, player_sha256=hashlib.sha256(PLAYER.read_bytes()).hexdigest(),
                  scripted_pcm_hz=RATE,physical_microphone_used=False,pcm_seconds=2,voiced_seconds=VOICED,
                  playback_updates=events,probes=probes,cancellation=cancellation,late_reservations=late)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2))
    print("Passed eight playback clock probes, stop during reservation, and both late reservation cases")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
