"""Record two real Uno Q WAV-input turns and the digital Web Audio mix. No capture device is opened."""
import argparse
import base64
from contextlib import contextmanager,ExitStack,nullcontext
from head_display.proprioception import verify_references
import json
from math import gcd
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/action-head'
PROMPTS={'command':'Bow while explaining feedback control.','definition':'Explain what a bow is.'}
# Tee the actual scheduled sources to a digital recorder. Refuse device access for this session.
INSTALL="""
if(navigator.mediaDevices) navigator.mediaDevices.getUserMedia=()=>Promise.reject(new Error('No physical input in a scripted demo'));
const Native=window.AudioContext;
window.AudioContext=class extends Native {
 constructor(...a){super(...a);window.demoAudio=this;window.mix=this.createMediaStreamDestination();}
 createBufferSource(){
   const node=super.createBufferSource(), conn=node.connect.bind(node),ctx=this;
   node.connect=function(dest,...args){if(dest===ctx.destination)conn(window.mix);return conn(dest,...args);};
   return node;
 }
};
"""
PLAY="""
const [data, mode, done]=arguments;
(async()=>{
const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));
const ctx=window.demoAudio, buffer=await ctx.decodeAudioData(bytes.buffer.slice(0));
const src=ctx.createBufferSource();src.buffer=buffer;src.connect(ctx.destination);
const at=ctx.currentTime+.08, epoch=Date.now()/1000+at-ctx.currentTime;
await new Promise(resolve=>{src.onended=resolve;src.start(at);});
const upload=Date.now()/1000;
const response=await fetch('/api/mic/upload?voice=professor&tutor='+encodeURIComponent(mode)+'&fresh=1',{method:'POST',headers:{'Content-Type':'audio/wav'},body:bytes});
const result=await response.json();if(!response.ok)throw Error(result.error);
done({epoch,upload,id:result.id});
})().catch(e=>done({error:String(e)}));
"""
def fixture(source,dest):
    samples,rate=sf.read(source,dtype='float32')
    div=gcd(16000,rate);y=resample_poly(samples,16000//div,rate//div).astype('f4')
    spoken=np.where(abs(y)>max(.005,np.max(abs(y))*.015))[0]
    lo=max(0,int(spoken[0])-1600);hi=int(spoken[-1])+1
    signal=np.r_[y[lo:hi],np.zeros(2880,'f4')]
    sf.write(dest,signal,16000,subtype='PCM_16')
    return (hi-lo)/16000

@contextmanager
def controller(board,folder,continuous=False,timeout=240):
    module="head_display.live_session" if continuous else "head_display.live_simulation"
    output=folder/("continuous-live.npz" if continuous else "live.npz")
    stop=folder/("stop-controller" if continuous else "stop")
    log=folder/"simulation.log"
    args=[sys.executable,"-u","-m",module,"--endpoint","tcp://"+board+":5556","--output",str(output),
          "--timeout",str(timeout),"--stop-file",str(stop)]
    if continuous:args+=["--host",board]
    with log.open("w") as out:
        process=subprocess.Popen(args,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+40
            while "subscribed" not in log.read_text(errors="replace"):
                if process.poll() is not None or time.monotonic()>deadline:raise RuntimeError(log.read_text())
                time.sleep(.1)
            yield process
        finally:
            stop.touch()
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:process.terminate();process.wait()
        if process.returncode:raise RuntimeError(log.read_text())

def record(board,session,prompts=None,question_dir=None,continuous=False,*,tutor='full',playback=None):
    prompts=PROMPTS if prompts is None else prompts
    question_dir=OUT/"questions" if question_dir is None else Path(question_dir)
    session.mkdir(exist_ok=False,parents=True)
    opts=Options()
    for flag in ('--headless=new','--mute-audio','--window-size=720,660','--no-proxy-server',
                 '--enable-unsafe-swiftshader','--autoplay-policy=no-user-gesture-required'):opts.add_argument(flag)
    drivers=sorted((Path.home()/'.cache/selenium/chromedriver/win64').glob('*/chromedriver.exe'),key=lambda p:p.stat().st_mtime,reverse=True)
    http=requests.Session();http.trust_env=False
    base='http://'+board+':8088'
    assert http.get(base+'/api/state',timeout=3).json()['current'] is None
    receipts=[]
    with webdriver.Chrome(service=Service(str(drivers[0])),options=opts) as browser, ExitStack() as capture:
        if continuous:capture.enter_context(controller(board,session,True,max(240,len(prompts)*230)))
        browser.execute_cdp_cmd('Page.addScriptToEvaluateOnNewDocument',{'source':INSTALL})
        browser.get(base+'/?welcome=off'+('&playback='+playback if playback else ''))
        WebDriverWait(browser,50).until(lambda d:d.execute_script("return document.body.dataset.ready==='true'"))
        browser.find_element('id','gate').click()
        browser.set_script_timeout(45)
        WebDriverWait(browser,10).until(lambda d:d.execute_script("return window.demoAudio?.state==='running'"))
        browser.execute_script("""
          window.clockTone=demoAudio.createConstantSource();window.clockTone.offset.value=0.000001;
          clockTone.connect(mix);clockTone.connect(demoAudio.destination);clockTone.start();
          window.recordParts=[];window.rec=new MediaRecorder(mix.stream,{mimeType:'audio/webm;codecs=opus'});
          window.rec.ondataavailable=e=>recordParts.push(e.data);window.rec.start(500);""")
        for label,prompt in prompts.items():
            folder=session/label;folder.mkdir()
            end=fixture(question_dir/(label+'-source.wav'),folder/'microphone.wav')
            (folder/'prompt.txt').write_text(prompt,encoding='utf8')
            with (nullcontext() if continuous else controller(board,folder)):
                event=browser.execute_async_script(PLAY,base64.b64encode((folder/'microphone.wav').read_bytes()).decode(),tutor)
                if 'error' in event:raise RuntimeError(event['error'])
                job=event['id'];eos=event['epoch']+end
                deadline=time.monotonic()+220;heard=None
                while time.monotonic()<deadline:
                    state=http.get(base+'/api/state',params={'listening':job},timeout=4).json()
                    heard=state.get('heard',heard)
                    if state.get('last') and state['last'].get('id')==job and not state['current']:break
                    time.sleep(.12)
                else:raise TimeoutError('Board turn '+job)
                if state['last']['state'] not in ('done','motion_unconfirmed') or state['last'].get('playback')!='confirmed':raise RuntimeError(state['last'])
                timings=browser.execute_script("return window.instructorPlayback || []")
                if len(timings)!=state['last']['parts']:raise RuntimeError(f"Missing playback events: {timings}")
                receipts.append(dict(label=label,id=job,source='scripted digital WAV',heard=heard,result=state['last'],
                     prompt_start_epoch=event['epoch'],upload_epoch=event['upload'],prompt_speech_end_s=end,speech_end_epoch=eos,
                     clip_starts_from_speech_end=[x['epoch']-eos for x in timings],browser=timings))
                (folder/'presentation.json').write_text(json.dumps(receipts[-1],indent=2))
                print(label,heard,round(timings[0]['epoch']-eos,2),state['last']['motion'],flush=True)
        result=browser.execute_async_script("""
            const done=arguments[0];rec.onstop=()=>{
              const fr=new FileReader();fr.onload=()=>done(fr.result.split(',')[1]);fr.readAsDataURL(new Blob(recordParts,{type:'audio/webm'}));};rec.stop();""")
        (session/'direct-audio.webm').write_bytes(base64.b64decode(result))
    if continuous:
        from head_display.live_session import partition
        partition(session,receipts)
    for receipt in receipts:
        folder=session/receipt['label'];job=receipt['id']
        subprocess.run(['scp','-q','-r','-o','HostKeyAlias=unoq','-o','BatchMode=yes',
           'arduino@'+board+':sonic-instructor/turns/'+job+'/.',str(folder)],check=True)
        wav,sr=sf.read(folder/'voice.wav',dtype='float32')
        bins=np.lib.stride_tricks.sliding_window_view(wav,round(sr*.02))[::round(sr*.01)]
        start=np.flatnonzero(np.mean(bins**2,axis=1)**.5>.009)
        if not len(start):raise ValueError('No audible reply')
        receipt['first_word_s']=round(receipt['clip_starts_from_speech_end'][0]+start[0]*.01,3)
        receipt['word_onset_rule']='first 20 ms output window above -40.9 dBFS, 10 ms stride'
        with np.load(folder/'live.npz') as tr:
            refs=np.load(folder/'sonic-tokens.npy')
            verify_references(tr,refs)
            if 'state_seq' in tr:
                receipt['measured_feedback_fraction']=float(np.mean(tr['state_seq']>=0))
                receipt['median_feedback_age_ms']=float(np.median(tr['state_age_ms']))
                if 'feedback_round_trip_ms' in tr:
                    receipt['median_feedback_round_trip_ms']=round(float(np.nanmedian(tr['feedback_round_trip_ms'])),2)
            receipt['received_packets']=len(tr['indices']);receipt['offered_packets']=len(refs)
        (folder/'presentation.json').write_text(json.dumps(receipt,indent=2))
    (session/'timings.json').write_text(json.dumps(receipts,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('out',type=Path);a.add_argument('--board',default='10.243.94.25')
    args=a.parse_args();record(args.board,args.out.resolve())

