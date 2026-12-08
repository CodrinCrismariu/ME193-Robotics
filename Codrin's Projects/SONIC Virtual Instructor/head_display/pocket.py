"""Low-latency reference-conditioned speech. The approved weights and voice state stay on the Uno."""
import argparse
import atexit
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import tempfile
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import wave
import numpy as np


def hashfile(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def model_paths(home, size, bundle=None):
    root=Path(home).resolve()
    name=bundle or f"pocket-{size}m"
    if size not in (2,7,18) or name!=Path(name).name or not name.startswith(f"pocket-{size}m"):
        raise ValueError("Invalid Pocket model bundle")
    return root/"models"/name, root/"private"/(f"professor-{name}.safetensors" if bundle else f"professor-pocket-{size}m.safetensors")


def configure(home, size, bundle=None):
    root=Path(home).resolve()
    folder,state=model_paths(root,size,bundle)
    model=folder/"config.yaml"
    ref=root/"private/reference.wav"
    with tempfile.TemporaryDirectory(dir=state.parent) as tmp:
        new=Path(tmp)/"state.safetensors"
        subprocess.run([str(root/"bin/pocket-3.3/pocket-tts"),"export-voice","--config",str(model),
                        str(ref),str(new)],check=True,env={**os.environ,"RAYON_NUM_THREADS":"2","OMP_NUM_THREADS":"2"},timeout=120)
        new.chmod(0o600)
        data=dict(size=size,bundle=bundle,state_sha256=hashfile(new),reference_sha256=hashfile(ref),
                  checkpoint_sha256=hashfile(folder/"model.safetensors"))
        color=folder/"color-filter.npz"
        if color.exists():data["color_filter_sha256"]=hashfile(color)
        new.replace(state)
        descriptor=Path(tmp)/"voice.json"
        descriptor.write_text(json.dumps(data))
        descriptor.replace(root/"private/pocket-voice.json")
    active_voice.cache_clear()


@lru_cache(maxsize=4)
def active_voice(home, descriptor):
    data=json.loads(descriptor)
    size=data["size"]
    folder,state=model_paths(home,size,data.get("bundle"))
    ckpt=hashfile(folder/"model.safetensors")
    if (hashfile(Path(home)/"private/reference.wav")!=data["reference_sha256"]
        or hashfile(state)!=data["state_sha256"] or data.get("checkpoint_sha256",ckpt)!=ckpt):
        raise ValueError("The Pocket checkpoint or reference changed. Re-export its voice state.")
    color=folder/"color-filter.npz"
    color_sha=hashfile(color) if color.is_file() else None
    if color_sha!=data.get("color_filter_sha256"):
        raise ValueError("The Pocket output filter changed. Re-select this voice bundle.")
    return size,folder,state,ckpt,color_sha


def choice(home):
    path=Path(home)/"private/pocket-voice.json"
    return active_voice(str(home),path.read_text()) if path.is_file() else None


def configured(home):
    active=choice(home)
    return active[0] if active else None


class Pocket:
    def __init__(self, home, size=None, config=None, state=None, *,
                 executable=None, quantize=False, threads=2):
        self.home=Path(home)
        self.size=size
        if config is None or state is None:
            folder,default_state=model_paths(home,size)
            config=config or folder/"config.yaml"
            state=state or default_state
        self.config=Path(config)
        self.state=Path(state)
        self.executable=Path(executable) if executable else self.home/"bin/pocket-3.3/pocket-tts"
        self.quantize=quantize
        self.threads=str(threads)
        self.proc=None
        color=Path(self.config).parent/"color-filter.npz"
        self.taps=None
        if color.is_file():
            with np.load(color) as coefficients:
                self.taps=coefficients["taps"].astype("f8")
                self.filter_rate=int(coefficients["sample_rate"])
        atexit.register(self.close)

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def start(self):
        if self.proc and self.proc.poll() is None:
            return
        with socket.socket() as address:
            address.bind(("127.0.0.1",0))
            port=address.getsockname()[1]
        self.url=f"http://127.0.0.1:{port}"
        args=[str(self.executable),"serve","--host","127.0.0.1","--port",str(port),
              "--config",str(self.config),"--default-voice",str(self.state)]
        if self.quantize:
            args.append("--quantize")
        env={**os.environ,"RAYON_NUM_THREADS":self.threads,"OMP_NUM_THREADS":self.threads}
        logs=self.home/"logs"
        logs.mkdir(parents=True,exist_ok=True)
        flags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0
        with (logs/"pocket-runtime.log").open("a") as log:
            self.proc=subprocess.Popen(args,env=env,stdout=log,stderr=log,creationflags=flags)
        until=time.monotonic()+40
        while self.proc.poll() is None and time.monotonic()<until:
            try:
                with urlopen(self.url+"/health",timeout=.6) as response:
                    if response.status==200:return
            except (URLError,TimeoutError):
                time.sleep(.1)
        self.close()
        raise RuntimeError("The local Pocket TTS worker could not start. Check logs/pocket-runtime.log.")

    def synthesize(self,text,on_pcm=None,trim_start=False):
        self.start()
        req=Request(self.url+"/tts",data=urlencode({"text":text}).encode(),
                    headers={"Content-Type":"application/x-www-form-urlencoded"})
        with urlopen(req,timeout=150) as response, wave.open(response,"rb") as audio:
            if audio.getnchannels()!=1 or audio.getsampwidth()!=2:
                raise ValueError("Unexpected Pocket TTS audio format.")
            rate=audio.getframerate()
            chunks=[]
            prefix=b""
            looking_for_onset=trim_start
            if self.taps is not None:
                if self.filter_rate!=rate:raise ValueError("Voice filter sample rate differs from Pocket")
                from scipy.signal import lfilter
                delay=np.zeros(len(self.taps)-1)
            while chunk:=audio.readframes(max(1,round(rate*.08))):
                if self.taps is not None:
                    y,delay=lfilter(self.taps,[1.],np.frombuffer(chunk,dtype="<i2").astype("f8"),zi=delay)
                    chunk=np.clip(np.rint(y),-32768,32767).astype("<i2").tobytes()
                if looking_for_onset:
                    prefix+=chunk
                    pcm=np.frombuffer(prefix,dtype="<i2")
                    # Keep 45 ms of quiet before the first audible sound, including
                    # the start of low-energy consonants. Timing inside speech stays intact.
                    audible=np.flatnonzero(np.abs(pcm.astype("i4"))>52)
                    retain=round(rate*.045)
                    if not len(audible):
                        prefix=prefix[-2*retain:]
                        continue
                    chunk=prefix[2*max(0,int(audible[0])-retain):]
                    prefix=b"";looking_for_onset=False
                if on_pcm:on_pcm(rate,chunk)
                chunks.append(chunk)
            if not chunks and prefix:chunks.append(prefix)
            return np.frombuffer(b"".join(chunks),dtype="<i2"),rate


@lru_cache(maxsize=1)
def _resident(home,size,config,state,checkpoint):
    return Pocket(home,size,config,state)


def resident(home,size):
    active=choice(home)
    if active is None or size!=active[0]:
        raise ValueError("Requested Pocket size is no longer active")
    _,folder,state,ckpt,color_sha=active
    return _resident(home,size,folder/"config.yaml",state,(ckpt,color_sha))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--home",default=".")
    ap.add_argument("--size",type=int,choices=(2,7,18),required=True)
    ap.add_argument("--bundle")
    args=ap.parse_args()
    configure(args.home,args.size,args.bundle)

