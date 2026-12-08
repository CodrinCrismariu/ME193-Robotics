"""Warm ECHO-G speech-to-G1 worker. Bind it on the motion host loopback."""
from argparse import ArgumentParser
import base64
import binascii
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
from io import BytesIO
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import time

import numpy as np
import soundfile as sf


class EchoWorker:
    def __init__(self,device,*,audio_only=False,cpu_int8=False):
        self.audio_only=audio_only
        if audio_only:
            from professor_action.echo_audio_only import AudioOnlyEcho

            self.prior=AudioOnlyEcho(device,cpu_int8=cpu_int8)
        else:
            from echo_motion import GesturePrior
            from gesture_features import extract, warm_encoders

            self.prior=GesturePrior(device=device)
            encoders=warm_encoders(device)
            self.extract=lambda jobs:extract(jobs,encoders,device)
        self.lock=Lock()

    def generate(self,wav,text):
        if not self.audio_only and (not isinstance(text,str) or not 0<len(text.strip())<=8000):
            raise ValueError("ECHO-G requires the committed spoken text")
        info=sf.info(BytesIO(wav))
        if info.channels!=1 or not 8000<=info.samplerate<=48000 or not .07<=info.duration<=90:
            raise ValueError("ECHO-G expects mono speech between 70 ms and 90 s")
        sha=hashlib.sha256(wav).hexdigest()
        started=time.monotonic()
        seed=int(sha[:8],16)
        with self.lock:
            if self.audio_only:
                joints,rotation,details=self.prior.reference(wav,seed)
            else:
                with TemporaryDirectory(prefix="echo-speech-") as work:
                    path=Path(work)/"voice.wav"
                    path.write_bytes(wav)
                    joints,rotation,details=self.prior.reference(text,path,seed,extractor=self.extract)
        qpos=np.column_stack((np.tile([0.,0.,.789],(len(joints),1)),rotation,joints))
        details.update(total_s=time.monotonic()-started,frames=len(qpos),word_rate=30)
        buffer=BytesIO()
        np.savez_compressed(buffer,qpos=qpos.astype("f4"),fps=30.,voice_sha256=sha,
                            timing=json.dumps(details))
        return buffer.getvalue(),details


def api(worker):
    class Handler(BaseHTTPRequestHandler):
        def send_data(self,status,kind,body):
            self.send_response(status)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):
                pass

        def do_GET(self):
            self.send_data(200 if self.path=="/health" else 404,"application/json",b"{}")

        def do_POST(self):
            if self.path!="/generate":
                self.send_data(404,"application/json",b"{}")
                return
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 0<length<=12_000_000:
                    raise ValueError("Invalid ECHO-G request size")
                payload=json.loads(self.rfile.read(length))
                wav=base64.b64decode(payload["pcm"],validate=True)
                result,_=worker.generate(wav,payload.get("reply"))
                self.send_data(200,"application/octet-stream",result)
            except (OSError,ValueError,TypeError,KeyError,RuntimeError,binascii.Error) as error:
                self.send_data(400,"application/json",json.dumps({"error":str(error)}).encode())

        def log_message(self,*_):
            pass

    return Handler


def serve_spool(worker,folder,idle_seconds):
    requests=folder/"requests"
    results=folder/"results"
    for path in (requests,results):
        path.mkdir(parents=True,exist_ok=True)
    (folder/"ready").write_text("ready\n",encoding="ascii")
    deadline=time.monotonic()+idle_seconds
    try:
        while time.monotonic()<deadline:
            for job in sorted(requests.glob("*.json"),key=lambda p:p.stat().st_mtime_ns):
                if not re.fullmatch("[a-f0-9]{32}",job.stem):
                    continue
                result=results/(job.stem+".npz")
                error=results/(job.stem+".error")
                if result.exists() or error.exists():
                    continue
                try:
                    if job.stat().st_size>12_000_000:
                        raise ValueError("ECHO-G request is too large")
                    data=json.loads(job.read_bytes())
                    wav=base64.b64decode(data["pcm"],validate=True)
                    binary,details=worker.generate(wav,data["reply"])
                    temporary=result.with_suffix(".tmp")
                    temporary.write_bytes(binary)
                    temporary.replace(result)
                    print(job.stem,json.dumps(details),flush=True)
                except (OSError,ValueError,TypeError,RuntimeError,KeyError,binascii.Error) as exc:
                    error.write_text(str(exc),encoding="utf8")
                    print(job.stem,"failed",str(exc),flush=True)
                finally:
                    job.unlink(missing_ok=True)
                deadline=time.monotonic()+idle_seconds
            time.sleep(.12)
    finally:
        (folder/"ready").unlink(missing_ok=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=18092)
    parser.add_argument("--spool",type=Path)
    parser.add_argument("--idle-seconds",type=float,default=240.)
    parser.add_argument("--warmup-take",type=Path,help="Completed private speech take for the first inference")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--audio-only",action="store_true",help="Use pinned local audio-only weights without text or a spool")
    parser.add_argument("--cpu-int8",action="store_true",help="Quantize linear layers in the local CPU audio-only models at startup")
    args=parser.parse_args()
    if args.audio_only and args.spool:
        parser.error("--audio-only requires the local HTTP server")
    if args.cpu_int8 and (not args.audio_only or args.device!="cpu"):
        parser.error("--cpu-int8 requires --audio-only and --device cpu")
    started=time.monotonic()
    worker=EchoWorker(args.device,audio_only=args.audio_only,cpu_int8=args.cpu_int8)
    if args.warmup_take is not None:
        wav=(args.warmup_take/"voice.wav").read_bytes()
        voice=json.loads((args.warmup_take/"voice.json").read_bytes())
        if hashlib.sha256(wav).hexdigest()!=voice["output_sha256"]:
            raise ValueError("ECHO-G warm-up audio differs from its receipt")
        _,timing=worker.generate(wav,voice["spoken_text"])
        print(f"ECHO-G first inference warmed in {timing['total_s']:.2f} s",flush=True)
    if args.spool:
        return serve_spool(worker,args.spool,args.idle_seconds)
    with ThreadingHTTPServer(("127.0.0.1",args.port),api(worker)) as server:
        print(f"ECHO-G ready after {time.monotonic()-started:.2f} s",flush=True)
        server.serve_forever()


if __name__=="__main__":
    main()
