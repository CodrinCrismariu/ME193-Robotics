"""Exercise the isolated Uno Q profile against a local SONIC simulator."""
from argparse import ArgumentParser
from contextlib import ExitStack
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import re
import shlex
import subprocess
from tempfile import TemporaryDirectory
from threading import Event,Thread
from uuid import uuid4
import math

import msgpack
import numpy as np
import zmq

from professor_action.echo_coordinator import EchoCoSpeech
from professor_action.jetson_motion_link import TOPIC
from professor_action.kimodo_board_demo import (
    STACK_QUESTIONS, WINDOWLESS, connect_board, isolate_board, turns, wait_ready,
)
from professor_action.kimodo_bridge import Simulation, Spool, handler
from head_display.mqtt_service import DEFAULT_BROKER


class SlurmSpool(Spool):
    """For testing, poll on the worker node to avoid cross-client NFS lookup delays."""

    def __init__(self, command, directory, job=None):
        super().__init__(command,directory)
        self.job=job

    def remote(self,command,payload=None,*,timeout=20):
        if self.job:
            command=(f"srun --quiet --jobid={self.job:d} --overlap --exact -N1 -n1 -c1 "
                     f"/bin/sh -c {shlex.quote(command)}")
        return super().remote(command,payload,timeout=timeout)


class SavedActions:
    """Use only checksum-verified Kimodo outputs for the two known actions."""

    def __init__(self, data):
        fresh=data.parent/"hybrid-review/bow-recovery/fresh-inputs"
        bow=json.loads((fresh/"receipt.json").read_text())
        high=json.loads((data/"high-five.json").read_text())
        self.samples=((fresh/bow["samples"][1]["file"],bow,bow["samples"][1]["sha256"]),
                      (data/"high-five.npz",high["receipt"],high["sha256"]))

    def generate(self,texts,seconds,start,final,*,job_id,**kwargs):
        caption=" ".join(texts)
        if re.search(r"\bbow\b",caption,re.I):
            selected=0
        elif (re.search(r"\bhigh[ -]?five\b",caption,re.I) and re.search(r"\bleft\b",caption,re.I)
              and re.search(r"step (?:back|backward)",caption,re.I)):
            selected=1
        else:
            raise ValueError("The requested action has no verified benchmark fixture")
        path,receipt,sha=self.samples[selected]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError("The archived Kimodo reference changed")
        with np.load(path,allow_pickle=False) as track:
            sample=(track["qpos"].astype("f8"),float(track["fps"]),sha)
        return [sample],dict(receipt,id=job_id,mode="retained Kimodo sample")


def imu(stop,port):
    with zmq.Context() as context, context.socket(zmq.PUB) as socket:
        socket.setsockopt(zmq.LINGER,0)
        socket.bind(f"tcp://127.0.0.1:{port}")
        heading=math.radians(37.5)
        quat=[math.cos(heading/2),0.,0.,math.sin(heading/2)]
        data=TOPIC+msgpack.packb(dict(base_quat=quat,body_q=[0.]*29,body_dq=[0.]*29))
        while not stop.wait(.025):
            socket.send(data)


def summarize(data, sim_archive):
    with np.load(sim_archive/"session.npz",allow_pickle=False) as tape:
        clock,owners,poses=tape["clock"],tape["owners"],tape["poses"]
        turn_ids=tape["turns"].astype(str)
    intervals=np.diff(clock)*1000
    per_turn={}
    for turn in data:
        speech_id=turn["result"].get("speech_turn")
        motion_id=turn["result"].get("motion_turn")
        per_turn[turn["case"]]=dict(
            speech_ticks=int(np.count_nonzero((turn_ids==speech_id)&(owners=="speech"))) if speech_id else 0,
            motion_ticks=int(np.count_nonzero((turn_ids==motion_id)&(owners=="kimodo"))) if motion_id else 0,
        )
    return dict(ticks=len(clock),effective_hz=(len(clock)-1)/float(np.ptp(clock)),
                tick_interval_p50_ms=float(np.quantile(intervals,.50)),
                tick_interval_p95_ms=float(np.quantile(intervals,.95)),
                tick_interval_p99_ms=float(np.quantile(intervals,.99)),
                tick_gaps_over_30ms=int(np.count_nonzero(intervals>30)),
                min_pelvis_m=float(poses[:,2].min()),per_turn=per_turn)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--echo-spool")
    parser.add_argument("--no-cospeech",action="store_true",help="Benchmark the Uno without a motion generation worker")
    parser.add_argument("--buffered-tutor",action="store_true",help="Wait for the completed reply before passing it to TTS")
    parser.add_argument("--echo-job",type=int,help="Use the allocated worker node for spool I/O")
    parser.add_argument("--kimodo-spool",help="Generate fresh Kimodo trajectories on the allocated node")
    parser.add_argument("--capture",type=Path,help="Save the exact per-chunk audio and face timeline")
    parser.add_argument("--stereo-question",action="store_true")
    parser.add_argument("--port",type=int,default=18116)
    parser.add_argument("--bridge",type=int,default=18117)
    parser.add_argument("--imu",type=int,default=18118)
    parser.add_argument("--case",choices=STACK_QUESTIONS,action="append")
    parser.add_argument("--mqtt-loopback",type=int,help="Use an isolated localhost WebSocket broker at this port")
    args=parser.parse_args()
    if not args.no_cospeech and not args.echo_spool:
        parser.error("--echo-spool is required unless --no-cospeech is set")
    tests=args.case or list(STACK_QUESTIONS)
    questions=STACK_QUESTIONS.copy()
    if args.stereo_question:
        questions["long-explanation"]="How do two cameras estimate depth? Explain stereo disparity in three sentences."
    broker=f"ws://127.0.0.1:{args.mqtt_loopback}/mqtt" if args.mqtt_loopback else DEFAULT_BROKER
    args.output.mkdir(parents=True,exist_ok=True)
    identity=uuid4().hex[:10]
    prefix=["wsl.exe","-d","Ubuntu-24.04","--exec"]
    cmd=prefix+["ssh","-T","-S","/home/useru/.ssh/sockets/professor-voice","-o","BatchMode=yes","hpc"]
    echo=None if args.no_cospeech else EchoCoSpeech(worker=None,spool=SlurmSpool(cmd,args.echo_spool,args.echo_job))
    board=connect_board()
    archive=args.output/"physics"
    stop=Event()
    sender=Thread(target=imu,args=(stop,args.imu),daemon=True)
    sender.start()
    with TemporaryDirectory(prefix="g1-stack-") as work, ExitStack() as context:
        log=context.enter_context((args.output/"uno.log").open("w",encoding="utf8"))
        action_source=(SlurmSpool(cmd,args.kimodo_spool,args.echo_job) if args.kimodo_spool
                       else SavedActions(args.output.parent))
        sim=Simulation(action_source,archive,cospeech=echo)
        scratch=args.capture or Path(work)
        scratch.mkdir(parents=True,exist_ok=True)
        context.callback(sim.close)
        server=context.enter_context(ThreadingHTTPServer(("127.0.0.1",args.bridge),handler(sim)))
        api=Thread(target=server.serve_forever,daemon=True)
        api.start()
        context.callback(server.shutdown)
        child=isolate_board(board,identity,"codrin-kimodo-"+identity,args.port,args.bridge,log,
                            segments=True,telemetry_port=args.imu,broker=broker,broker_forward_port=args.mqtt_loopback,
                            stream_tutor=not args.buffered_tutor)
        remote=f"/tmp/sonic-kimodo-{identity}"
        try:
            base=f"http://127.0.0.1:{args.port}"
            wait_ready(base,child)
            print("Isolated Uno Q stack ready",flush=True)
            report,ack=turns(base,f"http://127.0.0.1:{args.bridge}",scratch,identity,145,
                             cases=tests,contents=questions,broker=broker,capture_media=bool(args.capture))
            result=dict(turns=report,mqtt_receipts=ack,simulation=summarize(report,archive),
                        sources=dict(uno="physical board",echo="disabled" if args.no_cospeech else "private Tufts GPU",
                                     tutor="buffered" if args.buffered_tutor else "streamed",
                                     kimodo="fresh private Tufts GPU" if args.kimodo_spool else "retained native samples",
                                     yaw="simulated IMU with 37.5 degree yaw",
                                     plant="laptop SONIC and MuJoCo",mqtt=broker))
            (args.output/"report.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
        finally:
            progress=scratch/"turns.json"
            if progress.exists():
                (args.output/"turns.json").write_bytes(progress.read_bytes())
            command=(f'pid=$(cat {remote}/supervisor.pid 2>/dev/null) && '
                     f'tr "\\0" " " < "/proc/$pid/cmdline" | grep -Fq {remote} && '
                     'kill -TERM "$pid" 2>/dev/null || true')
            subprocess.run([*board[:-1],"-T",board[-1],command],check=False,timeout=8,creationflags=WINDOWLESS)
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)
            stop.set()
    sender.join(1.)


if __name__=="__main__":
    main()
