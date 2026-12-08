"""Run one 50 Hz G1 simulation through input, speech, gaps, and subsequent turns."""
import argparse
import json
from pathlib import Path
import secrets
import socket
import struct
import time

import mujoco
import numpy as np
import zmq

from head_display.feedback_publisher import REPORT
from head_display.proprioception import state
from motion.sonic import ASSETS,G1Simulation,reserve_stance,session


def capture(endpoint,host,port,out,stop,timeout):
    g1=G1Simulation(mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml")),session("model_decoder"))
    active=reserve_stance()
    sid=secrets.token_bytes(8);poses=[g1.data.qpos.copy()];rows=[]
    turn="";index=-1;crc=0;seq=-1;age=-1.
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as udp,zmq.Context() as ctx,ctx.socket(zmq.SUB) as sub:
        sub.setsockopt(zmq.SUBSCRIBE,b"pose");sub.connect(endpoint)
        print("Persistent G1 simulation subscribed",flush=True)
        started=deadline=time.monotonic()
        while time.monotonic()-started<timeout and not stop.exists():
            wait=deadline-time.monotonic()
            if wait>0:time.sleep(wait)
            now=time.monotonic();deadline+=.02
            if deadline<now-.02:deadline=now+.02
            body=state(g1.data.qpos[7:],g1.data.qvel[6:],g1.data.qpos[3:7],g1.data.qvel[3:6])
            udp.sendto(REPORT.pack(b"SG1P",sid,len(rows),*body),(host,port))
            received=False
            while True:
                try:packet=sub.recv(zmq.NOBLOCK)
                except zmq.Again:break
                if len(packet)!=1544 or not packet.startswith(b"pose"):continue
                h=json.loads(packet[4:1284].rstrip(b"\0"))
                if h.get("v")!=4 or h.get("endian")!="le":continue
                active=np.frombuffer(packet,"<f4",count=64,offset=1284).copy()
                turn=h.get("instructor_turn") or "";index=int(h.get("instructor_frame",-1))
                crc=int(h.get("source_crc",0));seq=int(h.get("state_seq",-1));age=float(h.get("state_age_ms",-1));received=True
            wall=time.time()
            g1.step(active)
            poses.append(g1.data.qpos.copy())
            rows.append((wall,turn,index,crc,seq,age,received,active.copy()))
    if not rows:raise ValueError("No continuous simulation frames")
    epochs,turns,frames,crc,seq,age,received,toks=zip(*rows)
    np.savez_compressed(out,epochs=epochs,turns=np.asarray(turns,"U32"),frames=frames,crc=np.asarray(crc,"u4"),
                        state_seq=seq,age_ms=age,received=received,tokens=np.asarray(toks,"f4"),poses=np.asarray(poses))
    print(len(rows),"continuous controller ticks",flush=True)


def partition(root,receipts):
    with np.load(root/"continuous-live.npz",allow_pickle=False) as x:
        epochs=x["epochs"]; poses=x["poses"];turns=x["turns"];received=x["received"];frames=x["frames"]
        codes=x["tokens"];crc=x["crc"];age=x["age_ms"];seq=x["state_seq"]
        for n,r in enumerate(receipts):
            folder=root/r["label"];use=np.where((turns==r["id"])&received&(frames>=0))[0]
            if not len(use):raise ValueError("Missing published motion for "+r["label"])
            if np.any(np.diff(frames[use])<=0):raise ValueError("Unexpected frame order")
            begin=max(0,np.searchsorted(epochs,r["prompt_start_epoch"])-1)
            end=np.searchsorted(epochs,receipts[n+1]["prompt_start_epoch"])-1 if n+1<len(receipts) else len(epochs)
            np.savez_compressed(folder/"live.npz",poses=np.concatenate((poses[use[0]:use[0]+1],poses[use+1])),
                indices=frames[use],tokens=codes[use],first_epoch=epochs[use[0]],arrival_seconds=epochs[use]-epochs[use[0]],
                source_crc=crc[use],state_seq=seq[use],state_age_ms=age[use],
                feedback_round_trip_ms=np.where(seq[use]>=0,1000*(epochs[use]-epochs[np.maximum(0,seq[use])]),np.nan),
                world_epochs=epochs[begin:end],
                world_poses=poses[begin:end+1],world_source_frames=frames[begin:end])


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--endpoint",required=True);a.add_argument("--host",required=True)
    a.add_argument("--port",type=int,default=5557);a.add_argument("--output",type=Path,required=True)
    a.add_argument("--stop-file",type=Path,required=True);a.add_argument("--timeout",type=float,default=1800)
    x=a.parse_args();capture(x.endpoint,x.host,x.port,x.output,x.stop_file,x.timeout)

