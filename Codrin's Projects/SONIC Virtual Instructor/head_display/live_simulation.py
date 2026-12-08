"""Receive one Uno Q turn and step the local G1 controller as its 50 Hz frames arrive."""
import argparse
import json
from pathlib import Path
import struct
import time

import mujoco
import numpy as np
import zmq
from motion.sonic import ASSETS, session, summarize, G1Simulation


def capture(endpoint, output, timeout, stop_file=None):
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    sim=G1Simulation(model,session("model_decoder"))
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    poses=[sim.data.qpos.copy()]
    arrivals=[]
    tokens=[]
    indices=[]
    costs=[]
    first_epoch=None
    active_turn=None
    with zmq.Context() as context, context.socket(zmq.SUB) as sub:
        sub.setsockopt(zmq.SUBSCRIBE,b'pose')
        sub.connect(endpoint)
        print("Local G1 simulation subscribed",flush=True)
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if stop_file and stop_file.exists():
                break
            if not sub.poll(100):
                if (stop_file and stop_file.exists()) or (not stop_file and arrivals and time.monotonic()-arrivals[-1]>3):
                    break
                continue
            packet=sub.recv()
            received=time.monotonic()
            wall=time.time()
            if len(packet)!=4+1280+64*4+4:continue
            index=struct.unpack_from("<i",packet,len(packet)-4)[0]
            header=json.loads(packet[4:1284].rstrip(b'\0'))
            if header.get('v')!=4 or header.get('endian')!='le':raise ValueError('Unsupported pose format')
            clocked=header.get("source_clock")=="browser"
            token=np.frombuffer(packet,dtype='<f4',count=64,offset=1284).copy()
            if "instructor_frame" in header:
                index=header["instructor_frame"]
                if index < 0:
                    sim.step(token)
                    if arrivals and not stop_file and received-arrivals[-1]>3:
                        break
                    continue
                turn=header.get("instructor_turn")
                if active_turn is not None and turn != active_turn:break
                active_turn=turn
            if not arrivals:
                if index and not stop_file and not clocked:continue
                first_epoch=wall
                poses[0]=sim.data.qpos.copy()
            if index!=len(indices) and not stop_file and not clocked:
                raise RuntimeError(f"Expected reference {len(indices)}, received {index}.")
            if indices and index<=indices[-1]:raise ValueError("Out-of-order SONIC frames")
            before=time.monotonic()
            sim.step(token)
            costs.append(time.monotonic()-before)
            poses.append(sim.data.qpos.copy())
            indices.append(index)
            tokens.append(token)
            arrivals.append(received)
    if not indices:raise TimeoutError('No turn received before timeout')
    poses=np.asarray(poses)
    np.savez_compressed(output,poses=poses,indices=indices,tokens=tokens,first_epoch=first_epoch,
                        arrival_seconds=np.subtract(arrivals,arrivals[0]),step_seconds=costs)
    receipt=dict(frames=len(indices),wall_seconds=round(arrivals[-1]-arrivals[0],3),
                 p95_controller_ms=round(np.percentile(costs,95)*1000,2),**summarize(model,poses))
    output.with_suffix(".json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--timeout",type=float,default=180.)
    parser.add_argument("--stop-file",type=Path)
    args=parser.parse_args()
    capture(args.endpoint,args.output,args.timeout,args.stop_file)
