"""Measure trajectory-to-native-reference latency without opening hardware I/O."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from head_display.proprioception import state
from head_display.trajectory import BLOCK, BLOCKS, CONTROL_HZ, FEATURES, REPLAN, TrajectoryPolicy

MAX_TICKS = 150


def hash_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def body_samples(policy, count, trace):
    if trace is None:
        clock=np.arange(count)/CONTROL_HZ
        # Small, varied observed state only. No simulated action performance is inferred.
        phase=.21*np.arange(29)
        joints=policy.rest[None]+.025*np.sin(2*np.pi*.8*clock[:,None]+phase)
        joints=np.clip(joints,*policy.limits.T)
        pitch=.045*np.sin(2*np.pi*.45*clock)
        root=Rotation.from_euler("y",pitch[:,None]).as_quat()[:,[3,0,1,2]]
        velocities=None
        support=None
    else:
        with np.load(trace,allow_pickle=False) as observed:
            if int(observed["fps"])!=CONTROL_HZ:
                raise ValueError("The latency fixture must have a 50 Hz state clock")
            poses=np.asarray(observed["poses"],dtype="f4")[:count]
            if poses.shape!=(count,36):
                raise ValueError("Expected at least the requested number of 36-axis G1 states")
            if "qvel" in observed and observed["qvel"].shape[1]!=35:
                raise ValueError("Recorded G1 velocities must have 35 coordinates")
            velocities=np.asarray(observed["qvel"],dtype="f4")[:count] if "qvel" in observed else None
            support=np.asarray(observed["support"],dtype="f4")[:count] if "support" in observed else None
        joints,root=poses[:,7:],poses[:,3:7]
    if velocities is not None:
        if velocities.shape!=(count,35):
            raise ValueError("The velocity trace is shorter than the measured poses")
        joint_velocity,angular=velocities[:,6:],velocities[:,3:6]
    else:
        joint_velocity=np.gradient(joints,1/CONTROL_HZ,axis=0)
        quaternion=Rotation.from_quat(root[:,[1,2,3,0]])
        relative=(quaternion[:-1].inv()*quaternion[1:]).as_rotvec()*CONTROL_HZ
        angular=np.vstack((relative[:1],relative))
    support=np.full((count,2),.5,"f4") if support is None else support
    measurements=state(joints,joint_velocity,root,angular)
    if not np.isfinite(measurements).all() or support.shape!=(count,2) or not np.isfinite(support).all():
        raise ValueError("The latency fixture contains malformed body or support measurements")
    return measurements,support


def sample_inputs(count):
    rng=np.random.default_rng(193)
    instruction=rng.normal(size=384).astype("f4")
    instruction/=np.linalg.norm(instruction)
    reserve=count+BLOCKS*BLOCK
    phase=np.arange(reserve)/count
    voiced=(phase>.12)&(phase<.72)&~((phase>=.38)&(phase<.49))
    features=np.zeros((reserve,FEATURES),"f4")
    features[voiced]=rng.normal(0,.04,(voiced.sum(),FEATURES)).astype("f4")
    features[voiced,384]=.08
    features[voiced,392]=1.
    ordinal=np.arange(count)[:,None]+BLOCK*np.arange(BLOCKS)
    block_indices=ordinal[:,:,None]+np.arange(BLOCK)
    active=voiced[block_indices].any(axis=2).astype("f4")
    marker=round(.26*count)
    cues=((ordinal<=marker)&(marker<ordinal+BLOCK)).astype("f4")
    return features[ordinal],instruction,active,cues,phase[:count]>=.85


def percentile_summary(values):
    values=np.asarray(values,dtype=float)
    if not len(values):
        return None
    return dict(ticks=len(values),mean_ms=float(values.mean()),p50_ms=float(np.quantile(values,.5)),
                p95_ms=float(np.quantile(values,.95)),p99_ms=float(np.quantile(values,.99)),
                max_ms=float(values.max()),over_20ms=int((values>20.).sum()))


def run(args):
    if not 2<=args.ticks<=MAX_TICKS or not 0<=args.warmup<args.ticks:
        raise ValueError(f"Run 2–{MAX_TICKS} total ticks with fewer warm-up ticks")
    options=ort.SessionOptions()
    options.intra_op_num_threads=args.encoder_threads
    options.inter_op_num_threads=1
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    load_started=time.perf_counter()
    encoder=ort.InferenceSession(str(args.encoder),options,providers=["CPUExecutionProvider"])
    policy=TrajectoryPolicy(args.bundle)
    worker=policy.start(encoder)
    cold=time.perf_counter()-load_started
    body,support=body_samples(policy,args.ticks,args.trace)
    features,instruction,active,cues,ending=sample_inputs(args.ticks)
    sides={"all":[],"planned":[],"encoder_only":[]}
    started=time.perf_counter()
    for i in range(args.ticks):
        if args.paced:
            delay=started+i/CONTROL_HZ-time.perf_counter()
            if delay>0:
                time.sleep(delay)
        planned=worker.offset>=REPLAN or worker.last_status!=bool(ending[i])
        before=time.perf_counter_ns()
        token=worker.step(body[i],features[i],instruction,active[i],bool(ending[i]),cues[i],support=support[i])
        latency=(time.perf_counter_ns()-before)/1.e6
        if token.shape!=(64,) or not np.isfinite(token).all() or np.any(token<-1) or np.any(token>15/16):
            raise ValueError(f"Invalid stock native encoder reference at tick {i}")
        if i>=args.warmup:
            sides["all"].append(latency)
            sides["planned" if planned else "encoder_only"].append(latency)
    return dict(scope="Policy plus official native SONIC encoder, CPU inference only; no physical publisher or target achievement measured",
                fixture="retained 50 Hz body trace" if args.trace else "varied synthetic measured body samples",
                fixture_sha256=hash_file(args.trace) if args.trace else None,
                trajectory_onnx_sha256=hash_file(args.bundle/"trajectory.onnx"),
                trajectory_config_sha256=hash_file(args.bundle/"trajectory.npz"),
                encoder_sha256=hash_file(args.encoder), host=dict(system=platform.system(),architecture=platform.machine(),
                    ort_version=ort.__version__,cpu_count=os.cpu_count(),affinity_count=len(os.sched_getaffinity(0))
                    if hasattr(os,"sched_getaffinity") else None,encoder_threads=args.encoder_threads,policy_threads=1),
                ticks=args.ticks,warmup_ticks=args.warmup,paced_50_hz=args.paced,cold_load_seconds=cold,
                timing={key:percentile_summary(values) for key,values in sides.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--encoder",type=Path,required=True)
    parser.add_argument("--trace",type=Path)
    parser.add_argument("--encoder-threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--ticks",type=int,default=MAX_TICKS)
    parser.add_argument("--warmup",type=int,default=10)
    parser.add_argument("--paced",action="store_true")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    report=json.dumps(run(args),indent=2)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(report,encoding="utf8")
    print(report,end="")
