"""Sample full-body speech gestures from ECHO-G's audio/text rectified-flow model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import subprocess
import sys
import time
import wave
import numpy as np
import torch
from filelock import FileLock
from scipy.spatial.transform import Rotation
ROOT=Path(os.environ.get('INSTRUCTOR_ECHO_ROOT',str(Path(__file__).resolve().parent)))

BASE=ROOT/"assets/echo_g"
CACHE_VERSION="echo-v0.2.0-ctc-r2"


def prepare_requests(reply,voice):
    with wave.open(str(voice),"rb") as wav:
        duration=wav.getnframes()/wav.getframerate()
    key=hashlib.sha256()
    key.update(CACHE_VERSION.encode())
    key.update(Path(voice).read_bytes())
    key.update(reply.encode("utf-8"))
    cache=ROOT/"runs/.gesture-conditions"/key.hexdigest()
    cache.mkdir(exist_ok=True,parents=True)
    starts=[0.]
    while duration-starts[-1]>19:
        starts.append(starts[-1]+17.)
    jobs=[dict(voice=str(Path(voice).resolve()),reply=reply,interval=[start,min(start+19.,duration)],
               output=str(cache/f"condition-{i}.npz")) for i,start in enumerate(starts)]
    return jobs,dict(speech_seconds=round(duration,3),spoken_words=len(reply.split()))


def word_times(reply,voice,seconds=None):
    jobs,_=prepare_requests(reply,voice)
    fill_conditions(jobs)
    with np.load(jobs[0]["output"],allow_pickle=False) as data:
        aligned=json.loads(str(data["word_json"]))
        timing=str(data["timing"])
    return [(w["start"],w["end"],w["text"]) for w in aligned],timing


def fill_conditions(jobs,extractor=None):
    if not any(not Path(job["output"]).exists() for job in jobs):
        return
    # The raw encoders occupy substantial RAM. Share a single helper across
    # concurrent UI/MQTT processes and recheck the cache after taking the lock.
    with FileLock(str(ROOT/"runs/.gesture-conditions/encoder.lock")):
        _fill_missing(jobs,extractor)


def _fill_missing(jobs,extractor=None):
    missing=list({job["output"]:job for job in jobs if not Path(job["output"]).exists()}.values())
    if not missing:
        return
    parent=Path(missing[0]["output"]).parent
    with TemporaryDirectory(dir=parent) as work:
        temp=[{**j,"output":str(Path(work)/f"condition-{i}.npz")} for i,j in enumerate(missing)]
        if extractor:
            extractor(temp)
        else:
            default=ROOT/".gesture-env"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
            executable=Path(os.environ.get("INSTRUCTOR_GESTURE_PYTHON",default))
            if not executable.exists():
                raise RuntimeError("Install the speech encoder environment with python setup_gestures.py.")
            manifest=Path(work)/"requests.json"
            manifest.write_text(json.dumps(temp),encoding="utf-8")
            env={**os.environ,"HF_HUB_OFFLINE":"1","HF_HUB_DISABLE_PROGRESS_BARS":"1",
                 "TOKENIZERS_PARALLELISM":"false","PYTHONUTF8":"1"}
            script=Path(__file__).with_name("gesture_features.py")
            run=subprocess.run([str(executable),str(script),str(manifest)],capture_output=True,text=True,
                               encoding="utf-8",errors="replace",env=env)
            if run.returncode:
                raise RuntimeError("Speech feature extraction failed. "+run.stderr[-1600:])
        for job,dest in zip(temp,missing):
            Path(job["output"]).replace(dest["output"])


class GesturePrior:
    def __init__(self,device='cpu'):
        self.device=torch.device(device)
        from importlib import import_module
        src=BASE/"source/src"
        if not src.is_dir() or not (BASE/"weights/best.pt").is_file():
            raise RuntimeError("Run python setup_gestures.py to download the full-body motion model.")
        if str(src) not in sys.path:
            sys.path.insert(0,str(src))
        loader=import_module("echo_g.inference").load_model_and_config
        self.sample_flow=import_module("echo_g.flow").sample_euler
        self.rot6=import_module("echo_g.evaluation.rotation").rotation_6d_to_matrix
        self.net,cfg,self.mean,self.std,_=loader(BASE/"weights/best.pt",
            BASE/"source/configs/sgdit_audio_text.yaml",self.device)
        self.mean=torch.as_tensor(self.mean,device=self.device)
        self.std=torch.as_tensor(self.std,device=self.device)
        self.steps=cfg.sampling.integration_steps
        self.guidance=cfg.sampling.guidance_scale

    @torch.inference_mode()
    def sample(self,data,seed):
        audio=torch.as_tensor(data["audio"],dtype=torch.float32)[None]
        text=torch.as_tensor(data["text"],dtype=torch.float32)[None]
        spans=torch.as_tensor(data["spans"],dtype=torch.float32)
        frames=audio.size(1)
        batch={"audio":audio,"text":text,"motion_mask":torch.ones((1,frames),dtype=torch.bool),
               "text_padding_mask":torch.zeros((1,text.size(1)),dtype=torch.bool),
               "time_distance":(torch.arange(frames)[:,None]/30-spans.mean(-1)[None,:])[None]}
        batch={key:value.to(self.device) for key,value in batch.items()}
        generator=torch.Generator().manual_seed(seed)
        noise=torch.randn((1,frames,39),generator=generator).to(self.device)
        out=self.sample_flow(self.net,batch,self.steps,self.guidance,noise)[0]*self.std+self.mean
        if not torch.isfinite(out).all():
            raise ValueError("Motion model produced nonfinite references.")
        rotation=Rotation.from_matrix(self.rot6(out[:,:6]).cpu().numpy()).as_quat()
        return out[:,10:39].cpu().numpy(),rotation[:,[3,0,1,2]]

    def reference(self,reply,voice,seed,extractor=None):
        jobs,details=prepare_requests(reply,voice)
        started=time.monotonic()
        details["conditions_cached"]=all(Path(job["output"]).is_file() for job in jobs)
        fill_conditions(jobs,extractor)
        details["feature_s"]=time.monotonic()-started
        started=time.monotonic()
        poses=rotations=None
        for i,job in enumerate(jobs):
            with np.load(job["output"],allow_pickle=False) as d:
                details["word_timing"]=str(d["timing"])
                joints,quat=self.sample(d,seed+i)
            if poses is None:
                poses,rotations=joints,quat
                continue
            start=round(job["interval"][0]*30)
            overlap=min(len(poses)-start,len(joints))
            mix=np.linspace(0,1,overlap)[:,None]
            poses=np.vstack((poses[:start],(1-mix)*poses[start:start+overlap]+mix*joints[:overlap],joints[overlap:]))
            q1,q2=rotations[start:start+overlap],quat[:overlap]
            q2=np.where((q1*q2).sum(1,keepdims=True)<0,-q2,q2)
            blended=(1-mix)*q1+mix*q2
            blended/=np.linalg.norm(blended,axis=1,keepdims=True)
            rotations=np.vstack((rotations[:start],blended,quat[overlap:]))
        details["motion_s"]=time.monotonic()-started
        return poses,rotations,details
