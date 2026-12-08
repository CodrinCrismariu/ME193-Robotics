"""Run full stock Kimodo from a private filesystem request queue."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import os
import re
import signal
import tempfile
from time import monotonic,sleep

import numpy as np


MODEL="nvidia/Kimodo-G1-RP-v1"
FORMAT=1
ID=re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
TYPES={"root2d","fullbody","left-hand","right-hand","left-foot","right-foot","end-effector"}


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path,value):
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf8",dir=path.parent,
                                    prefix="."+path.name+"-",delete=False) as output:
        name=output.name
        json.dump(value,output,indent=2,allow_nan=False)
        output.write("\n")
    os.replace(name,path)


def checked_pose(values,key):
    q=np.asarray(values,dtype=np.float32)
    if q.shape!=(36,) or not np.isfinite(q).all() or not .25<q[2]<1.3:
        raise ValueError(f"{key} requires a finite 36-value G1 sample with physical root height")
    norm=np.linalg.norm(q[3:7])
    if not .98<=norm<=1.02 or np.abs(q[7:]).max()>4.:
        raise ValueError(f"{key} has invalid joint angles or wxyz orientation")
    q[3:7]/=norm
    return q


def pose_frames(spec,num_frames):
    keyframes=[]
    for label,index in (("start_qpos",0),("end_qpos",num_frames-1)):
        if label in spec:
            keyframes.append((index,label,spec[label]))
    supplied=spec.get("key_qpos")
    if supplied is not None:
        entries=supplied if isinstance(supplied,list) else [supplied]
        for item in entries:
            if "effectors" in item:
                continue
            keyframes.append((round(item["fraction"]*(num_frames-1)),"key_qpos",
                              np.asarray(item["qpos"],dtype="f4")))
    keys=sorted(keyframes,key=lambda x:x[0])
    if len({v[0] for v in keys})!=len(keys):
        raise ValueError("Two supplied qpos constraints map to the same native frame")
    return keys


def native_joint_targets(poses,origin,converter,device,fps):
    import torch

    xyz,rot=[],[]
    for target in poses:
        pose=np.array(target,dtype=np.float32)
        pose[:2]-=origin
        # The multigrid root smoother needs at least three coarse samples.
        static=np.repeat(pose[None],12,axis=0)
        canonical=converter.qpos_to_motion_dict(torch.as_tensor(static,device=device),fps)
        xyz.append(canonical["posed_joints"][0])
        rot.append(canonical["global_rot_mats"][0])
    return torch.stack(xyz),torch.stack(rot)


def native_pose_constraints(spec,num_frames,converter,skeleton,device,fps):
    from kimodo.constraints import FullBodyConstraintSet
    import torch

    keys=pose_frames(spec,num_frames)
    origin=spec["start_qpos"][:2].copy() if "start_qpos" in spec else np.zeros(2,"f4")
    if not keys:
        return None,origin
    xyz,rot=native_joint_targets([key[2] for key in keys],origin,converter,device,fps)
    constraint=FullBodyConstraintSet(skeleton,torch.as_tensor([key[0] for key in keys],device=device),xyz,rot)
    return constraint,origin


def native_effector_constraints(spec,num_frames,origin,converter,skeleton,device,fps):
    from kimodo.constraints import EndEffectorConstraintSet
    import torch

    class DeviceEffectorConstraint(EndEffectorConstraintSet):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            # Kimodo's native class initializes these index tensors on CPU.
            # Its crop constructor also needs device-local indices.
            self.pos_indices=self.pos_indices.to(self.frame_indices.device)
            self.rot_indices=self.rot_indices.to(self.frame_indices.device)

    keys=spec.get("key_qpos",[])
    if isinstance(keys,dict):
        keys=[keys]
    grouped={}
    for key in keys:
        if effectors:=key.get("effectors"):
            frame=round(key["fraction"]*(num_frames-1))
            grouped.setdefault(tuple(sorted(effectors)),[]).append((frame,key["qpos"]))
    for effectors,items in grouped.items():
        items.sort(key=lambda item:item[0])
        frames=[item[0] for item in items]
        if any(not 0<frame<num_frames-1 for frame in frames) or len(set(frames))!=len(frames):
            raise ValueError("Wrist keys must map to distinct interior frames")
        xyz,rot=native_joint_targets([item[1] for item in items],origin,converter,device,fps)
        yield DeviceEffectorConstraint(skeleton,torch.as_tensor(frames,device=device),xyz,rot,None,
                                       joint_names=list(effectors))


def read_request(path):
    if not ID.fullmatch(path.stem) or path.is_symlink() or path.stat().st_size>512_000:
        raise ValueError("Invalid request name, symlink or payload size")
    raw=path.read_bytes()
    spec=json.loads(raw)
    fields={"id","texts","seconds","seed","samples","steps","constraints","start_qpos","end_qpos","key_qpos"}
    if not isinstance(spec,dict) or spec.get("id")!=path.stem or set(spec)-fields:
        raise ValueError("Unexpected request fields or ID")
    texts,seconds=spec.get("texts"),spec.get("seconds")
    if not isinstance(texts,list) or not 1<=len(texts)<=8 or any(
            not isinstance(x,str) or not 1<=len(x.strip())<=1200 for x in texts):
        raise ValueError("Expected one to eight nonempty text prompts")
    if (not isinstance(seconds,list) or len(seconds)!=len(texts) or any(
            type(x) not in (int,float) or not 1<=x<=12 for x in seconds) or sum(seconds)>40):
        raise ValueError("Expected 1ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã¢â‚¬Å“12 seconds per prompt and no more than 40 seconds total")
    spec.setdefault("samples",1)
    spec.setdefault("steps",30)
    spec.setdefault("seed",0)
    for key,lo,hi in (("samples",1,4),("steps",8,60),("seed",0,2**32-1)):
        if type(spec[key]) is not int or not lo<=spec[key]<=hi:
            raise ValueError(f"{key} requires an integer in [{lo},{hi}]")
    constraints=spec.setdefault("constraints",[])
    allowed={"type","frame_indices","smooth_root_2d","global_root_heading","local_joints_rot",
             "root_positions","joint_names"}
    if not isinstance(constraints,list) or len(constraints)>24 or any(
            not isinstance(c,dict) or c.get("type") not in TYPES or set(c)-allowed for c in constraints):
        raise ValueError("Expected a list of supported stock Kimodo constraint objects")
    for key in ("start_qpos","end_qpos"):
        if key in spec:
            spec[key]=checked_pose(spec[key],key)
    if "key_qpos" in spec:
        supplied=spec["key_qpos"]
        plural=isinstance(supplied,list)
        items=supplied if plural else [supplied]
        if not 1<=len(items)<=4:
            raise ValueError("key_qpos accepts one to four poses")
        parsed=[]
        for key in items:
            if (not isinstance(key,dict) or not {"fraction","qpos"}<=key.keys()
                    or key.keys()-{"fraction","qpos","effectors"}
                    or type(key["fraction"]) not in (int,float) or not 0<=key["fraction"]<=1
                    or ((plural or "effectors" in key) and not 0<key["fraction"]<1)):
                raise ValueError("key_qpos requires a fraction and pose; multiple or wrist keys must be interior")
            pose=dict(fraction=key["fraction"],qpos=checked_pose(key["qpos"],"key_qpos").tolist())
            if "effectors" in key:
                effectors=key["effectors"]
                if (not isinstance(effectors,list) or not 1<=len(effectors)<=2 or
                        any(x not in ("LeftHand","RightHand") for x in effectors) or len(set(effectors))!=len(effectors)):
                    raise ValueError("Wrist keys require LeftHand, RightHand, or both")
                pose["effectors"]=effectors
            parsed.append(pose)
        spec["key_qpos"]=parsed if plural else parsed[0]
    return spec,hashlib.sha256(raw).hexdigest()


class SafeConstraintCrop:
    """Do not construct a native representation for a segment with no keys."""
    def __init__(self,constraint):
        self.constraint=constraint

    def crop_move(self,start,end):
        if self.constraint is None:
            return self
        ix=self.constraint.frame_indices
        if not ((ix>=start)&(ix<end)).any():
            return SafeConstraintCrop(None)
        return SafeConstraintCrop(self.constraint.crop_move(start,end))

    def update_constraints(self,data,index):
        if self.constraint is not None:
            self.constraint.update_constraints(data,index)


class Kimodo:
    def __init__(self,device,text_device=None):
        import torch
        from kimodo.exports.mujoco import MujocoQposConverter
        from kimodo.model import load_model
        from kimodo.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder

        self.torch=torch
        self.device=device
        text_device=text_device or device
        self.device_label=(torch.cuda.get_device_name(0) if device=="cuda" else "CPU")
        if device=="cuda":
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("Stock Kimodo requires CUDA bfloat16 support")
            if text_device=="cuda" and torch.cuda.get_device_properties(0).total_memory<18*2**30:
                raise RuntimeError("Select CPU text encoding on constrained GPU memory")
        text=LLM2VecEncoder("McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
                            "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
                            dtype="bfloat16",llm_dim=4096,device=text_device)

        @lru_cache(maxsize=128)
        def one(caption):
            result,length=text(caption)
            return result.to(device),int(length)

        class CachedEncoder:
            def __call__(self,texts):
                if isinstance(texts,str):
                    return one(texts)
                items=[one(key) for key in texts]
                return torch.stack([x for x,_ in items]),[n for _,n in items]

        self.model=load_model("Kimodo-G1-RP-v1",device=device,text_encoder=CachedEncoder())
        self.converter=MujocoQposConverter(self.model.skeleton)
        self.fps=float(self.model.fps)

    def conditions(self,spec,num_frames):
        from kimodo.constraints import load_constraints_lst

        torch=self.torch
        supplied=spec["constraints"]
        for constraint in supplied:
            indices=constraint.get("frame_indices")
            if (not isinstance(indices,list) or not indices or len(indices)>300 or
                    any(type(ix) is not int or not 0<=ix<num_frames for ix in indices)):
                raise ValueError("Constraint frame indices must fit the requested native clip")
        conditions=load_constraints_lst(supplied,self.model.skeleton,self.device,torch.float32)
        constraint,origin=native_pose_constraints(spec,num_frames,self.converter,self.model.skeleton,
                                                  self.device,self.fps)
        extra={}
        if constraint is not None:
            conditions.append(constraint)
            if int(constraint.frame_indices[0])==0:
                heading=constraint.global_root_heading[0]
                extra["first_heading_angle"]=torch.atan2(heading[1],heading[0]).expand(spec["samples"]).clone()
        conditions.extend(native_effector_constraints(spec,num_frames,origin,self.converter,
                                                       self.model.skeleton,self.device,self.fps))
        return conditions,extra,origin

    def generate(self,spec):
        from functools import partial
        from tqdm import tqdm

        torch=self.torch
        torch.manual_seed(spec["seed"])
        np.random.seed(spec["seed"])
        frames=[round(s*self.fps) for s in spec["seconds"]]
        with torch.inference_mode():
            constraints,options,origin=self.conditions(spec,sum(frames))
            motion=self.model(spec["texts"],frames,constraint_lst=[SafeConstraintCrop(c) for c in constraints],
                              num_denoising_steps=spec["steps"],num_samples=spec["samples"],
                              multi_prompt=True,num_transition_frames=5,post_processing=False,
                              progress_bar=partial(tqdm,disable=True),return_numpy=True,**options)
            result=np.asarray(self.converter.dict_to_qpos(motion,self.device),dtype="f4")
        if result.ndim==2:
            result=result[None]
        if result.shape!=(spec["samples"],sum(frames),36) or not np.isfinite(result).all():
            raise ValueError(f"Unexpected stock Kimodo qpos shape {result.shape}; requested frames={frames}")
        result[:,:,:2]+=origin
        return result,frames


def endpoint_metrics(take,target):
    q=take[3:7]
    q=q/np.linalg.norm(q)
    angle=2*np.rad2deg(np.arccos(np.clip(abs(float(q@target[3:7])),0,1)))
    return dict(root_error_m=float(np.linalg.norm(take[:3]-target[:3])),
                orientation_error_deg=float(angle),joint_mae_rad=float(np.abs(take[7:]-target[7:]).mean()))


def describe(take,fps,spec):
    velocity=np.diff(take[:,7:],axis=0)*fps
    summary=dict(frames=len(take),seconds=len(take)/fps,pelvis_range_m=[float(take[:,2].min()),float(take[:,2].max())],
                 root_delta_xy_m=(take[-1,:2]-take[0,:2]).tolist(),
                 joint_max_native_step_deg=float(np.rad2deg(np.abs(np.diff(take[:,7:],axis=0))).max()),
                 joint_velocity_p95_rad_s=float(np.quantile(np.abs(velocity),.95)))
    for row,key,target in pose_frames(spec,len(take)):
        error=dict(native_frame=row,**endpoint_metrics(take[row],target))
        if key=="key_qpos" and isinstance(spec.get("key_qpos"),list):
            summary.setdefault(key,[]).append(error)
        else:
            summary[key]=error
    return summary


def publish(worker,path,result_root,job):
    dest=result_root/path.stem
    if dest.exists():
        return
    start=monotonic()
    with tempfile.TemporaryDirectory(dir=result_root,prefix="."+path.stem+"-") as temporary:
        staging=Path(temporary)/"result"
        staging.mkdir()
        request_hash=None
        receipt=dict(format=FORMAT,id=path.stem,job_id=job,model=MODEL)
        try:
            spec,request_hash=read_request(path)
            generated,frames=worker.generate(spec)
            meta={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in spec.items()}
            samples=[]
            for i,take in enumerate(generated):
                file=f"sample-{i:03d}.npz"
                np.savez_compressed(staging/file,qpos=take,fps=worker.fps,
                                    meta=np.asarray(json.dumps(dict(**meta,model=MODEL,sample=i))))
                with (staging/file).open("rb") as stream:
                    sha=hashlib.file_digest(stream,"sha256").hexdigest()
                samples.append(dict(file=file,sha256=sha,**describe(take,worker.fps,spec)))
            receipt.update(status="ok",samples=samples,fps=worker.fps,segment_frames=frames)
        except Exception as error:
            receipt.update(status="error",error=type(error).__name__+": "+str(error))
            if isinstance(error,worker.torch.cuda.OutOfMemoryError):
                worker.torch.cuda.empty_cache()
        receipt.update(elapsed_seconds=monotonic()-start,request_sha256=request_hash,completed_at=utc())
        atomic_json(staging/"receipt.json",receipt)
        os.replace(staging,dest)
    print(path.stem,receipt["status"],round(receipt["elapsed_seconds"],3),
          receipt.get("error",""),flush=True)


def serve(args):
    import fcntl

    os.umask(0o077)
    args.spool.mkdir(parents=True,exist_ok=True,mode=0o700)
    if args.spool.stat().st_mode&0o077:
        raise ValueError("Private spool must have mode 0700")
    queue=args.spool/"requests"
    results=args.spool/"results"
    queue.mkdir(exist_ok=True,mode=0o700)
    results.mkdir(exist_ok=True,mode=0o700)
    if any(p.is_symlink() or p.stat().st_mode&0o077 for p in (queue,results)):
        raise ValueError("Spool directories must be private local directories")
    with (args.spool/".worker-lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        job=os.environ.get("SLURM_JOB_ID","interactive")
        ready=args.spool/"ready.json"
        updates=dict(format=FORMAT,job_id=job,model=MODEL,pid=os.getpid())
        atomic_json(ready,dict(**updates,status="loading",updated_at=utc()))
        shutdown=False

        def stop(*_):
            nonlocal shutdown
            shutdown=True

        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        try:
            worker=Kimodo(args.device,args.text_device)
            updates.update(fps=worker.fps,device=worker.device_label)
            atomic_json(ready,dict(**updates,status="ready",updated_at=utc()))
            print("ready",updates,flush=True)
            last=monotonic()
            handled=0
            while not shutdown and monotonic()-last<args.idle_seconds:
                requests=sorted(queue.glob("*.json"),key=lambda file:(file.stat().st_mtime,file.name))
                live=[file for file in requests if ID.fullmatch(file.stem) and not (results/file.stem).exists()]
                for file in live:
                    if shutdown:
                        break
                    publish(worker,file,results,job)
                    handled+=1
                    last=monotonic()
                    if args.max_requests and handled>=args.max_requests:
                        shutdown=True
                if not live:
                    sleep(args.poll_seconds)
        except Exception as error:
            atomic_json(ready,dict(**updates,status="error",error=str(error),updated_at=utc()))
            raise
        else:
            atomic_json(ready,dict(**updates,status="stopped",updated_at=utc()))



def portable_request(spool,path,ident):
    """Encode qpos-only conditions into stock JSON for an already-warm worker."""
    import torch
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.skeleton.definitions import G1Skeleton34

    if not ident or not ID.fullmatch(ident):
        raise ValueError("Expected a unique portable request ID")
    spec,_=read_request(path)
    fps=30.
    frames=sum(round(length*fps) for length in spec["seconds"])
    skeleton=G1Skeleton34()
    converter=MujocoQposConverter(skeleton)
    with torch.inference_mode():
        condition,origin=native_pose_constraints(spec,frames,converter,skeleton,"cpu",fps)
        if condition is None:
            raise ValueError("No measured pose supplied")
        convert=lambda x: x.detach().cpu().tolist() if hasattr(x,"detach") else x
        stock={key:convert(value) for key,value in condition.get_save_info().items()}
    result={key:value for key,value in spec.items() if key not in ("id","start_qpos","end_qpos","key_qpos")}
    result["id"]=ident
    result["constraints"]=[*result["constraints"],stock]
    out=spool/"requests"/(ident+".json")
    if out.exists():
        raise FileExistsError(str(out))
    atomic_json(out,result)
    print(out,"native frames",stock["frame_indices"],"removed origin",origin.tolist(),flush=True)



def solve_geometry(spool,experiment,path):
    """Author sparse stock keys from measured qpos and the existing geometry solver."""
    import sys
    sys.path.insert(0,str(experiment.resolve()))
    sys.path.append(str(experiment/"kinematics-env/lib/python3.11/site-packages"))
    from head_display.contact_language import build_contacts
    from head_display.spatial_reach import ReachGeometry
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.skeleton.definitions import G1Skeleton34
    import torch

    sources=json.loads(path.read_text())
    measured=json.loads((experiment/"checkpoints/contact-language/contact-language.json").read_text())["geometry"]
    kinematics=ReachGeometry(experiment/"checkpoints/reach-curve/robot-geometry.npz")
    skeleton=G1Skeleton34()
    converter=MujocoQposConverter(skeleton)
    fps=30.
    report={}
    for entry in sources:
        ident,source=entry["id"],entry["source_id"]
        if not ID.fullmatch(ident) or not ID.fullmatch(source):
            raise ValueError("Geometry inputs require spool identifiers")
        original,_=read_request(spool/"requests"/(source+".json"))
        fore=original["start_qpos"]
        target,residual=kinematics.solve(fore[7:],build_contacts(entry["slots"],measured))
        placed=fore.copy()
        placed[7:]=target
        n=sum(round(s*fps) for s in original["seconds"])
        fractions=entry["fractions"]
        if (not fractions or any(not 0<x<1 for x in fractions) or
                len({round(x*(n-1)) for x in fractions})!=len(fractions)):
            raise ValueError("Geometry requires separate interior native keys")
        base,origin=native_pose_constraints(original,n,converter,skeleton,"cpu",fps)
        conditions=[base]
        with torch.inference_mode():
            for fraction in fractions:
                probe={**original,"key_qpos":{"fraction":fraction,"qpos":placed.tolist()}}
                probe.pop("end_qpos",None)
                constraint,_=native_pose_constraints(probe,n,converter,skeleton,"cpu",fps)
                interior=type(constraint)(skeleton,constraint.frame_indices[-1:],
                                          constraint.global_joints_positions[-1:],
                                          constraint.global_joints_rots[-1:])
                conditions.append(interior)
        to_list=lambda x:x.detach().cpu().tolist() if hasattr(x,"detach") else x
        packed=[{k:to_list(v) for k,v in constraint.get_save_info().items()}
                for constraint in conditions]
        payload={k:v for k,v in original.items() if k not in ("id","start_qpos","end_qpos","key_qpos")}
        payload["id"]=ident
        payload["constraints"]=[*payload["constraints"],*packed]
        request=spool/"requests"/(ident+".json")
        if request.exists():
            raise FileExistsError(str(request))
        atomic_json(request,payload)
        report[ident]=dict(slots=entry["slots"],measured_source_id=source,
                           solved_error_m=float(residual),posed_keyframes=[round(x*(n-1)) for x in fractions],
                           measured_root_xy_removed=origin.tolist(),target_qpos=placed.tolist())
        print(ident,"IK residual",round(residual,5),"keyframes",report[ident]["posed_keyframes"],flush=True)
    atomic_json(spool/"geometric-targets.json",report)

def verify(spool, experiment, requests, output, relation_path):
    """Replay explicitly named accepted artifacts using the archived SONIC controller."""
    import sys
    sys.path.insert(0,str(experiment.resolve()))
    import mujoco
    from reference_track import to_control_rate, track_reference
    from sonic import ASSETS, body_metrics, session

    scene=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    marker=mujoco.MjData(scene)
    sides=("left","right")
    torso=scene.body("torso_link").id
    palms=[]
    for side in sides:
        mesh=scene.mesh(side+"_rubber_hand").id
        palms.append(int(np.flatnonzero((scene.geom_type==mujoco.mjtGeom.mjGEOM_MESH)&(scene.geom_dataid==mesh))[0]))
    targets={f"{side}_{name}":scene.body(f"{side}_{link}_link").id for side in sides
             for name,link in (("hip","hip_pitch"),("shoulder","shoulder_pitch"))}
    encoder,decoder=(session(name) for name in ("model_encoder","model_decoder"))
    relations=json.loads(relation_path.read_text()) if relation_path else {}
    if relations:
        from professor_action.reach_transfer import TransferMetric, hold
        contact_metric=TransferMetric(scene,experiment/"checkpoints/reach-curve")

    def measures(poses,fps,seconds):
        metrics=body_metrics(scene,poses)
        sign=np.rad2deg(metrics["pitch"])
        height=metrics["height"]
        local=metrics["local"]
        wrist=local[:,4:6]-local[:,2:4]
        palms_world=[]
        target_positions=[]
        for row in poses:
            marker.qpos[:]=row
            mujoco.mj_kinematics(scene,marker)
            palms_world.append(marker.geom_xpos[palms].copy())
            target_positions.append(marker.xpos[list(targets.values())].copy())
        palms_world=np.asarray(palms_world)
        distance=np.linalg.norm(palms_world[:,:,None]-np.asarray(target_positions)[:,None],axis=3)
        yaw=float(metrics["yaw"][0])
        displacement=(poses[:,:2]-poses[0,:2])@np.array([np.cos(yaw),np.sin(yaw)])
        last_start=min(len(poses)-1,round(sum(seconds[:-1])*fps))
        local_segment=displacement[last_start:]-displacement[last_start]
        details=dict(pelvis_min_m=float(height.min()),pelvis_end_m=float(height[-1]),
                     fell=bool(height.min()<.48),forward_delta_m=float(displacement[-1]),
                     max_backward_excursion_m=float(-min(0,displacement.min())),
                     final_segment_forward_delta_m=float(local_segment[-1]),
                     final_segment_backward_excursion_m=float(-min(0,local_segment.min())),
                     trunk_pitch_range_deg=float(np.ptp(sign)),peak_forward_trunk_pitch_deg=float(sign.max()),
                     final_pitch_delta_deg=float(sign[-1]-sign[0]),
                     max_joint_step_deg=float(np.rad2deg(np.abs(np.diff(poses[:,7:],axis=0))).max()),
                     mean_wrist_speed_m_s=float(np.linalg.norm(np.diff(palms_world,axis=0),axis=2).mean()*fps))
        details["maximum_wrist_forward_m"]={name:float(wrist[:,i,0].max()) for i,name in enumerate(sides)}
        details["maximum_wrist_above_shoulder_m"]={name:float(wrist[:,i,2].max()) for i,name in enumerate(sides)}
        details["minimum_palm_center_distance_m"]={side:{name:float(distance[:,i,j].min())
                                                 for j,name in enumerate(targets)} for i,side in enumerate(sides)}
        return details

    observations={}
    for ident in requests:
        if not ID.fullmatch(ident):
            raise ValueError("Expected spool request IDs")
        path=spool/"results"/ident
        receipt=json.loads((path/"receipt.json").read_text())
        if receipt["status"]!="ok":
            raise ValueError(f"{ident} does not have a completed trajectory")
        observations[ident]=[]
        for record in receipt["samples"]:
            artifact=path/record["file"]
            with artifact.open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=record["sha256"]:
                    raise ValueError(f"{ident} artifact hash changed")
            with np.load(artifact,allow_pickle=False) as data:
                q=data["qpos"].astype("f4")
                fps=float(data["fps"])
                request=json.loads(str(data["meta"]))
            joint,orientation=to_control_rate(q[:,7:],q[:,3:7],fps)
            tokens,result=track_reference(joint,orientation,scene,encoder,decoder)
            native=np.allclose(tokens*16,np.rint(tokens*16),atol=1e-6)
            if not native:
                raise ValueError(f"{ident} SONIC replay emitted non-native references")
            row=dict(file=record["file"],texts=request["texts"],requested_seconds=request["seconds"],
                     generated=measures(q,fps,request["seconds"]),sonic=measures(result,50.,request["seconds"]),
                     robot_joint_mae_rad=float(np.abs(joint-result[:-1,7:]).mean()))
            if ident in relations:
                slots=relations[ident]["slots"]
                row["contact"]={}
                for tag,poses,hz in (("generated",q,fps),("sonic",result,50.)):
                    margin=contact_metric.margin(contact_metric.points(poses),slots)
                    row["contact"][tag]=dict(hold_s=hold(margin,hz),
                                              max_signed_margin_m=float(margin.max()))
                    if slots[-1]=="near":
                        row["contact"][tag]["hold_by_radius_m"]={
                            str(radius):hold(margin+(radius-.10),hz)
                            for radius in (.10,.12,.15,.18,.20,.22)}

            observations[ident].append(row)
            print(ident,record["file"],"SONIC min pelvis",round(row["sonic"]["pelvis_min_m"],3),flush=True)
    collected=dict(scope="Native isolated SONIC replay with standard warm-up; palm-center distance is a proxy for contact",
                   models=MODEL,observations=observations)
    output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(output,collected)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spool",type=Path,required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--text-device",choices=("cuda","cpu"))
    parser.add_argument("--idle-seconds",type=float,default=1800.)
    parser.add_argument("--poll-seconds",type=float,default=.25)
    parser.add_argument("--max-requests",type=int,default=0)
    parser.add_argument("--verify",nargs="+")
    parser.add_argument("--portable-request",type=Path)
    parser.add_argument("--portable-id")
    parser.add_argument("--solve-geometry",type=Path)
    parser.add_argument("--relations",type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--report", type=Path)
    args=parser.parse_args()
    if args.solve_geometry:
        if args.experiment is None:
            parser.error("--solve-geometry also requires --experiment")
        solve_geometry(args.spool,args.experiment,args.solve_geometry)
    elif args.portable_request:
        portable_request(args.spool,args.portable_request,args.portable_id)
    elif args.verify:
        if args.experiment is None or args.report is None:
            parser.error("--verify also requires --experiment and --report")
        verify(args.spool,args.experiment,args.verify,args.report,args.relations)
    else:
        serve(args)

