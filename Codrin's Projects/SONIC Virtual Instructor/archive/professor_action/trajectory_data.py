"""Prepare aligned 50 Hz G1 joint trajectories from BEAT2 captures and Kimodo qpos."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np


HZ = 50
PACKET = 4
SEMANTIC = 394
PROMPT = 384
KIMODO_TEST = frozenset(("lean", "trace"))
KIMODO_DEV = frozenset(("count", "shrug", "weight_shift"))
SALT = "continuous-trajectory-v1"
_WORKER = None


def _key(text):
    return hashlib.sha256((SALT + ":" + text).encode()).hexdigest()


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_text(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _feature_activity(features):
    return (features[:,392]>=.5)|(features[:,384]>=.02)


def _features(features):
    x=np.asarray(features,dtype="f4")
    if x.ndim!=2 or x.shape[1]!=SEMANTIC or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"Expected finite 12.5 Hz feature rows with {SEMANTIC} components")
    return np.repeat(x,PACKET,axis=0)


def resample(q, quaternion, fps, translation):
    from scipy.spatial.transform import Rotation
    from reference_track import to_control_rate

    q=np.asarray(q,dtype="f8")
    quaternion=np.asarray(quaternion,dtype="f8")
    translation=np.asarray(translation,dtype="f8")
    if (q.shape!=(len(q),29) or quaternion.shape!=(len(q),4) or translation.shape!=(len(q),3)
            or len(q)<2 or not 0<fps<=240 or not all(np.isfinite(v).all() for v in (q,quaternion,translation))):
        raise ValueError("Expected finite G1 joints, wxyz attitude and translation at the source rate")
    joints,mats=to_control_rate(q,quaternion,float(fps))
    quat=Rotation.from_matrix(mats).as_quat()[:,[3,0,1,2]]
    # A quaternion sign flip encodes no rotation but makes continuous target interpolation invalid.
    flips=np.where(np.sum(quat[1:]*quat[:-1],axis=1)<0,-1,1)
    quat[1:]*=np.cumprod(flips)[:,None]
    first=Rotation.from_quat(quaternion[0,[1,2,3,0]]).as_matrix()
    correction=Rotation.from_euler("z",-np.arctan2(first[1,0],first[0,0])).as_matrix()
    times=np.arange(len(joints))/HZ
    source=np.arange(len(q))/fps
    xyz=np.stack([np.interp(times,source,col) for col in translation.T],axis=1)
    xyz[:,:2]-=xyz[0,:2]
    return joints.astype("f4"),quat.astype("f4"),(xyz@correction.T).astype("f4")


def setup(scene):
    global _WORKER
    import mujoco
    from whole_body import WholeBodyRetarget

    robot=mujoco.MjModel.from_xml_path(str(scene))
    data=mujoco.MjData(robot)
    feet=[]
    for side in ("left","right"):
        body=robot.body(side+"_ankle_roll_link").id
        feet.append(body)
    _WORKER=mujoco,robot,data,WholeBodyRetarget(robot),feet


def inferred_support(joints,root,xyz):
    from scipy.ndimage import gaussian_filter1d

    mujoco,robot,data,_,feet=_WORKER
    points=[]
    for q,r,p in zip(joints,root,xyz,strict=True):
        data.qpos[:]=np.concatenate((p,r,q))
        mujoco.mj_kinematics(robot,data)
        points.append(data.xpos[feet].copy())
    p=np.asarray(points)
    speed=np.linalg.norm(np.gradient(p,1/HZ,axis=0),axis=-1)
    floor=np.quantile(p[:,:,2],.12)
    height=np.maximum(p[:,:,2]-floor,0.)
    low=np.clip((.085-height)/.055,0,1)
    slow=np.clip((.25-speed)/.17,0,1)
    support=gaussian_filter1d(low*slow,.85,axis=0,mode="nearest")
    return support.astype("f4")


def _support(values,source_hz,n):
    contact=np.asarray(values,dtype="f4") if values is not None else None
    if contact is None or contact.ndim!=2 or contact.shape[1] not in (2,4) or len(contact)<2:
        return None
    if not np.isfinite(contact).all() or contact.min()<0 or contact.max()>1:
        return None
    if contact.shape[1]==4:
        contact=(contact[:,:2]+contact[:,2:])/2
    # Contact is piecewise constant, and the output excludes any guessed tail past its original frame.
    sampled=np.minimum(np.floor(np.arange(n)*source_hz/HZ).astype(int),len(contact)-1)
    return contact[sampled]


def _wave_activity(path,n):
    if path is None or not path.is_file():
        return None
    import soundfile as sf
    from head_display.speech_activity import samples_mask

    audio,rate=sf.read(path,dtype="float32")
    if audio.ndim>1:
        audio=audio.mean(1)
    activity=samples_mask(audio,rate)
    if abs(len(activity)-n)>2*PACKET:
        return None
    return np.pad(activity,(0,max(0,n-len(activity))),constant_values=False)[:n]


def _ending(active,joints,root):
    # A recorded final pause only qualifies once both limb and root speed are already low.
    joint_speed=np.sqrt(np.mean(np.gradient(joints,1/HZ,axis=0)**2,axis=1))
    angle=np.r_[0.,2*np.arccos(np.clip(np.abs(np.sum(root[1:]*root[:-1],axis=1)),0,1))*HZ]
    stable=(~active)&(joint_speed<.15)&(angle<.20)
    stops=np.flatnonzero(~stable)
    first=int(stops[-1]+1) if len(stops) else 0
    result=np.zeros(len(joints),dtype=bool)
    if active[:first].any() and len(stable)-first>=25:
        result[first:]=True
    return result


def _common(joints,root,xyz,feature,prompt,support,active,event,source):
    values=dict(joints=joints,root_wxyz=root,root_xyz=xyz,features=feature.astype("f2"),
                prompt=np.asarray(prompt,dtype="f4"),active=np.asarray(active,bool),
                support=support.astype("f2"),event=np.asarray(event,dtype="f2"))
    values["ending"]=_ending(values["active"],joints,root)
    n=len(joints)
    shapes=dict(joints=(n,29),root_wxyz=(n,4),root_xyz=(n,3),features=(n,SEMANTIC),prompt=(PROMPT,),
                active=(n,),support=(n,2),event=(n,1),ending=(n,))
    for name,shape in shapes.items():
        if values[name].shape!=shape or not np.isfinite(values[name]).all():
            raise ValueError(f"{source['id']} invalid {name}: {values[name].shape}, expected {shape}")
    for name in ("source","family","speaker","split"):
        values[name]=np.asarray(source[name])
    return values


def beat_capture(row):
    from whole_body import BASIS

    case=Path(row["pose"])
    with np.load(case,allow_pickle=False) as raw:
        fps=float(raw["mocap_frame_rate"])
        if fps!=30:
            raise ValueError(f"{case.name} expected 30 Hz capture, got {fps}")
        poses=raw["poses"].reshape(-1,55,3)
        translation=raw["trans"]
        contacts=raw["contact"] if "contact" in raw else None
    data=dict(poses=poses,translation=translation)
    if contacts is not None and contacts.shape==(len(poses),4):
        data["contact"]=contacts
    joints,root,_,quality=_WORKER[3](data)
    xyz=.75*((translation-translation[0])@BASIS.T)
    xyz[:,2]+=.789
    joints,root,xyz=resample(joints,root,fps,xyz)
    with np.load(row["aligned"],allow_pickle=False) as packed:
        assert str(packed["speaker"])==row["speaker"], f"Speaker drift for {row['id']}"
        assert (str(packed["split"])=="train")==(row["split"]!="test"), f"BEAT2 split mismatch for {row['id']}"
        coarse=packed["features"]
    feature=_features(coarse)
    if abs(len(feature)-len(joints))>2*PACKET:
        raise ValueError(f"Audio/mocap clocks differ for {row['id']}: {len(feature)} vs {len(joints)}")
    n=min(len(feature),len(joints))
    active=_wave_activity(Path(row["audio"]),len(feature)) if row["audio"] else None
    if active is None:
        active=np.repeat(_feature_activity(coarse),PACKET)
        activity="BEAT2 cached acoustic/VAD"
    else:
        activity="BEAT2 captured WAV/runtime PCM detector"
    support=_support(contacts,fps,n)
    contact_basis="captured foot-contact annotations"
    if support is None:
        support=inferred_support(joints[:n],root[:n],xyz[:n])
        contact_basis="retargeted low/slow feet FK estimate; absolute pelvis height approximate"
    result=_common(joints[:n],root[:n],xyz[:n],feature[:n],np.zeros(PROMPT,"f4"),support,
                   active[:n],np.zeros((n,1),"f4"),row)
    return result,dict(source_hz=fps,active=activity,support=contact_basis,
                       event="missing; zero-filled",ending="low-motion terminal recorded quiet, proxy",retarget=quality,motion_sha256=_digest(case),
                       align_sha256=_digest(Path(row["aligned"])))


def teacher_capture(row):
    case=Path(row["pose"])
    with np.load(case,allow_pickle=False) as motion:
        qpos=motion["qpos"]
        fps=float(motion["fps"])
        contacts=motion["contact"] if "contact" in motion else None
    if qpos.ndim!=2 or qpos.shape[1]!=36:
        raise ValueError(f"{case.name} has no direct 36-axis G1 qpos")
    joints,root,xyz=resample(qpos[:,7:],qpos[:,3:7],fps,qpos[:,:3])
    with np.load(row["aligned"],allow_pickle=False) as paired:
        coarse=paired["features"]
        prompt=paired["prompt"]
        start=int(paired["motion_start"])*PACKET
        stop=int(paired["motion_end"])*PACKET if "motion_end" in paired else start+len(joints)
        audio_start=int(paired["audio_start"])*PACKET if "audio_start" in paired else 0
    feature=_features(coarse)
    n=len(feature)
    if abs((stop-start)-len(joints))>2*PACKET or not 0<=start<stop<=n+2*PACKET:
        raise ValueError(f"{case.name} speaking alignment mismatches raw Kimodo duration")
    stop=min(n,start+len(joints),stop)
    timeline=np.arange(n)
    motion_index=np.clip(timeline-start,0,max(0,stop-start-1))
    support=_support(contacts,fps,len(joints))
    contact_basis="teacher foot-contact labels"
    if support is None:
        support=inferred_support(joints,root,xyz)
        contact_basis="teacher qpos low/slow feet FK estimate"
    activity=np.repeat(_feature_activity(coarse),PACKET)
    audio_used="paired generated-speech acoustic/VAD"
    if row["audio"]:
        clip=_wave_activity(Path(row["audio"]),n-audio_start)
        if clip is not None:
            activity[:audio_start]=False
            activity[audio_start:]=clip
            audio_used="paired generated-speech WAV/runtime PCM detector"
    event=np.zeros((n,1),"f4")
    event[start:min(stop,start+PACKET),0]=1
    result=_common(joints[motion_index],root[motion_index],xyz[motion_index],feature,prompt,support[motion_index],
                   activity,event,row)
    result.update(command_start=np.asarray(start),command_stop=np.asarray(stop))
    return result,dict(source_hz=fps,active=audio_used,support=contact_basis,
                       event="weak paired alignment's first motion packet; not measured semantic contact",
                       time_shift_frames=start,audio_id=row["audio_id"],
                       ending="low-motion terminal TTS quiet, proxy",motion_sha256=_digest(case),
                       align_sha256=_digest(Path(row["aligned"])))


def produce(row):
    fn=beat_capture if row["source"]=="BEAT2" else teacher_capture
    arrays,quality=fn(row)
    output=Path(row["output"])
    temporary=output.with_suffix(".part.npz")
    np.savez_compressed(temporary,**arrays)
    temporary.replace(output)
    clean={k:v for k,v in row.items() if k not in ("output","pose","aligned","audio")}
    return dict(**clean,file=output.name,frames=len(arrays["joints"]),provenance=quality)


def read_sources(args):
    beat_manifest=_read_text(args.beat/"manifest.json")
    beat_ids={row["id"] for row in beat_manifest}
    if len(beat_ids)!=len(beat_manifest):
        raise ValueError("BEAT2 has duplicate capture IDs")
    fit={str(row["speaker"]) for row in beat_manifest if row["split"]=="train"}
    test={str(row["speaker"]) for row in beat_manifest if row["split"]!="train"}
    if fit & test:
        raise ValueError("BEAT2 official speaker split overlaps")
    dev=set(sorted(fit,key=_key)[:max(1,round(.18*len(fit)))])
    rows=[]
    for entry in beat_manifest:
        ident=entry["id"]
        speaker=str(entry["speaker"])
        split="test" if speaker in test else "development" if speaker in dev else "train"
        wave=args.beat/"audio"/(ident+".wav")
        rows.append(dict(id="beat2-"+ident,source="BEAT2",speaker=speaker,split=split,
                         family="",pose=str(args.beat/"pose"/(ident+".npz")),
                         aligned=str(args.source/"beat50"/(ident+".npz")),audio=str(wave) if wave.is_file() else ""))
    audio_to_split=defaultdict(set)
    provenance=defaultdict(set)
    for src in sorted((args.source/"kimodo-speech").glob("*-speaking.npz")):
        ident=src.name.removesuffix("-speaking.npz")
        raw=args.source/"kimodo"/(ident+".npz")
        with np.load(raw,allow_pickle=False) as take:
            meta=json.loads(str(take["meta"]))
        families=tuple(meta["families"])
        split="test" if KIMODO_TEST.intersection(families) else (
            "development" if KIMODO_DEV.intersection(families) else "train")
        with np.load(src,allow_pickle=False) as paired:
            paired_source=Path(str(paired["source"])).stem
            if paired_source!=ident:
                raise ValueError(f"Kimodo filename/source manifest mismatch: {src.name}")
            audio=str(paired["audio_id"])
        audio_to_split[audio].add(split)
        teacher_parent=(meta["model"],meta["id"],meta["seed"])
        provenance[teacher_parent].add(split)
        wave=args.speech_wavs/(audio+".wav") if args.speech_wavs else None
        rows.append(dict(id="kimodo-"+ident,source="Kimodo",speaker="",split=split,family="+".join(families),
                         pose=str(raw),aligned=str(src),audio=str(wave) if wave and wave.is_file() else "",
                         audio_id=audio,teacher_parent=list(teacher_parent),teacher_sample=meta["sample"]))
    if any(len(group)!=1 for group in (*audio_to_split.values(),*provenance.values())):
        raise ValueError("Kimodo teacher parents or paired audio crosses a held-out boundary")
    for src,cap in (("BEAT2",args.max_beat_train),("Kimodo",args.max_kimodo_train)):
        fit_rows=sorted((r for r in rows if r["source"]==src and r["split"]=="train"),key=lambda r:_key(r["id"]))
        retained={r["id"] for r in fit_rows[:cap]} if cap else {r["id"] for r in fit_rows}
        rows=[r for r in rows if r["source"]!=src or r["split"]!="train" or r["id"] in retained]
    coverage=Counter((row["split"],row["source"]) for row in rows)
    if len(coverage)!=6:
        raise ValueError(f"Both source domains must cover train, development and test: {coverage}")
    for row in rows:
        row["output"]=str(args.out/(row["id"]+".npz"))
        for field in ("pose","aligned"):
            if not Path(row[field]).is_file():
                raise FileNotFoundError(f"{row['id']}: {row[field]}")
    return rows,dict(beat_test_speakers=sorted(test),beat_development_speakers=sorted(dev),
                     kimodo_test_families=sorted(KIMODO_TEST),kimodo_development_families=sorted(KIMODO_DEV),
                     counts={f"{split}/{src}":n for (split,src),n in sorted(coverage.items())},salt=SALT)


def run(args):
    rows,split=read_sources(args)
    args.out.mkdir(parents=True,exist_ok=False)
    protocol=dict(**split,hz=HZ,feature_source_hz=12.5,
                  feature_resampling="hold packet until next packet; no new audio interpolation",
                  root_xyz="Kimodo source G1 translation relative to horizontal start; BEAT2 scaled human displacement with nominal pelvis height",
                  source_beat_manifest_sha256=_digest(args.beat/"manifest.json"),
                  selected=[{k:v for k,v in row.items() if k not in ("output","pose","aligned","audio")} for row in rows])
    (args.out/"protocol.json").write_text(json.dumps(protocol,indent=2))
    print(split,flush=True)
    with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(args.scene,)) as executor:
        records=[]
        for i,item in enumerate(executor.map(produce,rows,chunksize=1),1):
            records.append(item)
            if i%20==0:
                print(f"Prepared {i}/{len(rows)} direct trajectories",flush=True)
    (args.out/"manifest.json").write_text(json.dumps(dict(protocol=protocol,clips=records),indent=2))
    print("Prepared",len(records),"direct trajectories",flush=True)


def complete_endings(args):
    manifest_path=args.out/"manifest.json"
    manifest=_read_text(manifest_path)
    by_group=Counter()
    for clip in manifest["clips"]:
        path=args.out/clip["file"]
        with np.load(path,allow_pickle=False) as source:
            data=dict(source)
        ending=_ending(data["active"],data["joints"],data["root_wxyz"])
        if "ending" in data and not np.array_equal(data["ending"],ending):
            raise ValueError(f"{clip['id']}: existing ending differs")
        if "ending" not in data:
            data["ending"]=ending
            temporary=path.with_suffix(".endings.npz")
            np.savez_compressed(temporary,**data)
            temporary.replace(path)
        clip["ending_frames"]=int(ending.sum())
        if ending.any():
            by_group[f"{clip['split']}/{clip['source']}"]+=1
    manifest["clips_with_endings"]=dict(by_group)
    temporary=manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest,indent=2))
    temporary.replace(manifest_path)
    print("Verified terminal labels in every clip",dict(by_group),flush=True)


def spot_check(args):
    import mujoco
    from scipy.spatial.transform import Rotation
    from reference_track import track_reference
    from sonic import session

    manifest=_read_text(args.out/"manifest.json")
    checks=[]
    robot=mujoco.MjModel.from_xml_path(str(args.scene))
    encoder=session("model_encoder")
    decoder=session("model_decoder")
    for source in ("BEAT2","Kimodo"):
        choices=sorted((r for r in manifest["clips"] if r["source"]==source and r["split"]=="test"),
                       key=lambda r:_key("oracle:"+r["id"]))
        for row in choices[:args.oracle_per_source]:
            with np.load(args.out/row["file"],allow_pickle=False) as track:
                start=int(track["command_start"]) if "command_start" in track else len(track["joints"])//3
                q=track["joints"][start:start+250]
                rot=Rotation.from_quat(track["root_wxyz"][start:start+250][:,[1,2,3,0]]).as_matrix()
            _,sim=track_reference(q,rot,robot,encoder,decoder)
            error=np.abs(sim[:len(q),7:]-q)
            checks.append(dict(id=row["id"],frames=len(q),source=source,pelvis_min_m=float(sim[:,2].min()),
                               interior_joint_mae_rad=float(error.mean()),replay_fell=bool(sim[:,2].min()<.48)))
    print(json.dumps(checks,indent=2),flush=True)
    (args.out/"source-oracle.json").write_text(json.dumps(checks,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--beat",type=Path)
    p.add_argument("--speech-wavs",type=Path)
    p.add_argument("--scene",type=Path,default=Path("assets/robot/scene.xml"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--max-beat-train",type=int,default=0)
    p.add_argument("--max-kimodo-train",type=int,default=0)
    p.add_argument("--oracle-per-source",type=int,default=0)
    p.add_argument("--complete-endings",action="store_true")
    args=p.parse_args()
    if args.complete_endings:
        complete_endings(args)
    elif args.oracle_per_source:
        spot_check(args)
    else:
        if args.source is None or args.beat is None:
            p.error("Preparation requires --source and --beat")
        run(args)

