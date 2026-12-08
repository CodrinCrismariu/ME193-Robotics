"""Private Kimodo inference bridge and 50 Hz SONIC simulator."""
from argparse import ArgumentParser
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import base64
import binascii
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import threading
import time
from uuid import uuid4

import mujoco
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from professor_action.bow_recovery import WRIST_LIMIT, recovery_keys, relaxed_bow_requested, shorten_recovery
from motion.reference_track import to_control_rate
from motion.sonic import ASSETS,FPS,G1Simulation,REST,body_metrics,session
from motion.sonic_reference import JOINT_ORDER, reference_inputs


class Spool:
    def __init__(self, command, directory):
        self.command = list(command)
        self.directory = str(directory)

    def remote(self, command, payload=None, *, timeout=20):
        return subprocess.check_output([*self.command,command],input=payload,stderr=subprocess.PIPE,timeout=timeout)

    @staticmethod
    def bundle_command(there):
        return (f'cd {there} || exit 20; set -- receipt.json; '
                'for artifact in sample-*.npz; do '
                'if test -f "$artifact"; then set -- "$@" "$artifact"; fi; done; '
                'tar -cf - "$@"')

    def generate(self, texts, seconds, start, final, *, samples=1, timeout=150, job_id=None, constraints=(), keyframes=()):
        ident = job_id or uuid4().hex
        if not re.fullmatch("[a-f0-9]{32}",ident):
            raise ValueError("Invalid inference identifier")
        req = dict(id=ident,texts=texts,seconds=seconds,seed=int(ident[:8],16),samples=samples,steps=30,
                   start_qpos=start.tolist(),constraints=list(constraints))
        if final is not None:
            req["end_qpos"]=final.tolist()
        if keyframes:
            req["key_qpos"]=list(keyframes)
        root = shlex.quote(self.directory)
        begun = time.monotonic()
        there = f"results/{ident}"
        transfer=(f'cd {root} && umask 077 && cat > requests/.{ident}.upload && '
                  f'mv requests/.{ident}.upload requests/{ident}.json || exit 20; '
                  f'deadline=$(($(date +%s)+{int(timeout)})); '
                  f'until test -f {there}/receipt.json; do '
                  'if test "$(date +%s)" -ge "$deadline"; then exit 124; fi; sleep .25; done; '
                  +self.bundle_command(there))
        try:
            data=self.remote(transfer,json.dumps(req).encode(),timeout=timeout+12)
        except subprocess.CalledProcessError as exc:
            if exc.returncode==124:
                raise TimeoutError("Kimodo did not finish the private motion request") from exc
            raise RuntimeError("Private Kimodo transfer failed") from exc
        tracks=[]
        with tarfile.open(fileobj=io.BytesIO(data),mode="r:") as bundle:
            metadata=bundle.getmember("receipt.json")
            if not metadata.isfile() or metadata.size>200_000:
                raise ValueError("Invalid Kimodo receipt")
            info=json.load(bundle.extractfile(metadata))
            if info.get("id")!=ident or info.get("error") or info.get("status")!="ok":
                raise RuntimeError(info.get("error") or "Kimodo generation failed")
            for i in range(samples):
                member=bundle.getmember(f"sample-{i:03d}.npz")
                if not member.isfile() or member.size>2_000_000:
                    raise ValueError("Invalid Kimodo trajectory")
                raw=bundle.extractfile(member).read()
                with np.load(io.BytesIO(raw),allow_pickle=False) as track:
                    qpos,rate=np.asarray(track["qpos"],"f8"),float(track["fps"])
                tracks.append((qpos,rate,hashlib.sha256(raw).hexdigest()))
        return tracks,dict(info,request_turnaround_s=time.monotonic()-begun)


def smooth(t):
    return t**3*(10 + t*(-15+6*t))


def next_policy_tick(deadline):
    deadline += 1 / FPS
    remaining = deadline - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)
    elif remaining < -1 / FPS:
        deadline = time.perf_counter()
    return deadline


@dataclass
class Reference:
    joints: np.ndarray
    rotations: np.ndarray

    def __post_init__(self):
        indices = np.arange(len(self.joints))
        self.rows = reference_inputs(self.joints,self.rotations,indices)
        self.horizon = np.minimum(indices[:,None]+5*np.arange(10),len(indices)-1)

    def token(self,index,measured,encoder,entry=None,tick=0,limits=None,joint_bias=None):
        index = min(index,len(self.joints)-1)
        row = self.rows[index:index+1].copy()
        targets=self.horizon[index]
        attitude=entry.apply(row,self,measured,targets,tick,limits) if entry else measured.T@self.rotations[targets,:,:2]
        if joint_bias is not None:
            ordered = joint_bias[JOINT_ORDER]
            bounds = limits[JOINT_ORDER]
            positions = row[0,4:294].reshape(10,29)
            speeds = row[0,294:584].reshape(10,29)
            following = np.clip(positions + speeds/FPS + ordered,*bounds.T)
            np.clip(positions + ordered,*bounds.T,out=positions)
            speeds[:] = (following - positions)*FPS
        row[0,601:661]=attitude.reshape(60)
        return encoder.run(["encoded_tokens"],{"obs_dict":row})[0][0]


def assemble(qpos,rate,start,limits):
    if (qpos.ndim!=2 or qpos.shape[1]!=36 or not 2<=len(qpos)<=3000 or
            not np.isfinite(qpos).all() or not 10<=rate<=240):
        raise ValueError("Kimodo did not return a finite G1 trajectory")
    joints,rotations = to_control_rate(qpos[:,7:],qpos[:,3:7],rate)
    violation = np.max(np.maximum(limits[:,0]-joints,joints-limits[:,1]))
    if violation>.14:
        raise ValueError("Kimodo exceeded G1 joint limits")
    joints = np.clip(joints,*limits.T)
    root = Rotation.from_quat(start[[4,5,6,3]]).as_matrix()
    yaw = np.arctan2(root[1,0],root[0,0])
    native_yaw=np.arctan2(rotations[0,1,0],rotations[0,0,0])
    rotations = Rotation.from_euler("z",yaw-native_yaw).as_matrix()@rotations
    finishing_yaw=np.arctan2(rotations[-1,1,0],rotations[-1,0,0])
    heading=Rotation.from_euler("z",finishing_yaw)
    lead = smooth(np.arange(31)/30)
    approach = start[7:] + lead[:,None]*(joints[0]-start[7:])
    follow = joints[-1] + lead[:,None]*(REST-joints[-1])
    start_delta = Rotation.from_matrix(root.T@rotations[0]).as_rotvec()
    end_delta = Rotation.from_matrix(rotations[-1].T@heading.as_matrix()).as_rotvec()
    before = root@Rotation.from_rotvec(lead[:,None]*start_delta).as_matrix()
    after = rotations[-1]@Rotation.from_rotvec(lead[:,None]*end_delta).as_matrix()
    return Reference(np.concatenate((approach[:-1],joints,follow[1:],np.repeat(REST[None],30,axis=0))),
                     np.concatenate((before[:-1],rotations,after[1:],np.repeat(heading.as_matrix()[None],30,axis=0))))


def assess(model, poses, text, ticks=None, relaxed_recovery=False, *, first_gesture=False,
           root_translation=True):
    metrics=body_metrics(model,poses)
    local,world=metrics["local"],metrics["points"]
    forward = None
    if root_translation:
        heading=metrics["yaw"][0]
        forward=(poses[:,:2]-poses[0,:2]) @ np.array([np.cos(heading),np.sin(heading)])
    pitch=np.rad2deg(metrics["pitch"]-metrics["pitch"][0])
    wrists=world[:,4:6,2]-world[:,2:4,2]
    joint_step=float(np.rad2deg(np.max(np.abs(np.diff(poses[:,7:],axis=0)))))
    results=dict(min_pelvis_m=float(poses[:,2].min()) if root_translation else None,
                 max_joint_step_deg=joint_step, forward_final_m=float(forward[-1]) if forward is not None else None,
                 torso_pitch_peak_deg=float(max(abs(pitch))),
                 final_torso_delta_deg=float(abs(pitch[-1])),
                 final_torso_pitch_deg=float(np.rad2deg(metrics["pitch"][-1])),
                 left_wrist_above_shoulder_m=float(wrists[:,0].max()),
                 right_wrist_above_shoulder_m=float(wrists[:,1].max()))
    active=np.arange(len(poses))
    if ticks is not None:
        active=active[np.asarray(ticks)>=0]
    if not len(active):
        raise ValueError("There were no active SONIC frames")
    desired=[]
    gesture_peaks=()
    if re.search(r"\bbow\b",text,re.I):
        score=pitch
        if score[active].max() < 15 or abs(results["final_torso_pitch_deg"])>10:
            desired.append("bow depth or return to upright")
    elif re.search(r"\bhigh[ -]?five\b",text,re.I):
        side=int(bool(re.search(r"\bright[ -]?(?:hand|palm|arm)",text,re.I)))
        score=wrists[:,side]
        peak=active[np.argmax(score[active])]
        if score[peak]<.12 or score[peak]-wrists[peak,1-side]<.15:
            desired.append("high-five side or hand height")
        if re.search(r"\b(?:step (?:back|backward)|backward step)\b",text,re.I):
            if forward is None:
                results["backward_after_high_five_m"]=None
                desired.append("backward displacement unavailable from G1 joints and IMU")
            else:
                after=forward[peak:]-forward[peak]
                results["backward_after_high_five_m"]=float(-after.min())
                if results["backward_after_high_five_m"]<.08 or after[-1]>-.05:
                    desired.append("backward step after high-five apex")
    else:
        score=np.linalg.norm(local[:,4:6]-local[0,4:6],axis=(1,2))
        if first_gesture:
            # Repeated sweeps can have nearly equal peaks. Match the first substantial
            # sweep in both the generated reference and the executed movement.
            values=score[active]
            floor=float(values.min())
            amplitude=float(values.max())-floor
            gesture_peaks,_=find_peaks(values,height=floor+.85*amplitude,
                                       prominence=.10*amplitude)
    ix=int(active[gesture_peaks[0] if len(gesture_peaks) else np.argmax(score[active])])
    if relaxed_recovery:
        peak_wrist=wrists[ix:].max(axis=0)
        results["recovery_wrist_peak_above_shoulder_m"]=peak_wrist.tolist()
        if float(peak_wrist.max())>WRIST_LIMIT:
            desired.append("unrequested arm lift during bow recovery")
    if (root_translation and results["min_pelvis_m"]<.54) or joint_step>18:
        desired.append("balance or joint-step limit")
    if not root_translation:
        results["measurement"]="G1 joints and base IMU, without root translation"
    results.update(event_frame=ix,unconfirmed=desired)
    return results


def reference_pose(track, start, length):
    native=np.linspace(0,len(track)-1,length-90)
    real_position=np.column_stack([np.interp(native,np.arange(len(track)),track[:,i]) for i in range(3)])
    real_position[:,:2]+=start[:2]-real_position[0,:2]
    real_position=np.concatenate((np.repeat(start[None,:3],30,axis=0),real_position,
                                  np.repeat(real_position[-1:],60,axis=0)))
    return real_position


class GeometricConstraints:
    """Use the existing learned landmark parser to condition full Kimodo generation."""
    def __init__(self, model, language, geometry):
        from head_display.contact_language import ContactLanguage
        from head_display.spatial_reach import ReachGeometry
        from professor_action.reach_transfer import TransferMetric

        self.language=ContactLanguage(language)
        self.geometry=ReachGeometry(geometry/"robot-geometry.npz")
        self.measure=TransferMetric(model,geometry)

    def keyframes(self, description, start):
        route=self.language.parse(description)
        if not route["slots"] or route["confidence"]["route"]<.80:
            return None,()
        if route["error"] or min(route["confidence"].values())<.70:
            raise ValueError("The hand or body landmark could not be verified")
        goals=route["goals"]["contacts"]
        q,error=self.geometry.solve(start[7:],goals)
        if error>.02:
            raise ValueError("The requested geometric goal is outside the stable reach")
        target=np.r_[start[:7],q].tolist()
        held=bool(re.search(r"\b(?:hold|pause|leave|briefly|keep)\b",description,re.I))
        fractions=(.40,.50,.60) if held else (.5,)
        return (tuple(route["slots"]),held),tuple(dict(fraction=f,qpos=target) for f in fractions)

    def evaluate(self, poses, goal, results):
        from professor_action.reach_transfer import hold

        slots,held=goal
        margin=self.measure.margin(self.measure.points(poses),slots)
        results["contact_goal"]=slots
        results["contact_hold_s"]=hold(margin,FPS)
        results["best_margin_m"]=float(margin.max())
        results["event_frame"]=int(np.argmax(margin))
        if results["contact_hold_s"]<(.28 if held else 1/FPS):
            results["unconfirmed"].append("requested geometric contact or hold")
        return results


class Simulation:
    def __init__(self,spool,archive,language=None,geometry=None,cospeech=None,plant=None,
                 speech_arm_tracking=False,*,preflight=True,mix_speech=False,history_frames=90000):
        if plant is not None and not preflight:
            raise ValueError("Physical motion requires SONIC preflight")
        self.preflight=preflight
        self.mix_speech=mix_speech and cospeech is not None
        self.spool,self.archive = spool,Path(archive)
        self.archive.mkdir(parents=True,exist_ok=True)
        self.model = mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
        self.geometric=GeometricConstraints(self.model,language,geometry) if language and geometry else None
        self.encoder,self.decoder = session("model_encoder"),session("model_decoder")
        self.live = plant if plant is not None else G1Simulation(self.model,self.decoder)
        self.robot=plant is not None
        self.output_arm_required=getattr(self.live,"requires_output_arm",False)
        if self.output_arm_required:
            self.live.bind_decoder(self.decoder,self.model.jnt_range[1:])
        self.cospeech=cospeech
        self.speech_arm_tracking = None
        if speech_arm_tracking:
            from professor_action.hybrid_motion import SpeechArmTracking

            self.speech_arm_tracking = SpeechArmTracking()
        self.speech_tracks={}
        self.speech_current=None
        self.speech_heading=None
        self.streaming_speech=False
        self.segment_clocks={}
        self.retired_speech=deque(maxlen=128)
        self.speech_generation=threading.Lock()
        self.owner=("disconnected" if self.robot else "listening",None)
        self.entry=None
        self.stance_pose=REST.copy()
        self.stance_attitude=np.eye(3)
        if cospeech is not None and hasattr(cospeech,"stance"):
            anchor=cospeech.stance
            self.stance_pose[:12]=anchor[7:19]
            self.stance_attitude=Rotation.from_quat(anchor[[4,5,6,3]]).as_matrix()
        self.stance=Reference(self.stance_pose[None],self.stance_attitude[None])
        self.clock_bias=time.monotonic()-time.perf_counter()
        self.control_tick=0
        self.owners=deque(maxlen=history_frames)
        self.rest = self.encoder.run(["encoded_tokens"],{"obs_dict":
            reference_inputs(REST[None],np.eye(3)[None],[0])})[0][0]
        self.lock = threading.RLock()
        self.generation = threading.Lock()
        self.plans = {}
        self.reset_reports = {}
        self.current = None
        self.segment = None
        self.history = []
        self.rows = deque(maxlen=history_frames)
        self.closed = threading.Event()
        self.worker=threading.Thread(target=self.control,daemon=True)
        self.worker.start()

    def control(self):
        if not self.robot:
            self.run()
            return
        try:
            self.live.open()
            scheduling = nullcontext()
            if self.output_arm_required:
                from professor_action.g1_wire import dds_scheduling
                scheduling = dds_scheduling(control_thread=True)
            with scheduling:
                self.run()
        except Exception as exc:
            if self.output_arm_required:
                reason=f"G1 control loop failed: {exc}"
                self.live.disarm(reason)
                with self.lock:
                    self.stop_output_motion(reason)
            raise
        finally:
            self.live.close()

    def arm_output(self):
        with self.lock:
            if not self.output_arm_required or self.closed.is_set():
                raise RuntimeError("Explicit G1 output arming is unavailable")
            self.live.arm()
            return self.live.status()

    def disarm_output(self, reason="Operator disarmed G1 output"):
        if not self.output_arm_required:
            raise RuntimeError("Explicit G1 output disarming is unavailable")
        self.live.disarm(reason)
        if self.lock.acquire(blocking=False):
            try:
                self.stop_output_motion(reason)
            finally:
                self.lock.release()
        return self.live.status()

    def stop_output_motion(self, reason):
        active=self.plans.get(self.current)
        if active is not None:
            active.update(completed=True,actual_result={"unconfirmed":[reason]})
        if self.speech_current is not None:
            self.retire_speech(self.speech_current)
        self.current=None
        self.entry=None

    def require_motion_output(self):
        if self.robot and not self.live.fresh():
            raise RuntimeError("G1 joint and IMU feedback is unavailable")
        if self.output_arm_required and not self.live.ready():
            raise RuntimeError("G1 motion requires explicit output arm and completed engagement")

    def check(self,reference,start,text,source,goal,relaxed_recovery=False):
        sim = G1Simulation(self.model,self.decoder)
        sim.data.qpos[:] = start
        mujoco.mj_forward(self.model,sim.data)
        poses = [start.copy()]
        for i in range(len(reference.joints)):
            sim.step(reference.token(i,sim.orientation(),self.encoder))
            poses.append(sim.data.qpos.copy())
        q = np.asarray(poses)
        outcomes=assess(self.model,q,text,relaxed_recovery=relaxed_recovery)
        target=self.reference_assessment(reference,start,text,source,goal,relaxed_recovery)
        if goal:
            self.geometric.evaluate(q,goal,outcomes)
        if "balance or joint-step limit" in outcomes["unconfirmed"]:
            raise ValueError("Generated movement failed SONIC balance or joint-step preflight")
        return dict(outcomes,event_s=outcomes["event_frame"]/FPS,generated_target=target)

    def reference_assessment(self,reference,start,text,source,goal,relaxed_recovery=False):
        quaternion=Rotation.from_matrix(reference.rotations).as_quat()[:,[3,0,1,2]]
        goals=np.column_stack((reference_pose(source,start,len(quaternion)),quaternion,reference.joints))
        target=assess(self.model,goals,text,relaxed_recovery=relaxed_recovery,
                      first_gesture=not self.preflight)
        if goal:
            self.geometric.evaluate(goals,goal,target)
        return target

    def prepare(self, body):
        ident,segments,description = body["turn"],body.get("segments"),body["description"]
        check_id(ident)
        if ident in self.reset_reports:
            raise ValueError("This movement belonged to a previous simulator session")
        if not isinstance(description,str) or not 1<=len(description)<=400:
            raise ValueError("Expected a bounded free-text description")
        texts = segments or [description]
        if not isinstance(texts,list) or not 1<=len(texts)<=4 or not all(isinstance(t,str) and 1<=len(t)<=400 for t in texts):
            raise ValueError("Expected one to four ordered motion descriptions")
        durations = [3.4]*len(texts) if len(texts)>1 else [4.0]
        start_request=time.monotonic()
        with self.lock:
            self.require_motion_output()
            start=self.live.data.qpos.copy()
        final=np.r_[start[:7],REST]
        motion_text=description+" "+" ".join(texts)
        if re.search(r"\b(?:turn (?:to (?:the |your )?)?(?:left|right|around)|face (?:left|right))\b",motion_text,re.I):
            final=None
        elif re.search(r"\b(?:step (?:back|backward)|backward step)\b",motion_text,re.I):
            direction=Rotation.from_quat(start[[4,5,6,3]]).as_matrix()[:2,0]
            final[:2]-=.24*direction
        goal,keyframes=self.geometric.keyframes(description,start) if self.geometric and not segments else (None,())
        relaxed=(goal is None and final is not None and getattr(self.spool,"supports_keyframes",True)
                 and relaxed_bow_requested(description,texts))
        if relaxed:
            texts=["Bend forward into a bow",
                   "The robot slowly straightens up with both arms relaxed by its sides."]
            durations=[3.4,3.4]
            keyframes=recovery_keys(final)
        samples=2 if self.preflight else 1
        with self.generation:
            tracks,timing = self.spool.generate(texts,durations,start,final,samples=samples,job_id=ident,keyframes=keyframes)
        choices=[]
        rejected=[]
        for qpos,fps,sha in tracks:
            try:
                trim=None
                if relaxed:
                    qpos,trim=shorten_recovery(self.model,qpos,fps)
                reference = assemble(qpos,fps,start,self.model.jnt_range[1:])
                if self.preflight:
                    score=self.check(reference,start,motion_text,qpos,goal,relaxed_recovery=relaxed)
                else:
                    target=self.reference_assessment(reference,start,motion_text,qpos,goal,relaxed)
                    score=dict(target,event_s=target["event_frame"]/FPS,unconfirmed=[],generated_target=target)
                if trim:
                    score["trimmed_bow_recovery"]=trim
                if self.preflight and relaxed and "unrequested arm lift during bow recovery" in score["generated_target"]["unconfirmed"]:
                    rejected.append("The generated bow still raises its wrists during recovery")
                    continue
                choices.append(((len(score["unconfirmed"]),score["max_joint_step_deg"]),reference,score,sha))
            except ValueError as exc:
                rejected.append(str(exc))
        if not choices:
            raise ValueError("No usable motion trajectory: "+"; ".join(rejected))
        _,reference,score,sha=min(choices,key=lambda row:row[0])
        record = dict(score,selected_qpos_sha256=sha,generated_s=time.monotonic()-start_request,
                      worker=timing,seconds=len(reference.joints)/FPS,rejected=rejected,
                      preflight=self.preflight,candidates=len(tracks))
        from professor_action.hybrid_motion import free_speech_arm
        arm_mask=free_speech_arm(reference.joints) if self.mix_speech else None
        with self.lock:
            if self.output_arm_required:
                self.require_motion_output()
            self.plans[ident]=dict(reference=reference,description=description,offset=0.,armed=False,
                                   position=0.,epoch=None,est_end=None,silent=False,finish=False,
                                   record=record,trajectory_start=start,assessment_text=motion_text,actual=[],goal=goal,
                                   relaxed_recovery=relaxed,arm_mask=arm_mask,
                                   speech_arm_bias=np.zeros(29) if self.mix_speech else None,
                                   speech_blend_frames=0)
        return record

    def prepare_speech(self,turn,wav,words,reply=None,part=None):
        check_id(turn)
        if part is not None and (type(part) is not int or not 0<=part<=4500):
            raise ValueError("Invalid speech part offset")
        if self.cospeech is None:
            return dict(ready=False)
        started=time.monotonic()
        with self.speech_generation:
            with self.lock:
                if self.output_arm_required:
                    self.require_motion_output()
                if turn in self.retired_speech:
                    return dict(ready=False,reason="ended")
            speech=self.cospeech.prepare(wav,words,self.model.jnt_range[1:],self.model,reply=reply)
            model_timing=getattr(self.cospeech,"last_timing",{})
        poses,audible,seconds=speech.joints,speech.audible,speech.seconds
        # Carry short syllabic gaps inside a learned utterance. Longer pauses use the listening transition.
        quiet=np.flatnonzero(~audible)
        runs=np.split(quiet,np.flatnonzero(np.diff(quiet)!=1)+1)
        for gap in runs:
            if len(gap) and len(gap)<=10 and gap[0]>0 and gap[-1]<len(audible)-1:
                audible[gap]=True
        ref=Reference(poses,speech.rotations.copy())
        with self.lock:
            if self.output_arm_required:
                self.require_motion_output()
            if turn in self.retired_speech:
                return dict(ready=False,reason="ended")
            key=turn if part is None else (turn,part)
            if key in self.speech_tracks:
                raise ValueError("Speech part is already prepared")
            self.speech_tracks[key]=dict(audible=audible,seconds=seconds,playing=False,
                                         expires=0.,reference=ref,rotations=speech.rotations,heading=None)
            while len(self.speech_tracks)>32:
                del self.speech_tracks[next(iter(self.speech_tracks))]
        return dict(ready=True,seconds=seconds,frames=len(poses),generation_s=time.monotonic()-started,
                    model_timing=model_timing)

    def speech_reference(self,now,*,align_heading=True):
        key=self.speech_current
        if self.streaming_speech:
            for part,(_,deadline) in list(self.segment_clocks.items()):
                if now>deadline:
                    self.segment_clocks.pop(part)
            eligible=[part for part,(epoch,_) in self.segment_clocks.items() if epoch<=now]
            if not eligible:
                return None
            part=max(eligible)
            key=(key,part)
            epoch,_=self.segment_clocks[part]
            live=self.speech_tracks.get(key)
        else:
            live=self.speech_tracks.get(key)
            if not live or not live["playing"] or now>live["expires"]:
                return None
            epoch=live["epoch"]
        if live is None:
            return None
        offset=now-epoch
        frame=int(offset*FPS)
        reference=live["reference"]
        if offset<0 or frame>=len(reference.joints) or not live["audible"][frame]:
            return None
        if not align_heading:
            return reference,frame,key
        if self.speech_heading is None or self.owner[0]=="kimodo":
            self.speech_heading=self.upright(self.live.orientation())
        if live["heading"] is not self.speech_heading:
            live["heading"]=self.speech_heading
            reference.rotations[:]=self.speech_heading@live["rotations"]
        return reference,frame,key

    def retire_speech(self,turn):
        if turn not in self.retired_speech:
            self.retired_speech.append(turn)
        if self.speech_current==turn:
            self.speech_current=None
            self.streaming_speech=False
            self.segment_clocks.clear()
        for key in list(self.speech_tracks):
            if key==turn or isinstance(key,tuple) and key[0]==turn:
                del self.speech_tracks[key]

    @staticmethod
    def upright(orientation):
        return Rotation.from_euler("z",np.arctan2(orientation[1,0],orientation[0,0])).as_matrix()

    def clock(self):
        # perf_counter also has submillisecond resolution on Windows. Keep the
        # external monotonic clock's epoch for existing capture tooling.
        return time.perf_counter()+self.clock_bias

    def arm(self,turn,start_offset=0.,silent=False,delay=0.,speech=False,streaming=False):
        check_id(turn)
        with self.lock:
            self.require_motion_output()
            plan=self.plans.get(turn)
            if turn in self.retired_speech:
                return False
            if streaming and not speech:
                raise ValueError("Segmented playback requires speech")
            if speech:
                if silent or not streaming and turn not in self.speech_tracks:
                    return False
                if self.speech_current!=turn:
                    self.segment_clocks.clear()
                    self.speech_heading=None
                self.speech_current=turn
                self.streaming_speech=streaming
            if plan is None:
                return bool(speech)
            error=np.max(np.abs(self.live.data.qpos[7:]-plan["trajectory_start"][7:]))
            if error>(.65 if speech else .38):
                raise ValueError("G1 posture changed while Kimodo generated its trajectory")
            plan.update(armed=True,offset=float(start_offset),silent=bool(silent),epoch=self.clock()+delay,
                        playback_epoch=None,position=0.)
            self.current=turn
            return True

    def overlay(self,turn,delay=0.):
        """Start a prepared action now, inside an ongoing (streaming) speech turn.

        The action owns the body while it plays. With mix_speech, a free arm keeps following co-speech.
        When it ends, the existing measured-state join hands the body back to the speech motion.
        """
        check_id(turn)
        if type(delay) not in (float,int) or not np.isfinite(delay) or not 0<=delay<=5:
            raise ValueError("Invalid overlay delay")
        with self.lock:
            self.require_motion_output()
            plan=self.plans.get(turn)
            if plan is None:
                raise ValueError("No prepared action for this turn")
            if plan.get("completed") or plan.get("armed"):
                raise ValueError("This action already played")
            plan.update(armed=True,offset=0.,silent=True,epoch=self.clock()+float(delay),
                        playback_epoch=None,position=0.,finish=False)
            self.current=turn
            self.history.append((self.clock(),"overlay",turn,float(delay)))
            return True

    def audio(self,turn,offset=0.,delay=0.,playing=False,seconds=None,heartbeat=False,part=None):
        check_id(turn)
        if (type(offset) not in (float,int) or not np.isfinite(offset) or not 0<=offset<=90 or
                type(delay) not in (float,int) or not np.isfinite(delay) or not 0<=delay<=2. or
                (seconds is not None and (type(seconds) not in (float,int)
                                          or not np.isfinite(seconds) or not 0<seconds<=90))):
            raise ValueError("Invalid playback clock")
        if part is not None and (type(part) is not int or not 0<=part<=4500):
            raise ValueError("Invalid speech part offset")
        with self.lock:
            plan=self.plans.get(turn)
            now=self.clock()
            if part is not None:
                if self.streaming_speech and self.speech_current==turn:
                    if playing:
                        epoch=now+delay-offset
                        self.segment_clocks[part]=(epoch,now+delay+.46)
                    else:
                        self.segment_clocks.pop(part,None)
                if part:
                    return
            speech=self.speech_tracks.get(turn) if self.speech_current==turn else None
            if speech:
                speech["playing"]=playing
                if playing:
                    speech.update(epoch=now+delay-offset,expires=now+(.46 if heartbeat else speech["seconds"]+delay))
            if plan is None or self.current!=turn or plan["silent"]:
                return
            if playing:
                if plan["playback_epoch"] is None:
                    plan["playback_epoch"]=now+delay-offset
                    self.history.append((now,"voice",turn,offset))
                plan["epoch"]=now+delay-offset
                plan["paused"]=False
                if seconds is not None:
                    plan["est_end"]=now+delay+max(0.,seconds-offset)
            else:
                plan["paused"]=True

    def finish(self,turn):
        check_id(turn)
        with self.lock:
            self.retire_speech(turn)
            plan=self.plans.get(turn)
            if plan is not None and not plan.get("completed"):
                plan["finish"]=True
                plan["epoch"]=self.clock()-plan["position"]

    def cancel(self,turn):
        check_id(turn)
        with self.lock:
            self.retire_speech(turn)
            if self.current==turn:
                plan=self.plans[turn]
                plan.update(completed=True,actual_result={"unconfirmed":["Playback was cancelled"]})
                self.current=None

    def elapsed(self,plan,now):
        if plan["silent"] or plan["finish"]:
            return max(0.,now-plan["epoch"])
        if plan["playback_epoch"] is None:
            return 0.
        if plan.get("paused") and (plan["est_end"] is None or now<plan["est_end"]):
            return plan["position"]
        return max(plan["position"],now-plan["epoch"])

    def run(self):
        from professor_action.hybrid_motion import Entry, JOIN_TICKS

        deadline=time.perf_counter()
        while not self.closed.is_set():
            now=self.clock()
            if self.robot:
                with self.lock:
                    fresh=self.live.poll(now)
                    if not fresh:
                        self.stop_output_motion("G1 feedback expired")
                        self.owner=("disconnected",None)
                    elif self.output_arm_required and not self.live.controlling():
                        output_state=self.live.status()
                        if output_state["state"] in {"idle", "pending"}:
                            self.live.check_standby_frame(self.stance, self.encoder, deadline)
                        if output_state["state"] in {"fault","disarmed","stopped"}:
                            self.stop_output_motion(output_state["fault"] or "G1 output stopped")
                        self.owner=(output_state["state"],None)
                        fresh=False
                if not fresh:
                    deadline=next_policy_tick(deadline)
                    continue
            with self.lock:
                if self.closed.is_set() or (self.output_arm_required and not self.live.controlling()):
                    continue
                started_at=time.perf_counter()
                ident=self.current
                plan=self.plans.get(ident)
                selected=None
                tick=-1
                before=self.live.data.qpos.copy()
                narration=(self.speech_reference(now,align_heading=False) if
                           self.mix_speech and plan is not None and self.speech_current==ident else None)
                if plan is not None:
                    elapsed=self.elapsed(plan,now)
                    plan["position"]=min(elapsed,plan["position"]+.026)
                    stage=plan["position"]-plan["offset"]
                    active=plan["silent"] or plan["finish"] or plan["playback_epoch"] is not None
                    if active and stage>=0.:
                        candidate=int(stage*FPS)
                        reference=plan["reference"]
                        # The final 0.6 seconds are a stationary hold. Live speech can take over its second
                        # half with the measured-state join below (the first half lets the tracker settle, so
                        # the handoff does not start while the joints are still moving fast).
                        length=len(reference.joints) - (15 if narration is not None else 0)
                        if candidate<length:
                            selected=(("kimodo",ident),reference,candidate)
                            tick=candidate
                        else:
                            plan["completed"]=True
                            self.current=None
                if selected is None:
                    speech=self.speech_reference(now)
                    if speech:
                        selected=(("speech",speech[2]),speech[0],speech[1])
                    else:
                        if self.owner[0]!="listening":
                            heading=self.speech_heading
                            if heading is None or self.owner[0]=="kimodo":
                                heading=self.upright(self.live.orientation())
                            if self.owner[0]=="kimodo" and self.speech_current is not None:
                                self.speech_heading=heading
                            self.stance=Reference(self.stance_pose[None],(heading@self.stance_attitude)[None])
                        selected=(("listening",None),self.stance,0)
                owner,reference,frame=selected
                orientation=self.live.orientation()
                hybrid=self.cospeech is not None
                if owner!=self.owner:
                    if hybrid or self.output_arm_required:
                        self.entry=Entry.from_measurement(reference,frame,self.control_tick,before,
                                                          self.live.data.qvel,orientation)
                    self.history.append((now,"owner",owner[0],owner[1]))
                    self.owner=owner
                if self.entry and self.control_tick-self.entry.tick>=JOIN_TICKS:
                    self.entry=None
                arm_bias = None
                if self.mix_speech and owner[0]=="kimodo" and np.any(plan["arm_mask"]):
                    arm_bias=plan["speech_arm_bias"]
                    desired=np.zeros(29)
                    if narration is not None:
                        speech,speech_frame,_=narration
                        delta=speech.joints[speech_frame]-speech.joints[0]
                        desired=.55*plan["arm_mask"]*np.clip(delta,-.45,.45)
                    arm_bias+=.16*(desired-arm_bias)
                    if np.max(np.abs(arm_bias))>.01:
                        plan["speech_blend_frames"]+=1
                if self.speech_arm_tracking is not None:
                    if owner[0] == "speech" and not self.entry:
                        arm_bias = self.speech_arm_tracking.update(reference.joints[frame],before[7:])
                    else:
                        self.speech_arm_tracking.reset()
                if owner[0]=="listening" and not hybrid and not self.output_arm_required:
                    token=self.rest
                else:
                    token=reference.token(frame,orientation,self.encoder,self.entry,self.control_tick,
                                          self.model.jnt_range[1:],joint_bias=arm_bias)
                if self.output_arm_required:
                    if not self.live.step(token,started_at=started_at):
                        continue
                else:
                    self.live.step(token)
                q=self.live.data.qpos.copy()
                self.rows.append((now,ident or self.speech_current or "",tick,q))
                self.owners.append(owner[0])
                self.control_tick+=1
                if plan is not None:
                    if tick>=0:
                        if not plan["actual"]:
                            plan["actual"].append((now,tick,before))
                        plan["actual"].append((now,tick,q))
            deadline=next_policy_tick(deadline)

    def snapshot(self):
        with self.lock:
            rows=list(self.rows)
            event_log=list(self.history)
            owners=list(self.owners)
        if rows:
            clock,turns,ticks,poses=zip(*rows)
            np.savez_compressed(self.archive/"session.npz",clock=clock,turns=turns,ticks=ticks,poses=poses,
                                owners=owners,root_translation_available=not self.robot)
            (self.archive/"events.json").write_text(json.dumps(event_log,indent=2))
        return dict(frames=len(rows))

    def status(self,turn):
        check_id(turn)
        with self.lock:
            if turn in self.reset_reports:
                return dict(complete=True, prepared=True, actual=self.reset_reports[turn])
            plan=self.plans.get(turn)
            complete=bool(plan and plan.get("completed"))
            result=plan.get("actual_result") if plan else None
            if not complete or result is not None or not plan["actual"]:
                return dict(complete=complete,prepared=bool(plan),actual=result)
            # A completed trajectory has no further writers. Score its measured
            # frames on the HTTP caller's thread, outside the motor-loop lock.
            actual=tuple(plan["actual"])
            playback_epoch=plan["playback_epoch"]
            blend_frames=plan["speech_blend_frames"]
        clock,ticks,poses=zip(*actual)
        poses=np.asarray(poses)
        result=assess(self.model,poses,plan["assessment_text"],ticks,
                      relaxed_recovery=plan["relaxed_recovery"],
                      first_gesture=not self.preflight,root_translation=not self.robot)
        if plan["goal"]:
            self.geometric.evaluate(poses,plan["goal"],result)
        if playback_epoch is not None:
            result["event_from_playback_s"]=clock[result["event_frame"]]-playback_epoch
        if self.mix_speech:
            result["speech_blend_s"]=blend_frames/FPS
        with self.lock:
            if plan.get("actual_result") is None:
                plan["actual_result"]=result
            return dict(complete=True,prepared=True,actual=plan["actual_result"])

    def close(self):
        if self.output_arm_required and not self.closed.is_set():
            self.disarm_output("G1 controller closed")
        self.closed.set()
        self.worker.join(4)
        if not self.output_arm_required or not self.worker.is_alive():
            self.snapshot()


def check_id(ident):
    if not isinstance(ident,str) or not re.fullmatch("[a-f0-9]{32}",ident):
        raise ValueError("Invalid turn identifier")


def handler(sim, display_voice=None, *, motion_policy=None, current_sim=None):
    session = current_sim if current_sim is not None else lambda: sim
    if display_voice is not None:
        from head_display.display_server import CLIP_MEDIA

    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,result):
            data=json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            sim = session()
            if self.path=="/health" and sim is None:
                self.reply(200,{"ok":True,"display_voice":display_voice is not None})
            elif self.path=="/health":
                feedback_ready=not sim.robot or sim.live.fresh()
                output={"output":sim.live.status()} if sim.output_arm_required else {}
                self.reply(200,{"ok":True,"cospeech":sim.cospeech is not None,
                                "display_voice":display_voice is not None,
                                "mode":"g1" if sim.robot else "simulation",
                                "feedback_ready":feedback_ready,"speech_segments":True,**output})
            elif sim is not None and self.path.startswith("/status/"):
                try:self.reply(200,sim.status(self.path.removeprefix("/status/")))
                except ValueError as exc:self.reply(400,{"error":str(exc)})
            elif display_voice is not None and (clip:=CLIP_MEDIA.fullmatch(self.path)):
                turn,index,name=clip.groups()
                try:
                    data=(display_voice.clip(turn,int(index))/name).read_bytes()
                except FileNotFoundError:
                    return self.reply(404,{"error":"Display speech clip is unavailable"})
                self.send_response(200)
                self.send_header("Content-Type","audio/wav" if name=="voice.wav" else "application/json")
                self.send_header("Cache-Control","no-store")
                self.send_header("Content-Length",str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.reply(404,{"error":"Unknown endpoint"})

        def do_POST(self):
            sim = session()
            try:
                n=int(self.headers.get("Content-Length","0"))
                limit=12_000_000 if self.path=="/speech" else 8192
                if self.path=="/motion-tokens" and motion_policy is not None:
                    from head_display.remote_tokens import MAX_REQUEST_BYTES
                    limit=MAX_REQUEST_BYTES
                if not 0<n<=limit:
                    raise ValueError("Invalid request length")
                data=json.loads(self.rfile.read(n))
                if self.path=="/voice" and display_voice is not None:
                    result=display_voice.synthesize(**data)
                elif self.path=="/motion-instruction" and display_voice is not None:
                    result=display_voice.motion_instruction(**data)
                elif self.path=="/motion-tokens" and motion_policy is not None:
                    from head_display.remote_tokens import render
                    result=render(motion_policy,data)
                elif sim is None:
                    return self.reply(404,{"error":"Unknown endpoint"})
                elif self.path=="/prepare":
                    result=sim.prepare(data)
                elif self.path=="/speech":
                    if "voice_clip" in data and display_voice is not None:
                        clip=display_voice.clip(data["turn"],data["voice_clip"])
                        record=json.loads((clip/"receipt.json").read_bytes())
                        if data.get("reply")!=record["text"]:
                            raise ValueError("Motion text differs from the displayed voice clip")
                        pcm=(clip/"voice.wav").read_bytes()
                    else:
                        pcm=base64.b64decode(data["pcm"],validate=True)
                    result=sim.prepare_speech(data["turn"],pcm,
                                              data["words"],data.get("reply"),data.get("part"))
                elif self.path=="/arm":
                    result=dict(armed=sim.arm(**data))
                elif self.path=="/overlay":
                    result=dict(armed=sim.overlay(**data))
                elif self.path=="/audio":
                    sim.audio(**data)
                    result=dict(ok=True)
                elif self.path=="/finish":
                    sim.finish(**data)
                    result=dict(ok=True)
                elif self.path=="/cancel":
                    sim.cancel(**data)
                    result=dict(ok=True)
                elif self.path=="/snapshot":
                    result=sim.snapshot()
                else:
                    return self.reply(404,{"error":"Unknown endpoint"})
                self.reply(200,result)
            except (OSError,ValueError,KeyError,TypeError,RuntimeError,OverflowError,TimeoutError,subprocess.SubprocessError,binascii.Error) as exc:
                self.reply(400,{"error":str(exc)})

        def log_message(self,*_):
            pass
    return Handler


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--spool",required=True)
    parser.add_argument("--local-spool",action="store_true")
    parser.add_argument("--jetson",action="store_true")
    parser.add_argument("--feedback-port",type=int,default=5557)
    parser.add_argument("--sonic-port",type=int,default=5556)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--port",type=int,default=18089)
    speech=parser.add_mutually_exclusive_group()
    speech.add_argument("--cospeech",type=Path)
    speech.add_argument("--speech-tracks",type=Path)
    speech.add_argument("--semtalk",action="store_true")
    speech.add_argument("--echo-worker")
    speech.add_argument("--echo-spool")
    speech.add_argument("--echo-tracks",type=Path)
    parser.add_argument("--speech-stance",type=Path)
    parser.add_argument("--display-voice",type=Path,help="Selected professor voice bundle for display-hosted speech")
    parser.add_argument("--speech-arm-style", type=Path)
    parser.add_argument("--speech-arm-tracking",action="store_true",
                        help="Track arm excursions with measured feedback during human co-speech")
    parser.add_argument("--contact-language",type=Path)
    parser.add_argument("--contact-geometry",type=Path)
    parser.add_argument("--ssh-host",default="hpc")
    parser.add_argument("--socket",default="/home/useru/.ssh/sockets/professor-voice")
    args=parser.parse_args()
    prefix=["wsl.exe","-d","Ubuntu-24.04","--exec"] if __import__("os").name=="nt" else []
    command=["sh","-c"] if args.local_spool else [*prefix,"ssh","-T","-S",args.socket,
                                                "-o","BatchMode=yes",args.ssh_host]
    spool=Spool(command,args.spool)
    if bool(args.contact_language)!=bool(args.contact_geometry):
        parser.error("Specify both the contact-language and contact-geometry bundles")
    if (args.speech_arm_tracking or args.speech_arm_style) and not (args.speech_tracks or args.semtalk):
        parser.error("Speech arm options require a human co-speech model")
    from professor_action.hybrid_motion import CoSpeech
    cospeech=CoSpeech(args.cospeech) if args.cospeech else None
    if args.speech_tracks or args.semtalk:
        if args.speech_stance is None:
            parser.error("Human motion requires --speech-stance")
        from professor_action.human_cospeech import HumanCoSpeech
        cospeech=HumanCoSpeech(args.speech_stance,tracks=args.speech_tracks,arm_style=args.speech_arm_style)
    if args.echo_worker or args.echo_tracks or args.echo_spool:
        from professor_action.echo_coordinator import EchoCoSpeech

        echo_spool=Spool(command,args.echo_spool) if args.echo_spool else None
        cospeech=EchoCoSpeech(args.speech_stance,tracks=args.echo_tracks,worker=args.echo_worker,spool=echo_spool)
    plant=None
    if args.jetson:
        from professor_action.jetson_motion_link import JetsonMotionLink
        plant=JetsonMotionLink(args.feedback_port,args.sonic_port)
    sim=Simulation(spool,args.archive,args.contact_language,args.contact_geometry,cospeech=cospeech,plant=plant,
                   speech_arm_tracking=args.speech_arm_tracking)
    display_voice=None
    try:
        if args.display_voice:
            from professor_action.display_voice import DisplayVoice
            display_voice=DisplayVoice(args.display_voice)
        with ThreadingHTTPServer(("127.0.0.1",args.port),handler(sim,display_voice)) as server:
            print(f"Private Kimodo bridge on loopback port {args.port}",flush=True)
            server.serve_forever()
    finally:
        sim.close()
        if display_voice is not None:
            display_voice.close()


if __name__=="__main__":
    main()
