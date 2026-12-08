"""Audit a G1 rollout against its retained question and professor PCM clocks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import soundfile as sf

from motion.sonic import ASSETS, ROOT

DECAY_S = .48
PCM_ACTIVITY_DBFS = -45.
MIN_INTERNAL_PAUSE_S = .08
TURN_ROOT = ROOT / "runs/professor-action/final-validation"
PHASES = (
    "digital_question", "response_wait", "leading_reply_silence", "intra_phrase_pause",
    "inter_phrase_pause", "unclassified_reply_pause", "speech_tail", "listening_idle", "audible_speech",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return zip(edges[::2],edges[1::2])


def source_file(folder, turn, kind):
    default = "voice.wav" if kind == "voice" else "question.wav"
    path = folder / turn.get(kind + "_path", default)
    expected = turn[kind + "_sha256"]
    if digest(path) != expected:
        raise ValueError(f"WAV differs from timeline receipt: {path}")
    return path


def waveform_activity(path, local_time, tick, duration):
    audio,sample_rate = sf.read(path,always_2d=True)
    if abs(len(audio)/sample_rate-duration) > .021:
        raise ValueError(f"WAV duration differs from timeline: {path}")
    power = np.r_[0.,np.cumsum(np.mean(audio ** 2,axis=1))]
    start = np.clip(np.rint((local_time-tick/2)*sample_rate).astype(int),0,len(audio))
    end = np.clip(np.rint((local_time+tick/2)*sample_rate).astype(int),0,len(audio))
    rms = np.sqrt(np.maximum(0.,(power[end]-power[start])/np.maximum(1,end-start)))
    raw = rms >= 10. ** (PCM_ACTIVITY_DBFS/20.)
    activity = raw.copy()
    for a,b in spans(~raw):
        if a>0 and b<len(raw) and (b-a)*tick < MIN_INTERNAL_PAUSE_S-1.e-8:
            activity[a:b] = True
    return activity, raw


def phrase_spans(folder, turn):
    explicit = turn.get("phrase_spans_s")
    if explicit is not None:
        return [(a,b) for a,b in explicit]
    voice = folder / "voice.json"
    if voice.is_file():
        phrases = read(voice).get("phrases", [])
        if phrases:
            return [(p["source_start_s"],p["source_start_s"]+p["seconds"]) for p in phrases]
    face = folder / "face.json"
    if face.is_file():
        return [(a,b) for _,a,b in read(face).get("phrase_cuts",[])]
    return []


def audio_clock(doc, t, tick, root):
    phase = np.full(len(t),"listening_idle",dtype="U30")
    turn_index = np.full(len(t),-1,int)
    ordinary = np.ones(len(t),bool)
    receipts = []
    for i,turn in enumerate(doc["turns"]):
        folder = root / turn["folder"]
        q_at = turn["question_start_s"]
        q_end = q_at + turn["question_duration_s"]
        reply = turn["response_start_s"]
        duration = turn["response_duration_s"]
        reply_end = reply + duration
        next_turn = doc["turns"][i+1]["question_start_s"] if i+1<len(doc["turns"]) else t[-1]+tick
        if not q_at<=q_end<=reply<=reply_end<=next_turn+.001:
            raise ValueError("Question, reply and listening times overlap or run out of order")
        question = (t>=q_at)&(t<q_end)
        response = np.flatnonzero((t>=reply)&(t<reply_end))
        phase[question] = "digital_question"
        phase[(t>=q_end)&(t<reply)] = "response_wait"
        phase[(t>=reply_end)&(t<next_turn)] = "speech_tail"
        turn_index[(t>=q_at)&(t<next_turn)] = i
        q_audio = None
        if turn["question_duration_s"]:
            q_audio = source_file(folder,turn,"question")
            _,q_activity = waveform_activity(q_audio,t[question]-q_at,tick,turn["question_duration_s"])
        else:
            q_activity = []
        src = source_file(folder,turn,"voice")
        local = t[response] - reply
        active,raw = waveform_activity(src,local,tick,duration)
        if not active.any():
            raise ValueError(f"No audible professor response in {src}")
        phase[response[active]] = "audible_speech"
        windows = phrase_spans(folder,turn)
        phrase = np.full(len(local),-1,int)
        for j,(a,b) in enumerate(windows):
            phrase[(local>=a)&(local<b)] = j
        for a,b in spans(~active):
            if a==0:
                label = "leading_reply_silence"
            elif b==len(active):
                label = "speech_tail"
            elif phrase[a-1]<0 or phrase[b]<0:
                label = "unclassified_reply_pause"
            elif phrase[a-1]==phrase[b]:
                label = "intra_phrase_pause"
            else:
                label = "inter_phrase_pause"
            phase[response[a:b]] = label
        # After a selected spatial reach starts, its overlay may continue through
        # a PCM gap. Keep those motions in the silence metrics but out of the ordinary speech subset.
        if turn.get("selected") and turn.get("actual_start_s") is not None:
            ordinary[(t>=reply+turn["actual_start_s"])&(t<next_turn)] = False
        receipts.append(dict(case=turn.get("case",turn["folder"]), voice_sha256=turn["voice_sha256"],
                             question_sha256=turn.get("question_sha256"), question_pcm_active_s=len(np.flatnonzero(q_activity))*tick,
                             response_first_pcm_active_s=float(t[response[np.flatnonzero(raw)[0]]]-tick/2),
                             response_last_pcm_active_end_s=float(t[response[np.flatnonzero(raw)[-1]]]+tick/2),
                             audible_response_s=float(active.sum()*tick), raw_pcm_active_s=float(raw.sum()*tick),
                             phrase_spans=len(windows)))
    return phase,turn_index,ordinary,receipts


def kinematics(qpos):
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    data = mujoco.MjData(model)
    sides = ("left","right")
    wrists = [model.body(side+"_wrist_yaw_link").id for side in sides]
    feet = [model.body(side+"_ankle_roll_link").id for side in sides]
    torso,pelvis = model.body("torso_link").id,model.body("pelvis").id
    floor = model.geom("floor").id
    palms,probes = [],[]
    for side in sides:
        mesh = model.mesh(side+"_rubber_hand").id
        palms.append(int(np.flatnonzero((model.geom_type==mujoco.mjtGeom.mjGEOM_MESH)&(model.geom_dataid==mesh))[0]))
        start,count = model.mesh_vertadr[mesh],model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start:start+count]
        probes.append(vertices[np.r_[np.argmin(vertices,axis=0),np.argmax(vertices,axis=0)]])
    positions = {key:[] for key in ("wrist_world","palm_world","palm_surface_world","feet_world","pelvis_world",
                                     "torso_world","wrist_torso","wrist_pelvis","palm_torso","palm_pelvis",
                                     "palm_surface_torso","palm_surface_pelvis")}
    torso_rotation,pelvis_rotation,contacts = [],[],[]
    for pose in qpos:
        data.qpos[:] = pose
        mujoco.mj_forward(model,data)
        torso_R,pelvis_R = data.xmat[[torso,pelvis]].reshape(2,3,3)
        torso_x,pelvis_x = data.xpos[[torso,pelvis]]
        hand_R = data.geom_xmat[palms].reshape(2,3,3)
        hand_x = data.geom_xpos[palms]
        surface = np.concatenate([p@R.T+x for p,R,x in zip(probes,hand_R,hand_x)])
        wrist_x = data.xpos[wrists]
        for key,points in (("wrist",wrist_x),("palm",hand_x),("palm_surface",surface)):
            positions[key+"_world"].append(points.copy())
            positions[key+"_torso"].append((points-torso_x)@torso_R)
            positions[key+"_pelvis"].append((points-pelvis_x)@pelvis_R)
        positions["feet_world"].append(data.xpos[feet].copy())
        positions["torso_world"].append(torso_x[None].copy())
        positions["pelvis_world"].append(pelvis_x[None].copy())
        torso_rotation.append(torso_R.copy())
        pelvis_rotation.append(pelvis_R.copy())
        touching = np.zeros(2,bool)
        for contact in data.contact:
            if floor==contact.geom1 or floor==contact.geom2:
                other = contact.geom2 if floor==contact.geom1 else contact.geom1
                body = model.geom_bodyid[other]
                if body in feet:
                    touching[feet.index(body)] = True
        contacts.append(touching)
    return {key:np.asarray(value) for key,value in positions.items()},np.asarray(torso_rotation),np.asarray(pelvis_rotation),np.asarray(contacts)


def rotation_rate(rotation, tick):
    dot = np.sum(rotation[1:]*rotation[:-1],axis=(1,2))
    return np.rad2deg(np.arccos(np.clip((dot-1.)/2.,-1.,1.))) / tick


def r(value):
    return round(float(value),6)


def motion_metrics(mask, positions, speeds, torso_R, pelvis_R, ground, joint_step, tick):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return None
    intervals = list(spans(mask))
    stride = round(.5/tick)
    summaries = {}
    for key,array in positions.items():
        speed = speeds[key][mask]
        from_start = max(float(np.linalg.norm(array[a:b+1]-array[a],axis=2).max()) for a,b in intervals)
        excursion = max(float(np.linalg.norm(array[a+min(b-a,stride):b+1]-array[a:b+1-min(b-a,stride)],axis=2).max()) for a,b in intervals)
        summaries[key] = dict(p95_m_s=r(np.quantile(speed.max(axis=1),.95)), mean_peak_m_s=r(speed.max(axis=1).mean()),
                              max_m_s=r(speed.max()), max_excursion_m=r(from_start), max_half_second_displacement_m=r(excursion))
    pelvis_height = positions["pelvis_world"][indices+1,0,2]
    tilt = np.rad2deg(np.arccos(np.clip(torso_R[indices+1,2,2],-1.,1.)))
    contact = ground[1:][mask]
    # A short collision-solver contact gap is normal; sustained zero-foot contact is observable separately.
    no_contact = mask & ~ground[1:].any(axis=1)
    unsupported = max((b-a for a,b in spans(no_contact)),default=0)*tick
    return dict(seconds=r(len(indices)*tick), interval_count=len(intervals), motion=summaries,
                stability=dict(min_pelvis_m=r(pelvis_height.min()), max_pelvis_m=r(pelvis_height.max()),
                               max_torso_tilt_deg=r(tilt.max()), torso_angular_p95_deg_s=r(np.quantile(rotation_rate(torso_R,tick)[mask],.95)),
                               pelvis_angular_p95_deg_s=r(np.quantile(rotation_rate(pelvis_R,tick)[mask],.95)),
                               no_foot_contact_fraction=r((~contact.any(axis=1)).mean()), max_no_foot_contact_s=r(unsupported),
                               max_joint_step_deg=r(joint_step[mask].max())))


def audit(timeline_path, trace_path, turns_root=TURN_ROOT):
    timeline_path,trace_path,turns_root = map(Path,(timeline_path,trace_path,turns_root))
    doc = read(timeline_path)
    with np.load(trace_path,allow_pickle=False) as trace:
        hz = int(trace["fps"])
        q = np.asarray(trace["poses"],float)
        t = np.asarray(trace["time"],float)
    if hz<=0 or len(q)!=len(t)+1 or q.shape[1]!=36 or not np.isfinite(q).all() or not len(t) or not np.isfinite(t).all():
        raise ValueError("Expected one initial pose and 36 finite qpos coordinates for each physics tick")
    tick = 1/hz
    if not np.allclose(t,t[0]+np.arange(len(t))*tick,rtol=0.,atol=.00001):
        raise ValueError("Physics trace is not a single regular timeline")
    timing = t[0]+(np.arange(len(t))+.5)*tick
    phase,turns,ordinary,audio = audio_clock(doc,timing,tick,turns_root)
    active = phase=="audible_speech"
    elapsed = np.zeros(len(t),float)
    for a,b in spans(~active):
        elapsed[a:b] = (np.arange(b-a)+.5)*tick
    settled = ~active&(elapsed>=DECAY_S)
    immediate = ~active&~settled
    positions,torso_R,pelvis_R,ground = kinematics(q)
    speeds = {key:np.linalg.norm(np.diff(array,axis=0),axis=2)/tick for key,array in positions.items()}
    joint = np.rad2deg(np.abs(np.diff(q[:,7:],axis=0))).max(axis=1)
    def metrics(mask):
        return motion_metrics(mask,positions,speeds,torso_R,pelvis_R,ground,joint,tick)
    kinds = {}
    for label in PHASES:
        mask = phase==label
        kinds[label] = dict(total=metrics(mask),immediate=metrics(mask&immediate),settled=metrics(mask&settled))
    phases = []
    changes = np.r_[0,np.flatnonzero((phase[1:]!=phase[:-1])|(turns[1:]!=turns[:-1]))+1,len(phase)]
    for a,b in zip(changes[:-1],changes[1:]):
        label = str(phase[a]); settled_interval = np.flatnonzero(settled[a:b])+a
        interval = dict(kind=label,turn=int(turns[a]),start_s=r(timing[a]-tick/2),end_s=r(timing[b-1]+tick/2),
                        settled_s=r(len(settled_interval)*tick),selected_spatial_overlap_s=r((~ordinary[a:b]).sum()*tick),
                        palm_surface_world_p95_m_s=r(np.quantile(speeds["palm_surface_world"][a:b].max(axis=1),.95)))
        interval["settled_palm_surface_world_p95_m_s"] = None
        if len(settled_interval):
            mask = np.zeros(len(t),bool)
            mask[settled_interval] = True
            group = metrics(mask)
            interval["settled_palm_surface_world_p95_m_s"] = group["motion"]["palm_surface_world"]["p95_m_s"]
            interval["settled_metrics"] = {
                key:group["motion"][key]["p95_m_s"] for key in (
                    "wrist_world","wrist_torso","palm_surface_world","palm_surface_torso","feet_world")}
            interval["settled_metrics"].update(
                world_palm_surface_half_second_displacement_m=group["motion"]["palm_surface_world"]["max_half_second_displacement_m"],
                torso_angular_p95_deg_s=group["stability"]["torso_angular_p95_deg_s"])
        phases.append(interval)
    return dict(input_sha256=dict(timeline=digest(timeline_path),trace=digest(trace_path)),
                clock=dict(hz=hz,tick_samples=len(t),duration_s=r(len(t)*tick),audio_rms_activity_dbfs=PCM_ACTIVITY_DBFS,
                           joined_internal_holes_below_s=MIN_INTERNAL_PAUSE_S,silence_decay_s=DECAY_S,
                           alignment="20 ms PCM RMS at each 50 Hz physics step midpoint for the supplied traces; acoustic activity includes fricatives",
                           settled_elapsed="Continuous time since last audible professor frame, or trace start during initial listening"),
                geometry="MuJoCo wrist joint, palm center and six extremal actual palm-mesh vertices per hand; torso/pelvis rigid-body frames; foot-ground contact from the retained qpos replay",
                spatial_overlap_definition="Conservative window from a selected reach start until the next question or trace end",
                audio=audio,phases=kinds,intervals=phases,
                aggregates=dict(settled_nonspeech=metrics(settled),immediate_nonspeech=metrics(immediate),
                                ordinary_audible_speech=metrics(active&ordinary),spatial_overlap_audible_speech=metrics(active&~ordinary),
                                spatial_overlap_settled_silence=metrics(settled&~ordinary),full_trace=metrics(np.ones(len(t),bool))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("timeline","trace","out"):
        parser.add_argument("--"+option,type=Path,required=True)
    parser.add_argument("--turns-root",type=Path,default=TURN_ROOT)
    args = parser.parse_args()
    report = audit(args.timeline,args.trace,args.turns_root)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
