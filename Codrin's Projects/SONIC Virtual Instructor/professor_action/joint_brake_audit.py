"""Compare physical G1 joint-space and latent-space stopping under the same PCM clock."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from head_display.listening_control import standing_reference
from head_display.speech_activity import wav_mask
from professor_action.silence_audit import kinematics, read, spans
from professor_action.speech_restart_audit import blend, native_tokens
from sonic import ASSETS, G1Simulation, REST, session
from sonic_reference import ReferenceStream


CALIBRATION = ("handshake", "behind-2", "crown-2")
HOLDOUT = ("knee-2", "shoulder-2")
DURATIONS = (12, 24, 36)
CONFIRM_TICKS = 2
RESTART_TICKS = 12


def archive(board, out):
    values = {}
    for label in (*CALIBRATION,*HOLDOUT):
        root = board/label
        clips = read(root/"presentation.json")["browser"]
        first = clips[0]["start"]
        ticks = 50 + int(np.ceil((clips[-1]["start"]-first+clips[-1]["seconds"]+2.)*50))
        tokens = np.zeros((ticks,64),"f4")
        speaking = np.zeros(ticks,bool)
        for row in clips:
            folder = root/str(row["part"])
            mask = wav_mask(folder/"voice.wav")
            ref = np.load(folder/"sonic-tokens.npy",allow_pickle=False)
            if len(mask) == len(ref)+1:
                ref = np.vstack((ref,ref[-1]))
            if len(ref) < len(mask):
                raise ValueError(f"Reference too short in {label}/{row['part']}")
            begin = 50 + round((row["start"]-first)*50)
            end = begin + len(mask)
            tokens[begin:end] = ref[:len(mask)]
            speaking[begin:end] = mask
        values[f"{label}:tokens"] = tokens
        values[f"{label}:speaking"] = speaking
    np.savez_compressed(out,**values)


def stop_path(start, velocity, ticks, limits):
    """Quintic with measured initial position/velocity and zero final derivatives."""
    u = (np.arange(ticks+1)/ticks)[:,None]
    position = (start + (10*u**3-15*u**4+6*u**5)*(REST-start)
                + (u-6*u**3+8*u**4-3*u**5)*(ticks/50)*velocity)
    bounded = np.clip(position,limits[:,0],limits[:,1])
    return bounded, int(np.count_nonzero(np.abs(bounded-position)>1.e-9))


def simulate(model, decoder, encoder, rest, tokens, speaking, mode, duration):
    sim = G1Simulation(model,decoder)
    limits = model.jnt_range[1:]
    poses = [sim.data.qpos.copy()]
    previous = anchor = rest.copy()
    was_active = False
    edge = 0
    stream = None
    pending = False
    clipped, handoffs = 0, []
    for i,(candidate,active) in enumerate(zip(tokens,speaking,strict=True)):
        if active != was_active:
            edge,anchor,stream,pending = i,previous.copy(),None,not active
        elapsed = i-edge
        orientation = sim.orientation()
        if active:
            output = blend(anchor,candidate,elapsed+1,RESTART_TICKS)
        elif not pending:
            output = rest
        elif elapsed < CONFIRM_TICKS:
            output = anchor
        else:
            brake = elapsed-CONFIRM_TICKS
            if mode == "latent":
                output = blend(anchor,rest,brake+1,duration)
            elif brake < duration:
                if stream is None:
                    path, clamps = stop_path(sim.data.qpos[7:],sim.data.qvel[6:],duration,limits)
                    clipped += clamps
                    stream = ReferenceStream(path,orientation,encoder)
                output = native_tokens(stream.token(brake,orientation))
            else:
                output = rest
                if brake==duration:
                    handoffs.append(float(np.linalg.norm(output-previous)))
        sim.step(output,orientation)
        poses.append(sim.data.qpos.copy())
        previous,was_active = output,bool(active)
    return np.asarray(poses), clipped, handoffs


def measurements(poses,speaking):
    positions,_,_,ground = kinematics(poses)
    palm = np.linalg.norm(np.diff(positions["palm_surface_world"],axis=0),axis=2).max(axis=1)*50
    foot = np.linalg.norm(np.diff(positions["feet_world"],axis=0),axis=2).max(axis=1)*50
    joint = np.rad2deg(np.abs(np.diff(poses[:,7:],axis=0))).max(axis=1)
    start,release,settled,after_brake = [np.zeros(len(speaking),bool) for _ in range(4)]
    for a,b in spans(speaking):
        start[a:min(b,a+RESTART_TICKS)] = True
    for a,b in spans(~speaking):
        if a:
            release[a:min(b,a+24)] = True
        settled[min(b,a+24):b] = True
        after_brake[min(b,a+45):b] = True
    summary = {}
    for name, mask in (("release_480ms",release),("settled_after_480ms",settled),
                       ("settled_after_900ms",after_brake),
                       ("restart_240ms",start),("ordinary_speech",speaking)):
        summary[name] = dict(ticks=int(mask.sum()),
            peak_joint_step_deg=round(float(joint[mask].max()),5),
            peak_palm_m_s=round(float(palm[mask].max()),5),
            p95_palm_m_s=round(float(np.quantile(palm[mask],.95)),5),
            peak_foot_m_s=round(float(foot[mask].max()),5),
            p95_foot_m_s=round(float(np.quantile(foot[mask],.95)),5))
    unsupported = max((b-a for a,b in spans(~ground[1:].any(axis=1))),default=0)/50
    summary.update(max_joint_step_deg=round(float(joint.max()),5),
                   min_pelvis_m=round(float(poses[:,2].min()),5),
                   longest_no_foot_contact_s=unsupported,
                   fallen_below_half_meter=bool(np.any(poses[:,2]<.5)))
    return summary


def experiment(path,bundle,out,frozen=None):
    model = mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    encoder,decoder = session("model_encoder"),session("model_decoder")
    rest = standing_reference(bundle)
    calibration,holdout = {},{}
    with np.load(path,allow_pickle=False) as data:
        def run(label, mode, duration):
            tokens,speaking = [data[f"{label}:{key}"] for key in ("tokens","speaking")]
            poses,clipped,handoffs = simulate(model,decoder,encoder,rest,tokens,speaking,mode,duration)
            report = measurements(poses,speaking)
            report.update(plan_joint_samples_clipped=clipped,
                          max_canonical_handoff_l2=round(max(handoffs),5) if handoffs else None)
            return report

        if frozen:
            config = read(frozen)
            calibration,selected = config["calibration"],config["selected_ticks"]
            if set(calibration) != set(CALIBRATION) or set(selected) != {"latent","positions"}:
                raise ValueError("Frozen brake calibration split differs")
        else:
            for label in CALIBRATION:
                calibration[label] = {f"{mode}_{duration}":run(label,mode,duration)
                                      for mode in ("latent","positions") for duration in DURATIONS}
                print(label,{n:v["release_480ms"]["peak_joint_step_deg"] for n,v in calibration[label].items()},flush=True)
            selected = {}
            for mode in ("latent","positions"):
                def rank(duration):
                    rows = [calibration[label][f"{mode}_{duration}"] for label in CALIBRATION]
                    return (any(x["fallen_below_half_meter"] for x in rows),
                            max(x["release_480ms"]["peak_joint_step_deg"] for x in rows),
                            max(x["settled_after_480ms"]["p95_palm_m_s"] for x in rows))
                selected[mode] = min(DURATIONS,key=rank)
        for label in HOLDOUT:
            variants = dict(latent_fixed_240ms=("latent",12),latent_calibrated=("latent",selected["latent"]),
                            positions_calibrated=("positions",selected["positions"]),
                            latent_at_position_duration=("latent",selected["positions"]))
            holdout[label] = {name:run(label,*variant) for name,variant in variants.items()}
            print(label,{n:v["release_480ms"]["peak_joint_step_deg"] for n,v in holdout[label].items()},flush=True)
    report = dict(clock_hz=50,
                  source="Unmodified board WAV occupancy, stored proposal references and browser clip starts rounded to 50 Hz.",
                  plan="Analytic quintic from measured 29-dimensional joint position and velocity to canonical REST with zero final derivatives. ReferenceStream uses actual initial and per-tick measured orientation, 10 horizon samples, and finite-difference velocities.",
                  scope="Whole-body closed-loop SONIC and MuJoCo simulation. Calibration and holdout were separate from the scored and stress recordings.",
                  selection="Prefer no falls, then smallest worst 480 ms release joint step, then smallest worst settled palm p95 on the three calibration takes.",
                  frozen_calibration=bool(frozen),
                  quiet_confirmation_ticks=CONFIRM_TICKS, speech_restart_ticks=RESTART_TICKS,
                  durations_ticks=DURATIONS, selected_ticks=selected, calibration=calibration, holdout=holdout)
    out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--board",type=Path)
    source.add_argument("--archive",type=Path)
    parser.add_argument("--bundle",type=Path)
    parser.add_argument("--frozen",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.board:
        archive(args.board,args.out)
    else:
        experiment(args.archive,args.bundle,args.out,args.frozen)
