"""Test a frozen v1 quiet head with an independently encoded static arm anchor."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from head_display.listening_control import ListeningControl
from head_display.proprioception import state as body_state
from professor_action.joint_brake_audit import CALIBRATION, HOLDOUT, measurements
from professor_action.silence_audit import kinematics, spans
from sonic import ASSETS, G1Simulation, REST, session
from sonic_reference import ReferenceStream


V1_SHA = "1326b8caf6932108457cca1a9b08c54460f67e0df311bc56f617d81061bf4786"


class ArmAnchor:
    def __init__(self, sim, encoder):
        self.sim = sim
        self.encoder = encoder
        self.generated = 0

    def run(self, outputs, inputs):
        pose = np.asarray(inputs["body"][0,:29],dtype="f8").copy()
        pose[:15] = REST[:15]
        orientation = self.sim.orientation()
        yaw = np.arctan2(orientation[1,0],orientation[0,0])
        s,c = np.sin(yaw),np.cos(yaw)
        upright = np.array([[c,-s,0],[s,c,0],[0,0,1]])
        static = ReferenceStream(pose[None],upright,self.encoder)
        self.generated += 1
        return [static.token(0,orientation)[None]]


def simulate(model,decoder,encoder,bundle,ref,voiced,keep_arms):
    sim = G1Simulation(model,decoder)
    control = ListeningControl(bundle)
    assert control.model is not None and not control.uses_handoff
    control.coast_ticks,control.reentry_ticks = 2,12
    anchor = ArmAnchor(sim,encoder) if keep_arms else None
    control.anchor_model = anchor
    poses = [sim.data.qpos.copy()]
    matches,quiet = 0,0
    for token,speaking in zip(ref,voiced,strict=True):
        d = sim.data
        measured = body_state(d.qpos[7:],d.qvel[6:],d.qpos[3:7],d.qvel[3:6])
        output = control.apply(token,speaking,measured)
        if not speaking and control.quiet_ticks >= 45:
            quiet += 1
            matches += np.array_equal(control.target,output)
        sim.step(output)
        poses.append(sim.data.qpos.copy())
    return np.asarray(poses),matches,quiet,anchor.generated if anchor else 0


def posture(model,poses,voiced):
    positions,_,_,_ = kinematics(poses)
    data = mujoco.MjData(model)
    torso = model.body("torso_link").id
    shoulders = [model.body(f"{side}_shoulder_pitch_link").id for side in ("left","right")]
    ends = []
    for a,b in spans(~voiced):
        if a==0 or b-a < 45:
            continue
        data.qpos[:] = poses[b]
        mujoco.mj_kinematics(model,data)
        rotation = data.xmat[torso].reshape(3,3)
        shoulder_z = ((data.xpos[shoulders]-data.xpos[torso])@rotation)[:,2]
        palms = positions["palm_torso"][b]
        raised = palms[:,2]-shoulder_z
        inward = np.array([-palms[0,1],palms[1,1]])
        ends.append(dict(end_s=b/50,quiet_seconds=(b-a)/50,
                         palm_height_minus_shoulder_m=raised.tolist(),
                         palm_inward_of_midline_m=inward.tolist(),
                         high=bool(np.max(raised)>=-.08),crossed=bool(np.max(inward)>=.03),
                         pose=poses[b].tolist()))
    return ends


def gate(development):
    pairs=[(r["retained_arms"],r["rest"]) for r in development.values()]
    def median_key(pairs,kind,measure,j):
        return float(np.median([pair[j][kind][measure] for pair in pairs]))
    active=[median_key(pairs,"release_480ms","peak_palm_m_s",j) for j in (0,1)]
    wins=sum(a["release_480ms"]["peak_palm_m_s"]<b["release_480ms"]["peak_palm_m_s"] for a,b in pairs)
    steady = {}
    for measure in ("p95_palm_m_s","p95_foot_m_s"):
        v=[median_key(pairs,"settled_after_900ms",measure,j) for j in (0,1)]
        steady[measure]=dict(retained_arms=v[0],rest=v[1],noninferior=v[0]<=1.10*v[1]+.003)
    stance=all(not a["fallen_below_half_meter"] and a["min_pelvis_m"]>=b["min_pelvis_m"]-.02 for a,b in pairs)
    raised_or_crossed = [sum(row["high"] or row["crossed"] for pair in pairs for row in pair[j]["static_poses"])
                         for j in (0,1)]
    passed = wins>=2 and active[0]<active[1] and all(s["noninferior"] for s in steady.values()) and stance
    passed = passed and raised_or_crossed[0]<=raised_or_crossed[1]
    return dict(passed=passed,immediate_palm_wins=wins,release_peak_palm_median_m_s=dict(retained_arms=active[0],rest=active[1]),
                settled=steady,support_ok=stance,
                high_or_crossed_static_poses=dict(retained_arms=raised_or_crossed[0],rest=raised_or_crossed[1]))


def run(path,bundle,out):
    actual=hashlib.sha256((bundle/"listening-stop.onnx").read_bytes()).hexdigest()
    if actual!=V1_SHA:
        raise ValueError("Expected the already selected v1 quiet head")
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    encoder,decoder=session("model_encoder"),session("model_decoder")
    with np.load(path,allow_pickle=False) as data:
        def compare(label):
            ref,voiced = [data[f"{label}:{key}"] for key in ("tokens","speaking")]
            metrics={}
            for name,keep in (("rest",False),("retained_arms",True)):
                poses,matches,quiet,count=simulate(model,decoder,encoder,bundle,ref,voiced,keep)
                stats=measurements(poses,voiced)
                stats.update(static_poses=posture(model,poses,voiced),late_exact_anchor_ticks=matches,
                             late_quiet_ticks=quiet,native_anchor_encodes=count)
                metrics[name]=stats
            print(label,{k:(v["release_480ms"]["peak_palm_m_s"],v["min_pelvis_m"]) for k,v in metrics.items()},flush=True)
            return metrics
        development={label:compare(label) for label in CALIBRATION}
        decision=gate(development)
        print("Development gate",decision,flush=True)
        holdout={label:compare(label) for label in HOLDOUT} if decision["passed"] else {}
    result=dict(v1_sha256=actual,control_hz=50,quiet_confirmation_ticks=2,voiced_restart_ticks=12,
        scope="Offline closed-loop SONIC and MuJoCo with the previously retained board WAV masks, proposal references and playback schedule.",
        anchor="One cached native ReferenceStream token per qualifying silence. Measured arms in slots 15–28 and canonical REST for legs/waist in slots 0–14. Static joint samples, zero velocities, upright orientation at the current yaw and actual measured attitude as encoder input.",
        posture_thresholds="Evaluate the terminal pose of each after-speech quiet run of at least 900 ms. High means either palm is no more than 8 cm below its shoulder or above it. Crossed means a palm is at least 3 cm into the opposite side of the torso midline.",
        development_rule="At least two of three immediate release palm-speed wins with a lower median. Quiet palm and foot p95 medians within 10% plus 0.003 m/s. Pelvis at least 0.50 m and no more than 0.02 m below REST. The count of high or crossed terminal poses cannot increase.",
        development=development,decision=decision,holdout=holdout)
    out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","bundle","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    run(args.archive,args.bundle,args.out)
