"""Compare spoken word timing, physical motion, and the blind novel-action trials on a finished recording."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from head_display.articulation import aligned_spoken_words
from professor_action.novel_eval import score
from professor_action.turn_metrics import measure
from sonic import ASSETS,body_metrics


def measure_turn(folder,model):
    receipt=json.loads((folder/"presentation.json").read_text())
    schedule=receipt["browser"]
    durations=np.array([s["seconds"] for s in schedule])
    cuts=np.r_[0.,durations.cumsum()]
    def epoch(seconds):
        idx=max(0,min(len(durations)-1,int(np.searchsorted(cuts,seconds,side="right")-1)))
        return schedule[idx]["epoch"]+seconds-cuts[idx]
    cues=[];starts={};saw=[]
    for name in ("gesture-cue.json","guided-starts.json"):
        for f in folder.rglob(name):
            if f.parent.name.startswith("phrase-"):
                if f.parent.name!="phrase-0":raise ValueError(f)
                offset=0.
            elif f.parent.name.isdigit():offset=cuts[int(f.parent.name)]
            else:continue
            data=json.loads(f.read_text())
            if name=="guided-starts.json":
                for event in data:starts[event["stage"]]=epoch(offset+event["local_s"])
                continue
            if not data["cues"]:saw.append(data["text"])
            for cue in data["cues"]:
                forced=aligned_spoken_words(f.parent/"voice.wav")
                i=cue["word_index"]
                independent=next((w for j,w in enumerate(forced) if j==i and w[2].lower()==cue["word"].lower()),None)
                cues.append(dict(stage=cue["stage"],family=cue["family"],word=cue["word"],word_epoch=epoch(offset+cue["word_start_s"]),
                                 reference_clock="VITS phoneme durations" if (f.parent/"voice-words.json").exists() else "phonetic waveform alignment",
                                 waveform_word_epoch=epoch(offset+independent[0]) if independent else None))
    for c in cues:
        start=starts.get(c["stage"])
        c["guided_start_epoch"]=start
        c["delay_s"]=None if start is None else round(start-c["word_epoch"],3)
        c["delay_from_waveform_alignment_s"]=None if c["waveform_word_epoch"] is None or start is None else round(start-c["waveform_word_epoch"],3)
    with np.load(folder/"live.npz") as tr:
        poses=tr["world_poses"];t=tr["world_epochs"]
        wrist=body_metrics(model,poses[1:])["local"][:,4:6]
        movement=[]
        for c in cues:
            at=c["guided_start_epoch"]
            if at is None:continue
            use=(t>=at)&(t<at+3.2);initial=np.argmin(abs(t-at))
            if not np.any(use):continue
            excursion=wrist[use]-wrist[initial]
            movement.append(dict(family=c["family"],max_left_wrist_rise_m=round(float(excursion[:,0,2].max()),3),
                                 max_right_wrist_forward_m=round(float(excursion[:,1,0].max()),3),
                                 min_pelvis_forward_world_m=round(float((poses[1:][use,0]-poses[initial+1,0]).min()),3)))
        qstep=np.rad2deg(np.abs(np.diff(poses[:,7:],axis=0)))
        return dict(prompt=receipt["heard"],generated_reply=receipt["result"]["reply"],uncued_phrases=saw,stages=cues,
                    measured_movement=movement,feedback_fraction=receipt.get("measured_feedback_fraction"),
                    received_fraction=round(receipt["received_packets"]/receipt["offered_packets"],4),
                    median_feedback_round_trip_ms=receipt.get("median_feedback_round_trip_ms"),max_joint_step_deg=round(float(qstep.max()),3),
                    minimum_pelvis_m=round(float(poses[:,2].min()),3))


def check(root,bundle):
    board=root/"board";measure(board)
    spec=json.loads((root/"protocol.json").read_text(encoding="utf-8-sig"))
    labels=[f"{key}-{n}" for key in spec["families"] for n in (1,2)]
    score(root,bundle,labels)
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    turns={n:measure_turn(board/n,model) for n in ("handshake","sequence")}
    with np.load(board/"handshake/live.npz") as a,np.load(board/"sequence/live.npz") as b:
        delta=b["world_poses"][0]-a["world_poses"][-1]
    result=dict(turns=turns,max_pose_jump_between_turns_deg=float(np.rad2deg(abs(delta[7:])).max()),
                pelvis_jump_between_turns_m=float(np.linalg.norm(delta[:3])))
    (root/"conversation-check.json").write_text(json.dumps(result,indent=2))
    print({name:[(c["word"],c["delay_s"]) for c in take["stages"]] for name,take in turns.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("bundle",type=Path)
    a=p.parse_args();check(a.root,a.bundle)

