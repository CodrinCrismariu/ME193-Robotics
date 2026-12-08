"""Evaluate text generalization and physically measured instruction following on the G1."""
import argparse
import json
import re
import time
import tempfile
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from tokenizers import Tokenizer
import torch
from language import LanguageModel
from sonic import ROOT, body_metrics
from engine import Instructor
from expressive_motion import EXPLAIN

# Handwritten combinations; check their tokenized prompts against the saved SFT splits.
CASES=[
 ("Explain yaw and wave with your left hand.","vertical|up axis","wave the left hand"),
 ("Explain how a gyroscope works while you wave hello.","gyro|angular velocity","wave the right hand"),
 ("Could you bow and explain how feedback control works?","measurement|measured|error","bow forward"),
 ("Turn right and explain pitch.","forward or backward|forward or back|tipping","turn to the right"),
 ("Extend both arms sideways while you explain a camera.","image|pixel","extend both arms out to the sides"),
 ("Lower yourself into a squat and explain an IMU.","acceleration|accelerometer","bend the knees into a squat"),
 ("Turn to the left and explain an encoder.","angle|angular position","turn to the left"),
 ("Raise both arms overhead and explain a motor.","torque","raise both arms overhead"),
 ("What does an IMU measure?","acceleration|accelerometer",EXPLAIN),
 ("I'd like a quick refresher on roll. Wave hello with your right hand as you explain.","tilt|forward axis","wave the right hand"),
 ("As you bow to us, remind me why gyros drift.","bias|small rate errors","bow forward"),
 ("Show us a left turn while talking about camera disparity.","depth|calibrated","turn to the left"),
 ("Both hands in the air, please. What is self-attention doing?","attention|queries|tokens","raise both arms overhead"),
 ("Stay still while explaining how a motor produces motion.","torque","stand quietly"),
 ("Can you explain MQTT with a left-handed wave for the class?","broker|topic","wave the left hand"),
 ("While crouching down, describe sensor calibration.","reference|known inputs|offset","bend the knees into a squat"),
 ("I'd like you to pivot right and describe how an encoder measures joint position.","angle|angular position","turn to the right"),
 ("Please stretch both arms out to either side and tell me about PID.","proportional|accumulated","extend both arms out to the sides"),
]


def pose_test(expected,m,poses,model):
    b=body_metrics(model,poses)
    pts=b["points"]
    left,right=m["max_left_wrist_above_shoulder_m"],m["max_right_wrist_above_shoulder_m"]
    if expected==EXPLAIN:
        # A conversational beat can be carried by just one hand.
        wrists=b["local"][:,4:6]
        span=np.linalg.norm(np.percentile(wrists,95,axis=0)-np.percentile(wrists,5,axis=0),axis=1)
        return float(span.max())>.10
    if expected.startswith("wave"):
        idx=4 if "left" in expected else 5
        h=pts[:,idx,2]-pts[:,idx-2,2]
        peaks=find_peaks(h,prominence=.035,distance=11,height=.04)[0]
        m["elevated_sweep_peaks"]=len(peaks)
        other=right if idx==4 else left
        return h.max()>.10 and h.max()>other+.07 and len(peaks)>=2
    if expected.startswith("bow"):
        return m["max_torso_pitch_deg"]>23
    if "knees" in expected:
        return m["min_pelvis_m"]<.64
    if "overhead" in expected:
        return min(left,right)>.12
    if "sides" in expected:
        span=b["local"][:,4,1]-b["local"][:,5,1]
        m["peak_wrist_span_m"]=round(float(span.max()),3)
        return span.max()>.68
    if "turn" in expected:
        sign=1 if "left" in expected else -1
        return m["heading_change_deg"]*sign>45
    return max(left,right)<.04 and abs(m["heading_change_deg"])<16 and m["min_pelvis_m"]>.68


def check_corpus(tok):
    data=np.load(ROOT/"data/sft.npz")
    end=tok.token_to_id("<assistant>")
    examples=set()
    for k in ("train_ids","val_ids"):
        for row in data[k]:
            j=int(np.flatnonzero(row==end)[0])
            examples.add(tuple(row[:j+1]))
    return examples


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds",nargs="+",type=int,default=[193,817])
    args=ap.parse_args()
    torch.set_num_threads(4)
    actor=Instructor()
    tok=actor.tokenizer
    corpus=check_corpus(tok)
    report={"cases":[],"seed_comparison":{},"language":{}}
    for name,path in (("main",ROOT/"checkpoints/sft.pt"),("small",ROOT/"checkpoints/small/sft.pt")):
        lm=actor.language if name=="main" else LanguageModel.load(path)
        # Warmup keeps the process startup time out of the latency measure.
        lm.answer(tok,"What is yaw?")
        rows=[]
        for q,topic,expected in CASES:
            start=time.perf_counter()
            output=lm.answer(tok,q)
            rows.append(dict(prompt=q,reply=output["reply"],caption=output["motion"],
                 expected=expected,topic_ok=bool(re.search(topic,output["reply"],re.I)),
                 caption_ok=expected==output["motion"],latency_ms=round(1000*(time.perf_counter()-start)),
                 seen_in_sft=tuple(tok.encode("<user> "+q.casefold()+" <assistant>").ids) in corpus))
        report["language"][name]={"parameters":sum(p.numel() for p in lm.parameters()),
            "bytes":path.stat().st_size,"median_ms":float(np.median([r["latency_ms"] for r in rows])),
            "reply_and_caption":sum(r["topic_ok"] and r["caption_ok"] for r in rows),"cases":rows}
    # Extract all new speech conditions together, then test independent motion samples.
    # The cache contains encoder inputs only. Each trial still runs both motion models.
    from echo_motion import prepare_requests,fill_conditions
    from speech import synthesize
    with tempfile.TemporaryDirectory() as work:
        spoken=[]
        jobs=[]
        for i,(q,_,_) in enumerate(CASES):
            d=Path(work)/str(i)
            d.mkdir()
            plan=actor.plan(q)
            voice=synthesize(plan["reply"],d)
            if voice is not None and plan["motion"]!="stand quietly":
                jobs.extend(prepare_requests(plan["reply"],voice)[0])
            spoken.append((plan,voice))
        fill_conditions(jobs)
        for i,(q,topic,expected) in enumerate(CASES):
            row=report["language"]["main"]["cases"][i]
            plan,voice=spoken[i]
            trials=[]
            first=None
            for seed in args.seeds:
                if not plan["motion"]:
                    trials.append(dict(seed=seed,success=False,error="missing motion caption"))
                    continue
                z,poses,m=actor.act(plan,seed,voice,prepared=True)
                safe=m["min_pelvis_m"]>.43 and np.max(abs(np.diff(poses[:,2])))<.05
                appropriate=pose_test(expected,m,poses,actor.robot)
                trials.append(dict(seed=seed,kine_ok=bool(appropriate),stable=bool(safe),
                     success=bool(safe and appropriate and row["topic_ok"] and row["caption_ok"]),metrics=m))
                if i==0 and first is not None:
                    report["seed_comparison"]={"seed_a":args.seeds[0],"seed_b":seed,
                        "fraction_of_quantized_tokens_that_differ":float(np.mean(first!=z))}
                if first is None:
                    first=z
            report["cases"].append(dict(prompt=q,spoken_reply=plan["reply"],trials=trials))
            print(f"Evaluated {i+1}/{len(CASES)}",flush=True)
    report["total_trials"]=sum(len(c["trials"]) for c in report["cases"])
    report["successes"]=sum(t["success"] for c in report["cases"] for t in c["trials"])
    path=ROOT/"runs/evaluation.json"
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print({k:v["reply_and_caption"] for k,v in report["language"].items()})
    print(report["successes"],"/",report["total_trials"],report["seed_comparison"])


if __name__=="__main__":
    main()

