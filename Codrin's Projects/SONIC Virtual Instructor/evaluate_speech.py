"""Check word/audio conditioning, repeatability and SONIC balance on the same recorded speech."""
import json
import numpy as np
from engine import MotionSimulator
from echo_motion import prepare_requests,fill_conditions,word_times
from compare_motion import NAMES
from motion_quality import measure
from reference_track import to_control_rate,track_reference
from sonic import ROOT,body_metrics
from speech_features import RATE


def replay(actor,echo,upper,seed):
    joints,quat=actor.prior.sample(echo,seed)
    q=actor.phrasing.apply(joints,upper,seed)
    target,rot=to_control_rate(q,quat,30)
    z,poses=track_reference(target,rot,actor.robot,actor.encoder,actor.decoder)
    return z,poses,body_metrics(actor.robot,poses)["local"][:,4:6]


def main():
    actor=MotionSimulator()
    base=ROOT/"runs/naturalness"
    cases={}
    prepared={}
    for name in NAMES:
        folder=base/"revised"/name
        row=json.loads((folder/"result.json").read_text(encoding="utf-8"))
        with np.load(folder/"trajectory.npz") as trace:
            row["movement"]=measure(actor.robot,trace["qpos"])
        cases[name]={k:row[k] for k in ("prompt","reply","motion","metrics","movement")}
        if name in ("feedback","imu","attention"):
            voice=folder/"voice.wav"
            jobs,_=prepare_requests(row["reply"],voice)
            fill_conditions(jobs)
            with np.load(jobs[0]["output"],allow_pickle=False) as d:
                echo={k:d[k].copy() for k in ("audio","text","spans")}
            prepared[name]=(echo,actor.phrasing.conditions(row["reply"],voice))
    echo,f=prepared["feedback"]
    alternate=prepared["imu"][0]["text"]
    swapped={**echo,"text":alternate[np.rint(np.linspace(0,len(alternate)-1,len(echo["text"]))).astype(int)]}
    folder=base/"revised/feedback"
    words,_=word_times(cases["feedback"]["reply"],folder/"voice.wav")
    replacements=cases["imu"]["reply"].split()
    newwords=[(s,e,replacements[min(len(replacements)-1,i*len(replacements)//len(words))]) for i,(s,e,_) in enumerate(words)]
    text=f.copy()
    text[:,:384]=actor.phrasing.meaning.frames(newwords,np.arange(len(f))/RATE)
    shifted={**echo,"audio":np.roll(echo["audio"],30,axis=0)}
    acoustic=f.copy()
    acoustic[:,384:391]=np.roll(f[:,384:391],round(RATE),axis=0)
    z0,p0,w0=replay(actor,echo,f,193)
    archived=np.load(folder/"trajectory.npz")["qpos"]
    if not np.allclose(p0,archived,rtol=0,atol=1e-5):
        raise AssertionError("The controlled replay does not reproduce the public clip")
    tests={}
    for label,data,feature in (("identical_repeat",echo,f),("only_word_embeddings_changed",swapped,text),
                               ("only_acoustic_features_shifted_one_second",shifted,acoustic)):
        z,p,w=replay(actor,data,feature,193)
        tests[label]={"fraction_native_values_changed":round(float(np.mean(z0!=z)),4),
             "wrist_rms_difference_cm":round(100*float(np.sqrt(np.mean(np.sum((w-w0)**2,axis=-1)))),2)}
    extra={}
    for topic,(e,x) in prepared.items():
        _,p,_=replay(actor,e,x,817)
        extra[topic]=measure(actor.robot,p)
    report={"comparison":"same original narration and seed","seed":193,"cases":cases,
            "secondary_seed_817":extra,"controlled_tests":tests}
    (base/"conditioning.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(tests),flush=True)


if __name__=="__main__":
    main()

