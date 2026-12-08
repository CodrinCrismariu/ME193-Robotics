"""Generate the spoken classroom demo with the regular application entry point."""
import json
import subprocess
import sys
from demo import run
from echo_motion import prepare_requests,fill_conditions
from engine import Instructor
from motion_quality import measure
from sonic import ROOT
from speech import synthesize
import numpy as np

CASES=[("feedback","Explain how feedback control works."),("imu","What does an IMU measure?"),
       ("attention","Explain self-attention in a transformer."),
       ("bow-speaking","Please bow while you explain feedback control."),
       ("still-speaking","Stay still while you explain yaw."),
       ("drift","The robot is on my desk. Why is its heading estimate creeping up?")]


def main():
    actor=Instructor()
    root=ROOT/"runs/explaining"
    entries=[]
    jobs=[]
    for name,prompt in CASES:
        path=root/name
        path.mkdir(parents=True,exist_ok=True)
        plan=actor.plan(prompt)
        voice=synthesize(plan["reply"],path)
        if voice and plan["motion"]!="stand quietly":
            jobs.extend(prepare_requests(plan["reply"],voice)[0])
        entries.append((name,path,plan,voice))
        print(prompt,plan["reply"],flush=True)
    fill_conditions(jobs)
    results={}
    for name,path,plan,voice in entries:
        _,row=run(actor,plan["prompt"],seed=193,directory=path,plan=plan,prepared_voice=voice)
        with np.load(path/"trajectory.npz") as t:
            row["movement"]=measure(actor.robot,t["qpos"])
        results[name]={k:row[k] for k in ("prompt","reply","motion","metrics","movement")}
        print("Rendered",name,flush=True)
    (root/"evaluation.json").write_text(json.dumps({"seed":193,"cases":results},indent=2),encoding="utf-8")
    subprocess.run([sys.executable,str(ROOT/"showcase.py")],check=True)


if __name__=="__main__":
    main()

