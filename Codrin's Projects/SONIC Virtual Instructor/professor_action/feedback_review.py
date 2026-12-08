"""Compare the same held-out co-speech windows with and without the measured-body decoder."""
import argparse
from concurrent.futures import Future
import json
from pathlib import Path
from threading import Event
from tempfile import TemporaryDirectory
import shutil

import mujoco
import numpy as np
import onnxruntime as ort
import soundfile as sf

from action_head.review import encode_panel
from head_display.block_runtime import BlockPolicy
from head_display.proprioception import state
from head_display.token_runtime import TokenPolicy
from professor_action.evaluate_motion import foot_positions,summarize
from sonic import ASSETS,ROOT,G1Simulation,reserve_stance,rollout,session
from speech_features import Meaning


class BodyReplay:
    def __init__(self,bundle,model,decoder):
        opt=ort.SessionOptions();opt.intra_op_num_threads=opt.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(bundle/"state-decoder.onnx"),opt,providers=["CPUExecutionProvider"])
        self.model=model;self.decoder=decoder
    def apply(self,tokens):
        robot=G1Simulation(self.model,self.decoder)
        poses=[robot.data.qpos.copy()]
        previous=reserve_stance();velocity=np.zeros(64,"f4")
        for i in range(0,len(tokens),4):
            p=tokens[i:i+4]
            body=state(robot.data.qpos[7:],robot.data.qvel[6:],robot.data.qpos[3:7],robot.data.qvel[3:6])
            proposal=np.pad(p,((0,4-len(p)),(0,0)),mode="edge")
            frames=self.net.run(["frames"],dict(body=body[None],previous=previous[None],velocity=velocity[None],
                proposal=proposal[None],quiet=np.zeros((1,1),"f4"),available=np.array([[i>0]],"f4")))[0][0,:len(p)]
            for ref in np.clip(np.rint(frames*16),-16,15)/16:
                robot.step(ref);poses.append(robot.data.qpos.copy());velocity=ref-previous;previous=ref.copy()
        return np.stack(poses)


def review(bundle,out):
    out.mkdir(exist_ok=True,parents=True)
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"));decoder=session("model_decoder")
    prior=BlockPolicy(ROOT/"runs/action-head/deployed-original")
    policy=TokenPolicy(bundle);body=BodyReplay(bundle,model,decoder)
    rows=[]
    for item in json.loads((ASSETS/"beat2/manifest.json").read_text()):
        if item["split"]=="train":continue
        with np.load(ROOT/"data/professor-action/beat50"/(item["id"]+".npz")) as data:
            x=data["features"].astype("f4");quiet=(x[:,392]<.5)&(x[:,384]<.02)
            pauses=np.flatnonzero(np.convolve(quiet,np.ones(7),mode="same")>=7)
            center=next((t for t in pauses if 40<t<len(x)-52),len(x)//2);start=center-34
            x=x[start:start+92];source=data["fsq"][start:start+92].reshape(-1,64).astype("f4")/16
        ref=rollout(source,model,decoder);feet=foot_positions(model,ref)
        stance=np.linalg.norm(np.diff(feet[:,:,:2],axis=0),axis=2)*50<.06
        motions={"Captured speech through SONIC":ref}
        for label,network in [("Earlier decoupled",prior),("Before body feedback",policy)]:
            s=network.start(np.random.default_rng(193))
            proposal=np.vstack([*(s.predict(x[t:t+4]) for t in range(0,len(x),4)),s.settle()])
            motions[label]=rollout(proposal,model,decoder)
            if network is policy:motions["Measured body"]=body.apply(proposal)
        for label,pose in motions.items():rows.append(dict(id=item["id"],policy=label,**summarize(model,pose,len(source),stance)))
    summary={key:{metric:float(np.median([v[metric] for v in rows if v["policy"]==key])) for metric in
        ("wrist_m_s","wrist_correlation","planted_foot_drift_m","final_wrist_m_s","min_pelvis_m")} for key in motions}
    (out/"heldout.json").write_text(json.dumps(dict(medians=summary,clips=rows),indent=2));print(summary,flush=True)
    source=ROOT/"runs/mouth-speech-review/stereo";spoken=json.loads((source/"voice.json").read_text())["spoken_text"]
    sound,rate=sf.read(source/"voice.wav",dtype="float32");ready=Future();ready.set_result(True);meaning=Meaning(1)
    panels=[]
    with TemporaryDirectory() as tmp:
        take=Path(tmp)
        for name in ("voice.wav","voice.json"):shutil.copy2(source/name,take/name)
        for label,network in [("Earlier decoupled",prior),("Measured body",policy)]:
            s=network.start(np.random.default_rng(193));z=s.phrase(spoken,meaning,take,ready,lambda:None,Event());tail=s.settle()
            stream=np.vstack([z,tail])
            q=body.apply(stream) if network is policy else rollout(stream,model,decoder)
            panels.append((label,"g1",q))
    encode_panel(out/"matched-professor.mp4",[dict(name="Identical Qwen professor audio",audio=np.r_[sound,np.zeros(round(len(tail)*rate/50))],sr=rate,panels=panels)],azimuth=142.)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("bundle",type=Path);p.add_argument("out",type=Path);a=p.parse_args();review(a.bundle,a.out)

