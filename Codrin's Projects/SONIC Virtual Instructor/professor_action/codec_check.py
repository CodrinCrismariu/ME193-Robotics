"""Play the source SONIC and two-token reconstructions from the same simulator initial state."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from action_head.review import encode_panel
from professor_action.token_model import Codec
from sonic import ASSETS,body_metrics,rollout,session

def run(a):
    blob=torch.load(a.model/"action.pt",map_location="cpu",weights_only=True)
    codec=Codec(blob["vocab"]);codec.load_state_dict(blob["codec"]);codec.eval();torch.set_num_threads(1)
    sim=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"));dec=session("model_decoder")
    a.out.mkdir(parents=True,exist_ok=True);sections=[];rows=[]
    for title,name in [("Bow","bow"),("Handshake","handshake"),("High five","high"),("Speech and pause","explanation")]:
        with np.load(a.oracle/(name+"-oracle.npz")) as d:z=d["tokens"].astype("f4")
        z=z[:len(z)//4*4];x=torch.from_numpy(z).reshape(-1,4,64)
        with torch.no_grad():reconstructed=codec(codec.encode(x)).reshape(-1,64).clamp(-1,15/16).mul(16).round().div(16).numpy()
        source=rollout(z,sim,dec);new=rollout(reconstructed,sim,dec)
        stat={}
        for label,q in (("source",source),("two_tokens",new)):
            m=body_metrics(sim,q)
            w=m["local"][:,4:6]-m["local"][:,2:4]
            stat[label]=dict(pitch_range_deg=round(float(np.rad2deg(np.ptp(m["pitch"]))),1),
                             wrist_forward_m=w[:,:,0].max(0).round(3).tolist(),
                             wrist_above_shoulder_m=w[:,:,2].max(0).round(3).tolist())
        rows.append(dict(action=title,mae=float(np.mean(abs(z-reconstructed))),**stat))
        sections.append(dict(name=title+"  /  motion vocabulary reconstruction",audio=np.zeros(len(z)*480),sr=24000,
                             panels=[("Original SONIC frames","g1",source),("Two learned motion IDs","g1",new)]))
    (a.out/"codec-reconstruction.json").write_text(json.dumps(rows,indent=2))
    encode_panel(a.out/"codec-reconstruction.mp4",sections,azimuth=142.)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--oracle",type=Path,default=Path("runs/professor-action"));run(p.parse_args())

