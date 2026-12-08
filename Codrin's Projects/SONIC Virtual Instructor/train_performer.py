"""Learn visible head and finger articulation from the paired BEAT2 body, voice and hands."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from performer_detail import Detail,design
from speech_features import RATE
from sonic import ROOT


def landmarks(pose):
    base=np.array([[0,0,1],[1,0,0],[0,1,0]])
    neck=Rotation.from_rotvec(pose[:,12]).as_matrix()@Rotation.from_rotvec(pose[:,15]).as_matrix()
    head=Rotation.from_matrix(base@neck@base.T).as_rotvec()
    # Each recording has its own neutral head attitude relative to the chest.
    head-=np.median(head,axis=0)
    head=np.clip(head,-.50,.50)
    targets=[head]
    for sign,start in ((1,25),(-1,40)):
        for finger in range(5):
            local=pose[:,start+finger*3:start+finger*3+3]
            if finger==4:
                curl=np.linalg.norm(local[:,:,:2],axis=2)
                splay=local[:,0,2]*sign
            else:
                curl=-sign*local[:,:,2]
                splay=sign*local[:,0,1]
            targets.append(np.column_stack([np.clip(splay,-.30,.30),np.clip(curl[:,0],-.10,1.35),
                                            np.clip(.65*curl[:,1]+.35*curl[:,2],0,1.45)]))
    return np.concatenate(targets,axis=1).astype(np.float32)


def main():
    torch.manual_seed(930)
    torch.set_num_threads(3)
    report=json.loads((ROOT/"data/cospeech_summary.json").read_text())
    splits={"train":[[],[]],"val":[[],[]]}
    for e in report["clips"]:
        ident=e["id"]
        with np.load(ROOT/"data/cospeech_clips"/(ident+".npz")) as d:
            upper=d["target"][:,64:].astype(np.float32)
            audio=d["features"][:,-10:].astype(np.float32)
        with np.load(ROOT/"assets/beat2/pose"/(ident+".npz")) as d:
            src=d["poses"].reshape(-1,55,3)
            hz=float(np.asarray(d["mocap_frame_rate"]).ravel()[0])
        frames=np.rint(np.arange(len(upper))*hz/RATE).astype(int).clip(0,len(src)-1)
        a,b=splits[e["split"]]
        a.append(design(upper,audio))
        b.append(landmarks(src[frames]))
    x,y=[torch.from_numpy(np.concatenate(s)) for s in splits["train"]]
    xv,yv=[torch.from_numpy(np.concatenate(s)) for s in splits["val"]]
    net=Detail()
    net.center.copy_(x.mean(0));net.scale.copy_(x.std(0).clamp_min(.015))
    net.baseline.copy_(y.mean(0));net.amplitude.copy_(y.std(0).clamp_min(.035))
    y=(y-net.baseline)/net.amplitude
    yv=(yv-net.baseline)/net.amplitude
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
    best=float("inf")
    for step in range(1,1701):
        idx=torch.randint(len(x),(512,))
        pred=net(x[idx])
        loss=torch.nn.functional.smooth_l1_loss(pred,y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward();opt.step()
        if step==700 or step==1250:
            for group in opt.param_groups:group["lr"]*=.5
        if step%100==0:
            with torch.no_grad():val=float(torch.mean((net(xv)-yv)**2))
            if val<best:
                best=val
                torch.save({"model":net.state_dict(),"validation_mse":val,"training_frames":len(x),"step":step},
                           ROOT/"checkpoints/performer.pt")
            if step%400==0:print(step,round(val,4),flush=True)
    print("Held-out standardized MSE",best,"constant baseline",float(yv.square().mean()),flush=True)


if __name__=="__main__":
    main()

