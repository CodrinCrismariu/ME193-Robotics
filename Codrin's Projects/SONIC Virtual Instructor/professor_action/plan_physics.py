"""Teach the diffusion sampler to prefer language-matched motions that survive SONIC physics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import mujoco
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from head_display.action_plan import interpolate
from professor_action.token_model import Codec,nearest
from sonic import ASSETS,ROOT,body_metrics,rollout,session

def outcomes(sim,q):
    q=q[::3].astype("f8");q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1,keepdims=True)
    m=body_metrics(sim,q);w=m["local"][:,4:6]-m["local"][:,2:4]
    c,s=np.cos(m["yaw"][0]),np.sin(m["yaw"][0])
    root=(q[:,:2]-q[0,:2])@np.array([[c,-s],[s,c]])
    pos=np.column_stack([root,q[:,2],m["pitch"],m["yaw"]-m["yaw"][0],w.reshape(len(q),6)])
    features=[]
    for window in np.array_split(pos,3):
        features.extend([np.quantile(window,.1,axis=0),np.quantile(window,.9,axis=0),window[-1]])
    return np.concatenate(features).astype("f4")

shared=None
def worker(i):
    global shared
    if shared is None:
        torch.set_num_threads(1);threadpool_limits(1)
        folder=ROOT/"data/professor-action/diffusion-plans"
        d=np.load(folder/"train.npz");pca=np.load(folder/"basis.npz")
        ck=torch.load(ROOT/"checkpoints/professor-action/action-final/action.pt",weights_only=True,map_location="cpu")
        codec=Codec(ck["vocab"]);codec.load_state_dict(ck["codec"]);codec.eval()
        sim=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
        shared=(sim,session("model_decoder"),codec,d["code"],d["labels"],d["lengths"],pca["basis"],pca["scale"],pca["mean"],
                sorted((ROOT/"data/professor-action/kimodo-validated").glob("*.npz")))
    sim,dec,codec,codes,labels,lengths,basis,scale,mean,files=shared
    with np.load(files[i]) as source:target=outcomes(sim,source["pose"])
    rng=np.random.default_rng(786+i);result=[];ix=np.flatnonzero(labels==labels[i])
    for j in range(5):
        mix=0 if j==0 else rng.uniform(.05,.72)
        z=(1-mix)*codes[i]+mix*codes[rng.choice(ix)]
        if j>1:z=z*rng.uniform(.85,1.2)+rng.normal(0,.18 if j==2 else .42,len(z))
        path=interpolate(((z*scale)@basis+mean).reshape(72,-1),int(lengths[i]))
        with torch.no_grad():
            path=torch.from_numpy(path);a=nearest(path,codec.c0);b=nearest(path-codec.c0[a],codec.c1)
            frames=codec(torch.stack([a,b],1)).reshape(-1,64).mul(16).round().clamp(-16,15).div(16).numpy()
        q=rollout(frames,sim,dec);result.append((z.astype("f4"),outcomes(sim,q)))
    return i,target,result

def collect(path,workers):
    with np.load(ROOT/"data/professor-action/diffusion-plans/train.npz") as d:labels=d["labels"]
    sources=[];samples=[];values=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,target,results in pool.map(worker,range(len(labels)),chunksize=3):
            sources.append(target)
            for z,metrics in results:samples.append(z);values.append(metrics)
    np.savez_compressed(path,source=sources,labels=labels,states=samples,outcomes=values)

class PhysicsVerifier(nn.Module):
    def __init__(self,n_features,targets):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(128,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,192),nn.SiLU(),nn.Linear(192,n_features))
        self.register_buffer("targets",targets)
    def forward(self,z,prob):
        predicted=self.net(z);goal=prob@self.targets
        return (predicted-goal).abs().mean(-1)

def train(path,out):
    torch.manual_seed(723);torch.set_num_threads(3)
    with np.load(path) as d:s,l,x,y=(d[k] for k in ("source","labels","states","outcomes"))
    # Scale axes by their observed spread across the original teacher. The median limits outlier influence.
    offset=np.median(s,axis=0);scale=np.maximum(np.std(s,axis=0),.045)
    targets=np.zeros((l.max()+1,s.shape[1]),"f4")
    for label in np.unique(l):targets[label]=(np.median(s[l==label],axis=0)-offset)/scale
    model=PhysicsVerifier(y.shape[1],torch.from_numpy(targets));opt=torch.optim.AdamW(model.parameters(),lr=.0008)
    X=torch.from_numpy(x);Y=torch.from_numpy(np.clip((y-offset)/scale,-12,12).astype("f4"))
    # Hold back whole source trajectories, including all of their augmented samples, for the diagnostic.
    train=torch.from_numpy(np.flatnonzero(np.repeat(np.arange(len(l))%10!=0,len(x)//len(l))))
    held=torch.from_numpy(np.flatnonzero(np.repeat(np.arange(len(l))%10==0,len(x)//len(l))))
    for step in range(1900):
        use=train if step<1400 else torch.arange(len(X))
        i=use[torch.randint(len(use),(112,))]
        loss=nn.functional.smooth_l1_loss(model.net(X[i]),Y[i]);opt.zero_grad();loss.backward();opt.step()
        if step==1399:
            with torch.no_grad():print("held teacher normalized MAE",float((model.net(X[held])-Y[held]).abs().mean()),flush=True)
    torch.save(dict(state=model.state_dict(),dimensions=Y.shape[1],labels=len(targets)),out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--samples",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    if not a.samples.exists():collect(a.samples,a.workers)
    train(a.samples,a.out)

