"""Fit a text-conditioned diffusion prior and a separate learned candidate verifier."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class PlanNet(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.caption=nn.Sequential(nn.Linear(896,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.10),nn.Linear(256,classes+1))
        self.context=nn.Embedding(classes+1,128)
        self.denoise=nn.Sequential(nn.Linear(128+128+32,512),nn.LayerNorm(512),nn.SiLU(),
                                   nn.Linear(512,512),nn.SiLU(),nn.Linear(512,128))
        self.verify=nn.Sequential(nn.Linear(128,192),nn.SiLU(),nn.Linear(192,classes+1))
        self.duration=nn.Sequential(nn.Linear(128,96),nn.SiLU(),nn.Linear(96,1))
        self.register_buffer("freq",torch.arange(1,17)[None]*math.pi)
    def noise(self,state,time,prob):
        ctx=prob@self.context.weight
        angles=time*self.freq
        pred=self.denoise(torch.cat([state,ctx,angles.sin(),angles.cos()],-1))
        return pred,48+self.duration(ctx)
    def forward(self,text,state,time):
        logits=self.caption(text)
        probs=logits.softmax(-1)
        # The diffusion model learned discrete caption modes. Preserve the selected
        # handedness and sequence when the wording sits between two classes.
        modes=(logits*4).softmax(-1)
        goal,length=self.noise(state,time,modes)
        score=(modes*self.verify(state).softmax(-1)).sum(-1)
        if hasattr(self,"physics"):
            score=.08*score-self.physics(state,modes)
        return goal,1-probs[:,0],score,length

def run(a):
    torch.set_num_threads(3);torch.manual_seed(193);device=a.device
    a.out.mkdir(parents=True,exist_ok=True)
    with np.load(a.data/"train.npz") as d:
        code,labels,lens,parents,text,neg=[torch.as_tensor(d[k],device=device) for k in ("code","labels","lengths","parents","text","negative")]
    labels=labels.long();parents=parents.long();lens=lens.float();classes=int(labels.max());m=PlanNet(classes).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.001)
    times=torch.arange(80,device=device)
    angles=((times+1)/81+.008)/1.008*math.pi/2
    alpha=angles.cos().square().clamp(.0005,.999)
    for k in range(a.steps):
        n=112;j=torch.randint(len(text),(n,),device=device);ix=parents[j]
        y=code[ix];category=labels[ix]
        jitter=torch.randn_like(y)*.015
        t=torch.randint(80,(n,),device=device)
        noisy=alpha[t,None].sqrt()*(y+jitter)+(1-alpha[t,None]).sqrt()*torch.randn_like(y)
        conditioned=text[j]+.006*torch.randn_like(text[j])
        negatives=neg[torch.randint(len(neg),(n//3,),device=device)]
        logits=m.caption(torch.cat([conditioned,negatives]))
        semantics=F.cross_entropy(logits,torch.cat([category,torch.zeros(len(negatives),dtype=torch.long,device=device)]))
        prob=logits[:n].softmax(-1)
        guide=torch.where(torch.rand((n,1),device=device)<.55,F.one_hot(category,classes+1).float(),prob)
        pred,duration=m.noise(noisy,t[:,None].float()/79,guide)
        diff=(pred-y).square().mean()
        verify=F.cross_entropy(m.verify(y+.08*torch.randn_like(y)),category)
        loss=diff+.45*semantics+.18*verify+.05*F.smooth_l1_loss(duration[:,0]/5,lens[ix]/5)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
        if k==a.steps*3//4:
            for pg in opt.param_groups:pg["lr"]*=.35
        if k%500==0:print(k,float(diff.detach()),float(semantics.detach()),flush=True)
    ck={"weights":m.cpu().state_dict(),"classes":classes,"alpha":alpha.cpu(),"steps":a.steps}
    torch.save(ck,a.out/"plan.pt")
    if not a.weights_only:export(a.data,a.out)
def export(data,out):
    b=torch.load(out/"plan.pt",map_location="cpu",weights_only=True);model=PlanNet(b["classes"]);model.load_state_dict(b["weights"]);model.eval()
    if (out/"physics.pt").is_file():
        from professor_action.plan_physics import PhysicsVerifier
        validator=torch.load(out/"physics.pt",map_location="cpu",weights_only=True)
        model.physics=PhysicsVerifier(validator["dimensions"],torch.zeros(validator["labels"],validator["dimensions"]))
        model.physics.load_state_dict(validator["state"]);model.physics.eval()
    with np.load(data/"basis.npz") as d:
        np.savez_compressed(out/"action-plan.npz",**dict(d),alpha=b["alpha"].numpy(),threshold=.55)
    dummy=(torch.zeros(6,896),torch.zeros(6,128),torch.zeros(6,1))
    torch.onnx.export(model,dummy,str(out/"action-plan.onnx"),opset_version=17,
        input_names=["text","state","time"],output_names=["clean","activity","score","length"],
        dynamic_axes={k:{0:"samples"} for k in ("text","state","time","clean","activity","score","length")},
        **({"dynamo":False} if "dynamo" in __import__("inspect").signature(torch.onnx.export).parameters else {}))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cpu");p.add_argument("--steps",type=int,default=5400)
    p.add_argument("--weights-only",action="store_true");a=p.parse_args();run(a)

