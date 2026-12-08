"""Condition next-token logits on a trajectory sampled by the text diffusion prior."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch
from professor_action.token_model import ActionLM,Codec,SampledInference,CONTEXT

class Guided(SampledInference):
    @staticmethod
    def combine(logits,target,centers,guide):
        distance=(centers[None]-target[:,None]).square().sum(-1)
        closest=torch.topk(distance,k=4,largest=False).values
        relative=(distance-closest[:,:1])/(closest[:,-1:]-closest[:,:1]).clamp_min(.015)
        return logits-20*guide*relative
    def forward(self,features,prompt,history,valid,noise,plan,guide):
        x=self.policy.context(features,prompt,history,valid)[:,-1]
        a=self.select(self.combine(self.policy.first(x),plan,self.codec.c0,guide),noise[:,0])
        b_logits=self.policy.second(x+self.policy.coarse(a))
        b=self.select(self.combine(b_logits,plan-self.codec.c0[a],self.codec.c1,guide),noise[:,1])
        ids=torch.stack([a,b],dim=-1)
        frames=torch.clamp(torch.round(16*self.codec(ids)),-16,15)/16
        remaining=torch.nn.functional.softplus(self.policy.remaining(x)).squeeze(-1)
        return ids,frames,remaining

def export(base,out):
    out.mkdir(exist_ok=True,parents=True);blob=torch.load(base/"action.pt",weights_only=True,map_location="cpu")
    k=blob["vocab"];policy=ActionLM(k,clock=True);policy.load_state_dict(blob["policy"])
    codec=Codec(k);codec.load_state_dict(blob["codec"]);m=Guided(policy,codec).eval()
    args=(torch.zeros(1,CONTEXT,395),torch.zeros(1,384),torch.zeros(1,CONTEXT,2,dtype=torch.long),
          torch.ones(1,CONTEXT,dtype=torch.bool),torch.zeros(1,2,k),torch.zeros(1,48),torch.zeros(1,1))
    torch.onnx.export(m,args,str(out/"action-tokens.onnx"),opset_version=17,
        input_names=["features","prompt","history","valid","noise","plan","guide"],output_names=["ids","frames","remaining"],
        **({"dynamo":False} if "dynamo" in __import__("inspect").signature(torch.onnx.export).parameters else {}))
    shutil.copyfile(base/"action-config.npz",out/"action-config.npz")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--base",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();export(a.base,a.out)

