"""Conditional diffusion over synchronized SONIC tokens and explanatory upper-body poses."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from motion.action_diffusion import noise_level

WINDOW=64
TARGET=81
INPUT=394


def colored_noise(shape,device,rng):
    # A short temporal covariance matches the smoothness of physical body trajectories.
    white=torch.randn((shape[0],shape[1]+4,shape[2]),device=device,generator=rng)
    filt=(.15,.40,.69,.50,.24)
    return sum(a*white[:,j:j+shape[1]] for j,a in enumerate(filt))/math.sqrt(sum(a*a for a in filt))


class Residual(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.mix=nn.Conv1d(width,2*width,5,padding=2*dilation,dilation=dilation)
        self.condition=nn.Linear(width,2*width)
        self.project=nn.Linear(width,width)

    def forward(self,x,c):
        h=self.mix(self.norm(x).transpose(1,2)).transpose(1,2)+self.condition(c)
        a,b=h.chunk(2,dim=-1)
        return x+.45*self.project(a.tanh()*b.sigmoid())


class SpeechMotion(nn.Module):
    def __init__(self,width=160):
        super().__init__()
        self.config={"width":width}
        self.semantics=nn.Sequential(nn.Linear(384,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
        self.prosody=nn.Sequential(nn.Linear(10,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
        self.time=nn.Sequential(nn.Linear(32,width),nn.SiLU(),nn.Linear(width,width))
        self.project=nn.Linear(TARGET,width)
        self.blocks=nn.ModuleList(Residual(width,d) for d in (1,2,4,8,1,2,4,8))
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,TARGET))
        self.register_buffer("freq",torch.exp(torch.linspace(0,math.log(1000),16)))
        self.register_buffer("mean",torch.zeros(1,1,TARGET))
        self.register_buffer("scale",torch.ones(1,1,TARGET))
        self.register_buffer("fmean",torch.zeros(1,1,INPUT))
        self.register_buffer("fscale",torch.ones(1,1,INPUT))

    def condition(self,features):
        f=((features-self.fmean)/self.fscale).clamp(-6,6)
        return self.semantics(f[:,:,:384])+self.prosody(f[:,:,384:])

    def velocity(self,noisy,t,condition):
        angles=t[:,None]*self.freq
        code=condition+self.time(torch.cat([angles.sin(),angles.cos()],-1))[:,None]
        x=self.project(noisy)+code
        for layer in self.blocks:
            x=layer(x,code)
        return self.out(x)

    @classmethod
    def load(cls,path):
        payload=torch.load(path,map_location="cpu",weights_only=True)
        net=cls(**payload["config"])
        net.load_state_dict(payload["model"])
        return net.eval()

    @torch.inference_mode()
    def generate(self,features,seed,steps=32,guidance=1.7):
        f=torch.as_tensor(features,dtype=torch.float32)[None]
        condition=self.condition(f)
        rng=torch.Generator(device=f.device).manual_seed(seed)
        x=colored_noise((1,len(features),TARGET),f.device,rng)
        times=torch.linspace(.998,.002,steps+1)
        for t,u in zip(times[:-1],times[1:]):
            c,s=noise_level(t[None])
            cn,sn=noise_level(u[None])
            vel,null=self.velocity(torch.cat([x,x]),t.expand(2),
                                   torch.cat([condition,torch.zeros_like(condition)])).chunk(2)
            vel=null+guidance*(vel-null)
            clean=c*x-s*vel
            noise=s*x+c*vel
            x=cn*clean+sn*noise
        result=((x*self.scale)+self.mean)[0].numpy()
        return result[:,:64].clip(-1,15/16),result[:,64:]

