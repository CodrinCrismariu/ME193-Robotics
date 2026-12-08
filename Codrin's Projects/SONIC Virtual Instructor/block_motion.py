"""Conditional diffusion over the next four co-speech latents, with an explicit history."""
import math
import torch
from torch import nn

PAST=8
BLOCK=4
FEATURES=395
CHANNELS=81


class BlockMotion(nn.Module):
    def __init__(self, width=192, channels=CHANNELS):
        super().__init__()
        self.width=width
        self.channels=channels
        self.feature=nn.Sequential(nn.Linear(FEATURES,64),nn.LayerNorm(64),nn.SiLU())
        self.history=nn.Sequential(nn.Linear(self.channels,64),nn.LayerNorm(64),nn.SiLU())
        self.context=nn.Sequential(nn.Linear((PAST+BLOCK)*64+PAST*64,width),nn.LayerNorm(width),nn.SiLU())
        self.continuation=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,BLOCK*self.channels))
        self.voicing=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,BLOCK))
        self.input=nn.Linear(BLOCK*self.channels+width+32,width)
        self.layers=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),
                                                nn.SiLU(),nn.Linear(width*2,width)) for _ in range(4))
        self.output=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,BLOCK*self.channels))
        self.register_buffer("frequencies",torch.exp(torch.linspace(0,math.log(1000),16)))
        for name,count,initial in [('mean',self.channels,0),('scale',self.channels,1),('fmean',FEATURES,0),('fscale',FEATURES,1)]:
            self.register_buffer(name,torch.full((count,),float(initial)))

    def condition(self,features,history):
        features=torch.clamp((features-self.fmean)/self.fscale,-7,7)
        return self.context(torch.cat((self.feature(features).flatten(1),self.history(history).flatten(1)),1))

    def heads(self,features,history):
        context=self.condition(features,history)
        # Learn a continuation from the observed speaker's past motion, including
        # the follow-through after a word ends, and how much variation speech calls for.
        continuation=history[:,-1:]+self.continuation(context).reshape(-1,BLOCK,self.channels)
        return context,continuation,self.voicing(context).sigmoid()[:,:,None]

    def forward(self,noisy,time,condition):
        angle=time[:,None]*self.frequencies
        h=self.input(torch.cat((noisy.flatten(1),condition,angle.sin(),angle.cos()),1))
        for layer in self.layers:h=h+.5*layer(h)
        return self.output(h).reshape(-1,BLOCK,self.channels)

