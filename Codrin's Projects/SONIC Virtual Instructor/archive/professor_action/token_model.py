"""A two-stage residual motion vocabulary and causal text-to-SONIC action transformer."""
import torch
from torch import nn
import torch.nn.functional as F

CONTEXT=32
WIDTH=128
def nearest(x,centers):
    return (centers.square().sum(1)[None]-2*x@centers.T).argmin(1)

class Codec(nn.Module):
    def __init__(self,k=256,dim=48):
        super().__init__()
        self.register_buffer("mean",torch.zeros(256))
        self.register_buffer("basis",torch.zeros(256,dim))
        self.register_buffer("c0",torch.zeros(k,dim))
        self.register_buffer("c1",torch.zeros(k,dim))
        self.residual=nn.Sequential(nn.Linear(dim,128),nn.SiLU(),nn.Linear(128,256))
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
    def encode(self,frames):
        shape=frames.shape[:-2]
        x=(frames.reshape(-1,256)-self.mean)@self.basis
        i=nearest(x,self.c0);j=nearest(x-self.c0[i],self.c1)
        return torch.stack([i,j],-1).reshape(*shape,2)
    def forward(self,ids):
        x=self.c0[ids[...,0]]+self.c1[ids[...,1]]
        return (x@self.basis.T+self.mean+self.residual(x)).reshape(*ids.shape[:-1],4,64)
    @torch.no_grad()
    def fit(self,x,iters=20):
        x=x.reshape(-1,256)
        self.mean.copy_(x.mean(0))
        _,_,basis=torch.pca_lowrank(x-self.mean,q=self.basis.shape[1],center=False,niter=3)
        self.basis.copy_(basis)
        z=(x-self.mean)@basis
        for book in (self.c0,self.c1):
            book.copy_(z[torch.randperm(len(z),device=z.device)[:len(book)]])
            for _ in range(iters):
                ids=torch.cat([nearest(a,book) for a in z.split(2048)])
                counts=torch.bincount(ids,minlength=len(book))
                sums=torch.zeros_like(book).index_add_(0,ids,z)
                empty=counts==0
                book.copy_(sums/counts.clamp_min(1)[:,None])
                book[empty]=z[torch.randint(len(z),(int(empty.sum()),),device=z.device)]
            z=z-book[torch.cat([nearest(a,book) for a in z.split(2048)])]

class ActionLM(nn.Module):
    def __init__(self,k=256,dim=WIDTH,clock=False):
        super().__init__()
        self.k=k
        self.speech=nn.Linear(395 if clock else 394,dim)
        self.prompt=nn.Linear(384,dim,bias=False)
        self.elapsed=nn.Embedding(151,dim) if clock else None
        self.remaining=nn.Linear(dim,1) if clock else None
        self.coarse=nn.Embedding(k+1,dim);self.fine=nn.Embedding(k+1,dim)
        self.register_buffer("causal",torch.tril(torch.ones(CONTEXT,CONTEXT,dtype=torch.bool)),persistent=False)
        self.register_buffer("diagonal",torch.eye(CONTEXT,dtype=torch.bool),persistent=False)
        self.position_embedding=nn.Embedding(CONTEXT,dim)
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(dim,4,3*dim,.08,batch_first=True,
                                                      activation="gelu",norm_first=True) for _ in range(3))
        self.norm=nn.LayerNorm(dim);self.first=nn.Linear(dim,k)
        self.second=nn.Sequential(nn.Linear(dim,dim),nn.SiLU(),nn.Linear(dim,k))
    def context(self,features,prompt,history,valid):
        length=features.shape[1]
        x=self.speech(features)+self.prompt(prompt)[:,None]+self.coarse(history[...,0])+self.fine(history[...,1])
        if self.elapsed is not None:
            # Unit-normalized language embeddings otherwise contribute far less variance
            # than the motion embeddings. The elapsed clock disambiguates ordered actions.
            x=x+11*self.prompt(prompt)[:,None]
            x=x+.65*self.elapsed(torch.round(50*features[...,-1]).long().clamp(0,150))
        # A fixed left-padded window uses positions relative to the oldest valid frame.
        pos=(valid.long().cumsum(1)-1).clamp_min(0)
        x=x+self.position_embedding(pos)
        # A padded query attends only to itself, preventing softmax of an all-masked row.
        allowed=self.causal[None,:length,:length] & valid[:,None,:]
        allowed=allowed | self.diagonal[None,:length,:length]
        mask=(~allowed).repeat_interleave(4,dim=0)
        for layer in self.layers:x=layer(x,src_mask=mask)
        return self.norm(x)
    def logits(self,features,prompt,history,valid,target):
        x=self.context(features,prompt,history,valid)
        return self.first(x),self.second(x+self.coarse(target[...,0])),(F.softplus(self.remaining(x)).squeeze(-1) if self.remaining is not None else None)
    def forward(self,features,prompt,history,valid):
        x=self.context(features,prompt,history,valid)[:,-1]
        a=self.first(x).argmax(dim=-1)
        b=self.second(x+self.coarse(a)).argmax(dim=-1)
        return torch.stack([a,b],dim=-1)

class Inference(nn.Module):
    def __init__(self,policy,codec):
        super().__init__();self.policy=policy;self.codec=codec
    def forward(self,features,prompt,history,valid):
        ids=self.policy(features,prompt,history,valid)
        frames=torch.clamp(torch.round(16*self.codec(ids)),-16,15)/16
        return ids,frames


class SampledInference(nn.Module):
    def __init__(self,policy,codec):
        super().__init__()
        self.policy=policy;self.codec=codec
    @staticmethod
    def select(logits,noise):
        top=torch.topk(logits,8,dim=-1).values[:,-1:]
        return (logits.masked_fill(logits<top,-1.e4)+noise).argmax(dim=-1)
    def forward(self,features,prompt,history,valid,noise):
        x=self.policy.context(features,prompt,history,valid)[:,-1]
        a=self.select(self.policy.first(x),noise[:,0])
        b=self.select(self.policy.second(x+self.policy.coarse(a)),noise[:,1])
        ids=torch.stack([a,b],dim=-1)
        frames=torch.clamp(torch.round(16*self.codec(ids)),-16,15)/16
        if self.policy.remaining is not None:return ids,frames,F.softplus(self.policy.remaining(x)).squeeze(-1)
        return ids,frames
