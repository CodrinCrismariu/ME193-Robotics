"""Text-conditioned trajectory diffusion in the frozen SONIC encoder's 64-D token space."""
import math
import numpy as np
import torch
from torch import nn


def noise_level(t):
    angle = ((t + .008) / 1.008 * (math.pi / 2)).clamp(0, math.pi / 2)
    return torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]


class ActionDiffusion(nn.Module):
    def __init__(self, vocab=4096, width=160, steps=50, layers=4):
        super().__init__()
        self.config = dict(vocab=vocab,width=width,steps=steps,layers=layers)
        self.words = nn.Embedding(vocab,width,padding_idx=0)
        self.text = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,width), nn.SiLU(), nn.Linear(width,width))
        self.time = nn.Sequential(nn.Linear(32,width),nn.SiLU(),nn.Linear(width,width))
        self.input = nn.Linear(64,width)
        self.position = nn.Parameter(torch.randn(steps,width)*.025)
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(width,5,3*width,dropout=0,
                                    activation="gelu",batch_first=True,norm_first=True) for _ in range(layers))
        self.output = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64))
        self.register_buffer("mean",torch.zeros(1,1,64))
        self.register_buffer("scale",torch.ones(1,1,64))
        self.register_buffer("time_freq",torch.exp(torch.linspace(0,math.log(1000),16)))

    def condition(self, ids):
        mask = ids.ne(0).unsqueeze(-1)
        pooled = (self.words(ids)*mask).sum(1)/mask.sum(1).clamp_min(1).sqrt()
        return self.text(pooled)

    def denoise(self, noisy, t, condition):
        angles = (t[:,None] * self.time_freq[None]).to(noisy.dtype)
        code = condition + self.time(torch.cat([angles.sin(),angles.cos()],-1))
        h = self.input(noisy) + self.position[None] + code[:,None]
        for layer in self.layers:
            h = layer(h)
        return self.output(h)

    @classmethod
    def load(cls,path,device="cpu"):
        payload=torch.load(path,map_location=device,weights_only=True)
        model=cls(**payload["config"]).to(device)
        model.load_state_dict(payload["model"])
        return model.eval()

    @torch.inference_mode()
    def sample(self, tokenizer, caption, seed=193, iterations=18):
        """Deterministic DDIM given the seed. No training poses or labels needed."""
        device=self.mean.device
        ids=tokenizer.encode(caption.strip().casefold()).ids
        if not ids:
            raise ValueError("The language model produced an empty motion description.")
        condition=self.condition(torch.tensor([ids],device=device))
        rng=torch.Generator(device=device).manual_seed(seed)
        x=torch.randn((1,self.config["steps"],64),generator=rng,device=device)
        schedule=torch.linspace(.998,.006,iterations+1,device=device)
        for current,following in zip(schedule[:-1],schedule[1:]):
            c,s=noise_level(current[None])
            cn,sn=noise_level(following[None])
            clean=self.denoise(x,current[None],condition)
            epsilon=(x-c*clean)/s.clamp_min(.001)
            x=cn*clean+sn*epsilon
        native=(self.denoise(x,schedule[-1:],condition)*self.scale+self.mean)[0]
        return native.cpu().numpy().clip(-1,15/16)


def control_tokens(sample, stride=4):
    """Interpolate model outputs at 50 Hz and project onto the native FSQ lattice."""
    ticks=np.arange(len(sample)*stride)
    times=np.arange(len(sample))*stride
    sequence=np.stack([np.interp(ticks,times,channel) for channel in sample.T],axis=-1)
    return (np.rint(16*sequence).clip(-16,15)/16).astype(np.float32)

