"""Continuous avatar neck and finger articulation learned from motion capture."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from torch import nn
from motion.speech_features import RATE,acoustic,waveform

ROOT=Path(__file__).resolve().parents[1]
OFFSETS=np.array([-5,-2,0,2,5])
FEATURES=41
CHANNELS=33
DIGITS=("index","middle","little","ring","thumb")


def design(joints,prosody):
    upper=np.asarray(joints,dtype=np.float32)
    velocity=np.gradient(gaussian_filter1d(upper,.85,axis=0),axis=0)*RATE
    f=np.c_[upper,velocity,prosody[:,:7]]
    frames=np.arange(len(f))[:,None]+OFFSETS
    return f[frames.clip(0,len(f)-1)].reshape(len(f),-1).astype(np.float32)


class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        width=len(OFFSETS)*FEATURES
        self.net=nn.Sequential(nn.Linear(width,160),nn.SiLU(),nn.Linear(160,96),nn.SiLU(),nn.Linear(96,CHANNELS))
        self.register_buffer("center",torch.zeros(width))
        self.register_buffer("scale",torch.ones(width))
        self.register_buffer("baseline",torch.zeros(CHANNELS))
        self.register_buffer("amplitude",torch.ones(CHANNELS))

    def forward(self,x):
        return self.net(((x-self.center)/self.scale).clamp(-4,4))

    @torch.inference_mode()
    def animate(self,poses,voice,behavior):
        from motion.sonic import FPS
        times=np.arange(max(2,int(np.ceil(len(poses)/FPS*RATE))))/RATE
        idx=np.rint(times*FPS).astype(int).clip(0,len(poses)-1)
        acoustic_frames=acoustic(waveform(voice),times,[]) if voice is not None else np.zeros((len(times),10))
        x=design(poses[idx,19:36],acoustic_frames)
        y=(self(torch.from_numpy(x))*self.amplitude+self.baseline).numpy()
        if behavior=="stand quietly":
            y[:]=self.baseline.numpy()
        y=gaussian_filter1d(y,.9,axis=0,mode="nearest")
        t=np.arange(len(poses))/FPS
        return np.stack([np.interp(t,times,v) for v in y.T],axis=1)

    @classmethod
    def load(cls):
        m=cls()
        m.load_state_dict(torch.load(ROOT/"checkpoints/performer.pt",map_location="cpu",weights_only=True)["model"])
        return m.eval()

