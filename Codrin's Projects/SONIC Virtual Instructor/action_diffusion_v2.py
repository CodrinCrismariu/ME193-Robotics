"""Action diffusion v2: 4 s of motion from a MiniLM sentence embedding, with classifier-free guidance.

Target "motion" (default since 2026-12-07): 100 kinematic frames at 25 Hz (head_display.motion_features), tracked
once by SONIC. Target "tokens": 50 native SONIC tokens (needs a rollout, which damps fast repeats).

Differences from v1 (action_diffusion.py): the caption goes through the frozen all-MiniLM-L6-v2 sentence
embedding instead of a bag of learned word ids, there is a learned "no caption" condition for guidance, and the
training set is the physics-filtered Kimodo v2 teacher takes (all demo actions, both hands).
"""
import math

import torch
from torch import nn

TEXT = 384


def noise_level(t):
    angle = ((t + .008) / 1.008 * (math.pi / 2)).clamp(0, math.pi / 2)
    return torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]


class ActionDiffusionV2(nn.Module):
    def __init__(self, width=256, steps=50, layers=6, heads=8, channels=64, target="tokens", pred="x0"):
        super().__init__()
        self.config = dict(width=width, steps=steps, layers=layers, heads=heads, channels=channels, target=target,
                           pred=pred)
        self.text = nn.Sequential(nn.Linear(TEXT, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, width))
        self.null = nn.Parameter(torch.zeros(width))
        self.time = nn.Sequential(nn.Linear(32, width), nn.SiLU(), nn.Linear(width, width))
        self.input = nn.Linear(channels, width)
        self.position = nn.Parameter(torch.randn(steps, width) * .025)
        self.film = nn.ModuleList(nn.Linear(width, 2 * width) for _ in range(layers))
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(width, heads, 3 * width, dropout=0, activation="gelu",
                                                               batch_first=True, norm_first=True) for _ in range(layers))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels))
        self.register_buffer("mean", torch.zeros(1, 1, channels))
        self.register_buffer("scale", torch.ones(1, 1, channels))
        self.register_buffer("time_freq", torch.exp(torch.linspace(0, math.log(1000), 16)))
        for f in self.film:
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)

    def condition(self, embedding):
        return self.text(embedding)

    def denoise(self, noisy, t, condition):
        angles = (t[:, None] * self.time_freq[None]).to(noisy.dtype)
        code = condition + self.time(torch.cat([angles.sin(), angles.cos()], -1))
        h = self.input(noisy) + self.position[None] + code[:, None]
        for film, layer in zip(self.film, self.layers):
            gain, shift = film(code).chunk(2, -1)
            h = layer(h * (1 + gain[:, None]) + shift[:, None])
        return self.output(h)

    def clean(self, noisy, t, condition):
        """Clean-motion estimate. With v-prediction the network predicts v = c*noise - s*clean, which keeps fast
        repeats (wave sweeps) sharper than predicting the clean motion directly."""
        out = self.denoise(noisy, t, condition)
        if self.config.get("pred", "x0") == "v":
            c, s = noise_level(t)
            return c * noisy - s * out
        return out

    @classmethod
    def load(cls, path, device="cpu"):
        payload = torch.load(path, map_location=device, weights_only=True)
        model = cls(**payload["config"]).to(device)
        model.load_state_dict(payload["model"])
        return model.eval()

    @torch.inference_mode()
    def sample(self, embedding, n=1, guidance=2.0, iterations=18, generator=None):
        """DDIM from noise, x0-prediction with classifier-free guidance. Returns native tokens [n, steps, 64]."""
        device = self.mean.device
        cond = self.condition(torch.as_tensor(embedding, device=device).reshape(1, -1)).expand(n, -1)
        null = self.null[None].expand(n, -1)
        x = torch.randn((n, self.config["steps"], self.config["channels"]), generator=generator, device=device)
        schedule = torch.linspace(.998, .006, iterations + 1, device=device)
        for current, following in zip(schedule[:-1], schedule[1:]):
            t = current.expand(2 * n)
            both = self.clean(torch.cat([x, x]), t, torch.cat([cond, null]))
            clean = both[n:] + guidance * (both[:n] - both[n:])
            c, s = noise_level(current[None])
            cn, sn = noise_level(following[None])
            x = cn * clean + sn * (x - c * clean) / s.clamp_min(.001)
        out = clean * self.scale + self.mean
        return out.clamp(-1, 15 / 16) if self.config["target"] == "tokens" else out
