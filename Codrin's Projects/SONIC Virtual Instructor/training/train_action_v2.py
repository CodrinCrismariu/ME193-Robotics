"""Train action diffusion v2 on the physics-filtered Kimodo v2 set (one GPU), then export the two ONNX stages.

    python -m training.train_action_v2 --data data/action-v2.npz --out checkpoints/action-v2
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from motion.action_diffusion_v2 import TEXT, ActionDiffusionV2, noise_level


class Cond(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, embedding):
        return self.net.condition(embedding)


class Denoise(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, t, condition):
        return self.net.clean(x, t, condition)  # always a clean estimate, whatever the network predicts


def export(net, out):
    net = net.float().cpu().eval()
    torch.onnx.export(Cond(net), (torch.zeros(1, TEXT),), out / "action2-cond.onnx", input_names=["embedding"],
                      output_names=["condition"], dynamic_axes={"embedding": {0: "b"}}, opset_version=17)
    steps, width, channels = net.config["steps"], net.config["width"], net.config.get("channels", 64)
    torch.onnx.export(Denoise(net), (torch.zeros(2, steps, channels), torch.ones(2), torch.zeros(2, width)),
                      out / "action2-denoise.onnx", input_names=["x", "t", "condition"], output_names=["clean"],
                      dynamic_axes={"x": {0: "b"}, "t": {0: "b"}, "condition": {0: "b"}}, opset_version=17)
    np.savez(out / "action2.npz", mean=net.mean.numpy(), scale=net.scale.numpy(), null=net.null.detach().numpy(),
             steps=steps, channels=channels, target=net.config.get("target", "tokens"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/action-v2.npz"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints/action-v2"))
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--drop", type=float, default=.10, help="caption dropout for classifier-free guidance")
    ap.add_argument("--target", choices=("motion", "tokens"), default="motion",
                    help="motion: 25 Hz kinematic frames tracked once (default); tokens: native SONIC tokens")
    ap.add_argument("--pred", choices=("x0", "v"), default="x0", help="network output: clean motion or v")
    ap.add_argument("--diff-weight", type=float, default=.20, help="weight of the frame-to-frame velocity loss")
    opt = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(193)
    # bf16 autocast only where the GPU has native bf16 (Ampere+); the small model trains fine in fp32 on V100s.
    fast_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    opt.out.mkdir(parents=True, exist_ok=True)
    d = np.load(opt.data)
    sources = d["sources"]
    # Hold out whole caption rows (every sample and mirror of a caption) to measure generalization to new wording.
    unique = np.unique(sources)
    held = np.random.default_rng(193).permutation(unique)[:max(1, len(unique) // 10)]
    valmask = np.isin(sources, held)
    tokens = torch.from_numpy(d[opt.target].astype(np.float32)).to(device)
    table = torch.from_numpy(d["embeddings"]).to(device)
    # Each take may carry several captions (teacher prompt + spoken aliases); sample one per example per step.
    aliases = torch.from_numpy(d["alias_matrix"] if "alias_matrix" in d.files else d["text_index"][:, None]).long().to(device)
    alias_count = (aliases >= 0).sum(1)
    train = torch.from_numpy(np.flatnonzero(~valmask)).to(device)
    val = torch.from_numpy(np.flatnonzero(valmask)).to(device)
    net = ActionDiffusionV2(steps=tokens.shape[1], channels=tokens.shape[2], target=opt.target, pred=opt.pred).to(device)
    net.mean.copy_(tokens[train].mean((0, 1), keepdim=True))
    net.scale.copy_(tokens[train].std((0, 1), keepdim=True).clamp_min(.10))
    normalized = (tokens - net.mean) / net.scale
    optim = torch.optim.AdamW(net.parameters(), lr=opt.lr, weight_decay=.01)
    print(json.dumps(dict(device=torch.cuda.get_device_name() if device == "cuda" else "cpu", job=os.getenv("SLURM_JOB_ID"),
                          params=sum(p.numel() for p in net.parameters()), train=len(train), val=len(val),
                          captions=len(d["captions"]), held_rows=len(held))), flush=True)

    def loss_for(split, g, train_mode):
        index = split[torch.randint(len(split), (opt.batch,), device=device, generator=g)]
        clean = normalized[index]
        column = (torch.rand(opt.batch, device=device, generator=g) * alias_count[index]).long()
        e = table[aliases[index, column]]
        if train_mode:
            e = F.normalize(e + .02 * torch.randn(e.shape, device=device, generator=g), dim=-1)
        cond = net.condition(e)
        if train_mode:
            drop = torch.rand(opt.batch, device=device, generator=g) < opt.drop
            cond = torch.where(drop[:, None], net.null[None].expand_as(cond), cond)
        t = torch.rand(opt.batch, device=device, generator=g)
        t = torch.where(torch.rand(opt.batch, device=device, generator=g) < .24, .90 + .098 * t, t)
        c, s = noise_level(t)
        noise = torch.randn(clean.shape, device=device, generator=g)
        noisy = c * clean + s * noise
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=fast_bf16):
            out = net.denoise(noisy, t, cond)
        out = out.float()
        if opt.pred == "v":
            main = F.mse_loss(out, c * noise - s * clean)
            estimate = c * noisy - s * out
        else:
            main = F.mse_loss(out, clean)
            estimate = out
        return main + opt.diff_weight * F.mse_loss(torch.diff(estimate, dim=1), torch.diff(clean, dim=1))

    g = torch.Generator(device=device).manual_seed(193)
    best, started = float("inf"), time.monotonic()
    for step in range(1, opt.steps + 1):
        portion = max(0, (step - 500) / max(1, opt.steps - 500))
        optim.param_groups[0]["lr"] = opt.lr * min(1, step / 500) * (.05 + .95 * (1 + math.cos(math.pi * portion)) / 2)
        net.train()
        loss = loss_for(train, g, True)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optim.step()
        if step == 1 or step % 500 == 0 or step == opt.steps:
            net.eval()
            vg = torch.Generator(device=device).manual_seed(5193)
            with torch.no_grad():
                value = float(np.mean([loss_for(val, vg, False).item() for _ in range(10)]))
            print(json.dumps(dict(step=step, train=round(loss.item(), 5), val=round(value, 5),
                                  seconds=round(time.monotonic() - started))), flush=True)
            if value < best:
                best = value
                torch.save(dict(model=net.state_dict(), config=net.config, step=step, val=value),
                           opt.out / "action-v2.pt")
    try:
        export(ActionDiffusionV2.load(opt.out / "action-v2.pt"), opt.out)
    except Exception as error:  # Export again on the laptop: python -c "...export(...)"
        print("ONNX export skipped:", error, flush=True)
    (opt.out / "train.json").write_text(json.dumps(dict(best_val=best, steps=opt.steps, data=str(opt.data))))
    print("exported", opt.out, "best val", best, flush=True)


if __name__ == "__main__":
    main()
