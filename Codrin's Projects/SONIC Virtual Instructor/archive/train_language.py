"""GPU training for next-token pretraining and masked instruction tuning."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from language import Config, LanguageModel

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["pretrain", "sft"])
    parser.add_argument("--steps", type=int)
    parser.add_argument("--size", choices=["main","small"], default="main")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    gpu = not args.cpu
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("Training requires the allocated GPU. Use --cpu explicitly for a local smoke test.")
    device = "cuda" if gpu else "cpu"
    torch.manual_seed(193)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    dtype = torch.bfloat16 if gpu and torch.cuda.is_bf16_supported() else torch.float32
    amp = lambda: torch.autocast(device, dtype=dtype) if dtype != torch.float32 else nullcontext()
    pretrain = args.phase == "pretrain"
    steps = args.steps or (3500 if pretrain else 1800)
    checkpoint = ROOT/"checkpoints"
    if args.size=="small":
        checkpoint = checkpoint/"small"
    checkpoint.mkdir(exist_ok=True,parents=True)
    data = ROOT/"data"
    if pretrain:
        cfg = Config(vocab=json.loads((data/"pretrain.json").read_text())["vocab"])
        if args.size=="small":
            cfg = Config(vocab=cfg.vocab,width=160,heads=5,layers=4)
        model = LanguageModel(cfg).to(device)
        corpus = np.memmap(data/"pretrain.u16", mode="r", dtype="<u2")
        train_len = len(corpus) - min(70000, len(corpus)//12)
        def batch(validation=False):
            rng = val_rng if validation else train_rng
            low, high = (train_len, len(corpus)) if validation else (0, train_len)
            starts = rng.integers(low, high - cfg.context - 1, args.batch)
            tokens = torch.from_numpy(corpus[starts[:, None] + np.arange(cfg.context + 1)].astype(np.int64)).to(device)
            return tokens[:, :-1], tokens[:, 1:]
    else:
        model = LanguageModel.load(checkpoint/"pretrain.pt", device)
        dataset = np.load(data/"sft.npz")
        split = {k: torch.from_numpy(dataset[k].astype(np.int64)).to(device) for k in dataset.files}
        def batch(validation=False):
            prefix = "val" if validation else "train"
            sample = torch.randint(split[prefix+"_ids"].shape[0], (args.batch,), device=device)
            return split[prefix+"_ids"][sample], split[prefix+"_labels"][sample]
    train_rng, val_rng = np.random.default_rng(193), np.random.default_rng(501)
    peak = 0.0007 if pretrain else 0.00035
    opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=.05, fused=gpu)
    print(json.dumps({"phase": args.phase, "steps": steps, "parameters": sum(p.numel() for p in model.parameters()),
                      "device": torch.cuda.get_device_name(0) if gpu else "cpu", "job": os.getenv("SLURM_JOB_ID")}), flush=True)
    best = float("inf")
    started = time.monotonic()
    for step in range(1, steps+1):
        warmup = min(100, int(steps*.1))
        frac = max(0, (step-warmup) / max(1, steps-warmup))
        lr = peak * min(1, step/max(1,warmup)) * (0.12 + .88 * (1+math.cos(math.pi*frac))/2)
        opt.param_groups[0]["lr"] = lr
        model.train()
        x,y = batch()
        with amp():
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0,1), y.flatten(), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        if step == 1 or step % 100 == 0 or step == steps:
            model.eval()
            losses = []
            with torch.no_grad(), amp():
                for _ in range(4):
                    x,y = batch(True)
                    losses.append(F.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-100).item())
            value = float(np.mean(losses))
            print(json.dumps({"step":step,"train":round(loss.item(),4),"val":round(value,4),"seconds":round(time.monotonic()-started)}),flush=True)
            if value < best:
                best = value
                payload = {**model.snapshot(), "step":step,"val":best,"phase":args.phase,
                           "slurm_job":os.getenv("SLURM_JOB_ID") or "", "device":torch.cuda.get_device_name(0) if gpu else "cpu"}
                dest = checkpoint/(args.phase+".pt")
                torch.save(payload, dest.with_suffix(".tmp"))
                dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    main()
