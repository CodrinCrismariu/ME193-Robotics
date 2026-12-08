"""Warm-start the archived full-body worker on measured pauses and release."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from block_motion import BLOCK, PAST, BlockMotion
from professor_action.kimodo_cospeech import digest, write


TRANSITION = 5
TAIL = 16
SEED = 193
PRE = np.arange(-PAST, BLOCK)


def ramp(length):
    phase = np.arange(1, length + 1, dtype="f4") / length
    return (.5 - .5 * np.cos(np.pi * phase))[:, None]


def target_clip(features, source, rest):
    count = len(source)
    quiet = (features[:, 392] < .5) & (features[:, 384] < .02)
    audible = np.flatnonzero(~quiet)
    if not audible.size:
        raise ValueError("The source clip has no audible speech")
    last_audible = int(audible[-1])
    features = np.pad(features, ((0, TAIL), (0, 1))).astype("f4")
    source = np.concatenate((source, np.repeat(source[-1:], TAIL, axis=0)))
    target = source.copy()
    phases = np.zeros(len(source), dtype=np.int8)
    quiet = np.r_[quiet, np.ones(TAIL, dtype=bool)]
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    for begin, end in zip(edges[::2], edges[1::2]):
        if end - begin < TRANSITION + 1:
            continue
        if begin > last_audible:
            anchor = target[begin - 1]
            release = min(2 * TRANSITION, end - begin)
            weights = ramp(release)
            target[begin:begin + release] = anchor * (1 - weights) + rest * weights
            target[begin + release:end] = rest
            features[begin:end, -1] = 1.0
            phases[begin:end] = 3
            break
        anchor = target[max(0, begin - 1)].copy()
        weights = ramp(TRANSITION)
        target[begin:begin + TRANSITION] = (
            source[begin:begin + TRANSITION] * (1 - weights) + anchor * weights)
        target[begin + TRANSITION:end] = anchor
        phases[begin:end] = 1
        # A short voiced restart recovers the source trajectory from the last held pose.
        restart = min(3, count - end)
        if restart:
            weights = ramp(restart)
            target[end:end + restart] = anchor * (1 - weights) + source[end:end + restart] * weights
            phases[end:end + restart] = 2
    voice = ~quiet
    return features, source, target, phases, voice


def load_corpus(diffusion, split):
    with np.load(diffusion, allow_pickle=False) as z, np.load(split, allow_pickle=False) as identities:
        ends, train, ids = z["ends"], z["train"], identities["ids"]
        if (not np.array_equal(ends, identities["ends"]) or not np.array_equal(train, identities["train"])
                or (int(train.sum()), int((~train).sum())) != (161, 10)):
            raise ValueError("The reconstructed split differs from the original 161/10 clips")
        features, target = z["features"], z["target"]
        if target.shape != (len(features), 93) or features.shape[1] != 394:
            raise ValueError("The archive is not the full-body 93-channel diffusion dataset")
    speakers = np.array([str(ident).split("_", 1)[0] for ident in ids])
    if set(speakers[train]) & set(speakers[~train]):
        raise ValueError("Held-out speakers overlap original training speakers")
    clips = list(zip(np.r_[0, ends[:-1]].tolist(), ends.tolist()))
    return clips, ids, train, speakers, features, target


def prepared_windows(corpus, rest):
    clips, ids, train, speakers, feature, original = corpus
    development = set(np.random.default_rng(SEED).choice(np.flatnonzero(train), 12, replace=False))
    subsets = {key: [] for key in ("fit", "development", "heldout")}
    pool = {key: [[] for _ in range(4)] for key in subsets}
    stacked = [[] for _ in range(5)]
    cursor = 0
    for index, (begin, end) in enumerate(clips):
        split = ("development" if index in development else "fit") if train[index] else "heldout"
        subsets[split].append(str(ids[index]))
        inputs = target_clip(feature[begin:end], original[begin:end].astype("f4"), rest)
        for rows, piece in zip(stacked, inputs):
            rows.append(piece)
        labels = inputs[3]
        local = np.arange(PAST, len(labels) - BLOCK + 1)
        category = np.lib.stride_tricks.sliding_window_view(labels, BLOCK)[local].max(axis=1)
        for phase in range(4):
            pool[split][phase].extend((local[category == phase] + cursor).tolist())
        cursor += len(labels)
    for split, groups in pool.items():
        if not all(groups):
            raise ValueError(f"Missing a required pause/restart/release group in {split}")
    audit = dict(clips=subsets, training_speakers=sorted(set(speakers[train].tolist())),
                 heldout_speakers=sorted(set(speakers[~train].tolist())),
                 windows={key: [len(rows) for rows in value] for key, value in pool.items()})
    return tuple(np.concatenate(rows) for rows in stacked), pool, audit


def fit(args):
    began = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["channels"] != 93:
        raise ValueError("Expected the archived full-body worker")
    model = BlockMotion(state["width"], state["channels"]).to(device)
    model.load_state_dict(state["weights"], strict=True)
    rest = np.load(args.rest, allow_pickle=False)
    if rest.shape != (93,) or not np.isfinite(rest).all():
        raise ValueError("Expected a validated standing SONIC code and G1 joints")
    raw, indices, audit = prepared_windows(load_corpus(args.diffusion, args.split), rest)
    feature, source, target, phase, voice = [torch.as_tensor(x, device=device) for x in raw]
    source = (source - model.mean) / model.scale
    target = (target - model.mean) / model.scale
    pools = {k: [torch.as_tensor(p, device=device, dtype=torch.long) for p in rows] for k, rows in indices.items()}
    context_offsets = torch.as_tensor(PRE, device=device)
    velocity_scale = model.scale[64:]
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = dict(source_checkpoint_sha256=digest(args.checkpoint), diffusion_data_sha256=digest(args.diffusion),
                      split_data_sha256=digest(args.split), steps=args.steps, device=str(device),
                      seed=SEED, batch=args.batch, threads=args.threads, **audit)
    write(args.output / "split.json", provenance)
    print({name: len(rows) for name, rows in audit["clips"].items()}, "windows", audit["windows"], flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.004)

    def loss(subset, rng, n):
        counts = (n * 3 // 8, n // 4, n // 8)
        counts += (n - sum(counts),)
        centers = torch.cat([group[torch.randint(len(group), (count,), generator=rng, device=device)]
                             for group, count in zip(pools[subset], counts)])
        offsets = centers[:, None] + context_offsets
        history_steps, steps = offsets[:, :PAST], offsets[:, PAST:]
        use_original = torch.rand((n, 1, 1), generator=rng, device=device) < .25
        history = torch.where(use_original, source[history_steps], target[history_steps])
        clean = target[steps]
        noise = torch.randn(clean.shape, generator=rng, device=device)
        t = .008 + .984 * torch.rand(n, generator=rng, device=device)
        angle = (t + .008) / 1.008 * torch.pi / 2
        c, s = angle.cos()[:, None, None], angle.sin()[:, None, None]
        noisy = c * clean + s * noise
        context, continuation, activity = model.heads(feature[offsets], history)
        v = model(noisy, t, context)
        estimate = c * noisy - s * v
        emphasis = 1 + .8 * (phase[steps] > 0).float()[:, :, None]
        base = ((v - (c * noise - s * clean)).square() * emphasis).mean()
        cont = (F.smooth_l1_loss(continuation, clean, reduction="none") * emphasis).mean()
        proposal = activity * estimate + (1 - activity) * continuation
        reference = torch.cat((history[:, -1:], clean), dim=1)[:, :, 64:] * velocity_scale
        predicted = torch.cat((history[:, -1:], proposal), dim=1)[:, :, 64:] * velocity_scale
        velocity = (F.smooth_l1_loss(torch.diff(predicted, dim=1), torch.diff(reference, dim=1),
                                    reduction="none") * emphasis).mean()
        accel = F.smooth_l1_loss(torch.diff(predicted, n=2, dim=1), torch.diff(reference, n=2, dim=1))
        quiet = F.binary_cross_entropy(activity[:, :, 0], voice[steps].float())
        return base + .8 * cont + 4 * velocity + 3 * accel + .22 * quiet

    rng = torch.Generator(device=device).manual_seed(SEED)
    best = None
    history = []
    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        error = loss("fit", rng, args.batch)
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (1, args.steps) or step % 100 == 0:
            model.eval()
            with torch.no_grad():
                dev_rng = torch.Generator(device=device).manual_seed(1073)
                dev = np.mean([float(loss("development", dev_rng, args.batch)) for _ in range(8)])
            row = dict(step=step, train=float(error.detach()), development=float(dev),
                       elapsed_s=time.monotonic()-began)
            history.append(row)
            print(row, flush=True)
            if best is None or dev < best["development"]:
                best = row
                path = args.output / "fullbody-diffusion.pt"
                temporary = path.with_suffix(".tmp")
                torch.save(dict(weights=model.state_dict(), width=model.width, channels=model.channels,
                                step=step, parameters=state["parameters"]), temporary)
                temporary.replace(path)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["weights"])
    with torch.no_grad():
        held = torch.Generator(device=device).manual_seed(721)
        test_loss = np.mean([float(loss("heldout", held, args.batch)) for _ in range(16)])
    write(args.output / "training.json", dict(**provenance, selected=best, history=history,
          heldout_loss=float(test_loss), checkpoint_sha256=digest(path)))


class Heads(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, history):
        return self.model.heads(features, history)


def export(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = BlockMotion(state["width"], state["channels"]).eval()
    model.load_state_dict(state["weights"])
    args.output.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(Heads(model).eval(), (torch.zeros(1, PAST+BLOCK, 395), torch.zeros(1, PAST, 93)),
                      args.output/"block-cond.onnx", input_names=["features", "history"],
                      output_names=["condition", "continuation", "activity"], opset_version=17, dynamo=False)
    torch.onnx.export(model, (torch.zeros(1, BLOCK, 93), torch.ones(1), torch.zeros(1, model.width)),
                      args.output/"block-velocity.onnx", input_names=["noisy", "time", "condition"],
                      output_names=["out"], opset_version=17, dynamo=False)
    shutil.copyfile(args.pose_encoder, args.output/"block-pose.onnx")
    np.savez(args.output/"block-scales.npz", mean=model.mean.numpy(), scale=model.scale.numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("fit")
    for name in ("diffusion", "split", "rest", "checkpoint", "output"):
        train.add_argument("--" + name, type=Path, required=True)
    train.add_argument("--threads", type=int, default=3)
    train.add_argument("--steps", type=int, default=500)
    train.add_argument("--batch", type=int, default=64)
    train.add_argument("--learning-rate", type=float, default=.00012)
    train.add_argument("--device", default="cpu")
    package = modes.add_parser("export")
    for name in ("checkpoint", "pose-encoder", "output"):
        package.add_argument("--" + name, type=Path, required=True)
    options = parser.parse_args()
    if options.mode == "fit":
        fit(options)
    else:
        export(options)
