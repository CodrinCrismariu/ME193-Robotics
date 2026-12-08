"""Distill Qwen speech into Pocket with partially generated acoustic history."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from hashlib import file_digest
import json
from pathlib import Path
import random
import re

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
import yaml

from pocket_tts import TTSModel
from pocket_tts.data.audio_utils import end_on_pause
from pocket_tts.models.flow_lm import lsd_decode
from pocket_tts.models.text_chunking import prepare_text_prompt

from professor_action.tune_pocket_prompt import waveform, pitch_track, fit_pitch_readout


@dataclass
class Take:
    id: str
    teacher: torch.Tensor
    prefix: torch.Tensor
    prior: torch.Tensor
    pitch: torch.Tensor
    stock_hidden: torch.Tensor
    short_phrase: bool


class LoRALinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.up = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=5 ** .5)

    def forward(self, inputs):
        return self.base(inputs) + F.linear(F.linear(inputs, self.down), self.up)

    def merged(self):
        return self.base.weight.detach().float() + self.up.detach().float() @ self.down.detach().float()


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def load_manifest(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def clauses(row):
    text = row["text"]
    fragments = [text, *row.get("fragments", ()), *re.split(r"[.?!,:;]", text)]
    return {phrase for fragment in fragments if len((phrase := normalized(fragment)).split()) > 3}



def short_phrases(args, reference_hash, excluded, excluded_phrases):
    """Freeze whole parent recordings before selecting any fitted clips."""
    if args.phrase_audit is None:
        return [], [], [], set()
    rng = random.Random(args.seed+5)
    groups = defaultdict(list)
    prior = set()
    if args.historical_split is not None:
        previous = json.loads(args.historical_split.read_bytes())
        prior.update(previous["train_ids"] + previous["dev_ids"])
    for row in load_manifest(args.phrase_audit):
        parent = row["parent"]
        if (parent in excluded or row["id"] in excluded or clauses(row) & excluded_phrases
                or row.get("topic") in args.heldout_topic or not row.get("accepted")
                or row.get("split") != "train" or row.get("word_error") != 0
                or not .75 <= row["seconds"] <= 3.25):
            continue
        wav = args.phrase_waves/(row["id"]+".wav")
        if approved_wave(wav, reference_hash):
            groups[parent].append(dict(row, _audio=wav, _phrase=True))
    ordered = rng.sample(sorted(groups), len(groups))

    occupied = set()

    def reserve(count):
        picks = []
        for parent in ordered:
            if parent in prior or parent in occupied:
                continue
            occupied.add(parent)
            picks.extend(groups[parent])
            if len(picks) >= count:
                return picks[:count]
        raise ValueError("Too few phrase parents disjoint from the earlier fit")

    tests = reserve(args.phrase_test)
    dev = reserve(args.phrase_dev)
    held_clauses = set().union(*(clauses(row) for row in dev + tests))
    candidates = [row for parent in ordered if parent not in occupied for row in groups[parent]
                  if not clauses(row) & held_clauses]
    train = rng.sample(candidates, min(args.phrase_lines,len(candidates)))
    if len(train) != args.phrase_lines:
        raise ValueError(f"Only {len(train)} short clips match the parent-level split")
    return train, dev, tests, set(groups)


def approved_wave(wav, reference_hash):
    metadata = wav.with_suffix(".json")
    return (wav.is_file() and metadata.is_file()
            and json.loads(metadata.read_bytes()).get("reference_sha256") == reference_hash)


def split(args, reference_hash):
    heldout = [row for path in args.holdout for row in load_manifest(path)]
    excluded = {row["id"] for row in heldout}
    excluded_phrases = set().union(*(clauses(row) for row in heldout))
    short_train, short_dev, short_test, parents = short_phrases(args, reference_hash, excluded, excluded_phrases)
    excluded.update(parents)
    excluded_phrases.update(phrase for row in short_train + short_dev + short_test for phrase in clauses(row))
    eligible = []
    for row in load_manifest(args.audit):
        if (row.get("split") != "train" or not row.get("accepted") or row["word_error"] != 0
                or not 2.0 <= row["seconds"] <= 12 or row["id"] in excluded
                or row.get("topic") in args.heldout_topic or clauses(row) & excluded_phrases):
            continue
        wav = args.waves/(row["id"]+".wav")
        if approved_wave(wav, reference_hash):
            eligible.append(dict(row, _audio=wav, _phrase=False))
    random.Random(args.seed).shuffle(eligible)
    distinct = {}
    for row in eligible:
        distinct.setdefault(normalized(row["text"]), row)
    rows = list(distinct.values())[:args.lines+args.dev]
    if len(rows) != args.lines + args.dev:
        raise ValueError(f"Only {len(rows)} approved lines match the frozen split")
    return rows[:args.lines] + short_train, rows[args.lines:] + short_dev, short_test


def take_batch(data, rng):
    while True:
        yield from rng.sample(data, len(data))


def distance(value, frame_weights=None):
    frames = value.square().mean(dim=-1).clamp_min(1.e-9).sqrt()
    return frames.mean() if frame_weights is None else (frames*frame_weights).sum()/frame_weights.sum()


def prosody_loss(renders, pitch, read_pitch):
    voiced = pitch.isfinite()
    if int(voiced.sum()) < 4:
        return renders[0].new_zeros(())
    observed = pitch[voiced] / 6
    transitions = voiced[1:] & voiced[:-1]
    target_movement = pitch.diff()[transitions] / 4
    losses = []
    for sample in renders:
        trajectory = read_pitch(sample)
        predicted = trajectory[voiced] / 6
        contour = F.smooth_l1_loss(predicted-predicted.mean(), observed-observed.mean())
        register = F.smooth_l1_loss(predicted.mean(), observed.mean())
        spread = F.smooth_l1_loss(predicted.std(unbiased=False), observed.std(unbiased=False))
        penalty = contour + .4*register + .8*spread
        if len(target_movement):
            penalty = penalty + .5*F.smooth_l1_loss(trajectory.diff()[transitions]/4, target_movement)
        losses.append(penalty)
    return torch.stack(losses).mean()


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    reference_hash = digest(args.reference)
    training, development, test_phrases = split(args, reference_hash)
    if test_phrases:
        (args.out/"phrase-heldout.jsonl").write_text("".join(json.dumps({k:v for k,v in row.items()
            if not k.startswith("_")})+"\n" for row in test_phrases), encoding="utf-8")
    (args.out/"split.json").write_text(json.dumps({
        "train_ids": [row["id"] for row in training], "dev_ids": [row["id"] for row in development],
        "phrase_train_parents": sorted({r["parent"] for r in training if r["_phrase"]}),
        "phrase_dev_parents": sorted({r["parent"] for r in development if r["_phrase"]}),
        "phrase_test_parents": sorted({r["parent"] for r in test_phrases}),
        "heldout_manifest_sha256": [digest(path) for path in args.holdout],
        "heldout_topics": args.heldout_topic, "reference_sha256": reference_hash,
        "base_sha256": digest(args.weights),
    }, indent=2) + "\n", encoding="utf-8")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg["weights_path"] = str(args.weights.resolve(strict=True))
    setup = args.out/"parent.yaml"
    setup.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    model = TTSModel.load_model(config=setup, sampler_decode_steps=1).to(device).eval()
    model.requires_grad_(False)
    flow = model.flow_lm
    if flow.flow_type != "lsd" or not flow.insert_bos_before_voice:
        raise ValueError("This adaptation requires the deployed one-step Pocket model")
    config = model.config
    with torch.no_grad():
        reference = waveform(args.reference, model.sample_rate, device)
        voice = model._encode_audio(end_on_pause(reference[0], model.sample_rate).unsqueeze(0))
        voice = torch.cat([flow.bos_before_voice, voice], dim=1)
        takes = []
        for row in training + development:
            audio = waveform(row["_audio"], model.sample_rate, device)
            latent = (model.mimi.encode_to_latent(audio)-flow.emb_mean) / flow.emb_std.clamp_min(1.e-6)
            text, _ = prepare_text_prompt(row["text"], config.pad_with_spaces_for_short_inputs,
                config.remove_semicolons, config.append_terminal_punctuation, config.capitalize_first_letter,
                config.replace_characters)
            embedded = flow.conditioner(flow.conditioner.prepare(text).to(device))
            prefix = torch.cat([voice, embedded], dim=1)
            prior = torch.cat([flow.bos_emb.reshape(1,1,-1), latent], dim=1)
            stock = flow.backbone(flow.input_linear(prior), prefix, prior, model_state=None)
            pitch = pitch_track(audio, model.sample_rate, latent.shape[1], config.mimi.frame_rate)
            takes.append(Take(row["id"], latent, prefix, prior, pitch, stock, row["_phrase"]))
    train_takes, dev_takes = takes[:len(training)], takes[len(training):]
    pitch_rows = lambda values: [(x.id,x.teacher,x.prefix,x.prior,x.pitch) for x in values]
    read_pitch, probe = fit_pitch_readout(pitch_rows(train_takes), pitch_rows(dev_takes))

    adapters = {}
    for idx in range(len(flow.transformer.layers)-2, len(flow.transformer.layers)):
        layer = flow.transformer.layers[idx]
        targets = ((layer,"linear2","linear2"), (layer.self_attn,"out_proj","self_attn.out_proj"))
        for owner, attribute, name in targets:
            adapter = LoRALinear(getattr(owner, attribute), args.rank)
            setattr(owner, attribute, adapter)
            adapters[f"flow_lm.transformer.layers.{idx}.{name}.weight"] = adapter
    parameters = [p for adapter in adapters.values() for p in (adapter.down, adapter.up)]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.01)

    def score(take, mixed):
        target = take.teacher[0]
        raw = partial(flow.flow_net, take.stock_hidden[0,:-1].float())
        noises = [torch.randn_like(target) * model.temp**.5 for _ in range(2)]
        with torch.no_grad():
            reference_draws = [lsd_decode(raw, z) for z in noises]
            prior = take.prior
            if mixed:
                mismatch = (reference_draws[0]-target).clamp(-1.25,1.25)
                replace = torch.rand((len(target),1), device=target.device) < mixed
                prior = take.prior.clone()
                prior[0,1:] = target + .85*replace*mismatch
        hidden = flow.backbone(flow.input_linear(prior), take.prefix, prior, model_state=None)
        draw = partial(flow.flow_net, hidden[0,:-1].float())
        audio = [lsd_decode(draw, z) for z in noises]
        importance = None
        if take.short_phrase:
            edge = min(4, len(target)//3)
            importance = torch.ones(len(target), device=target.device)
            importance[:edge] += .45
            if edge:
                importance[-edge:] += .45
        matching = .5*(distance(audio[0]-target,importance)+distance(audio[1]-target,importance)
                       -distance(audio[0]-audio[1],importance))
        anchor = .5*sum(distance(x-y) for x,y in zip(audio, reference_draws))
        logits = flow.out_eos(hidden).squeeze(-1)
        stopping = .5*(F.softplus(logits[:,:-1]).mean()+F.softplus(-logits[:,-1:]).mean())
        prosody = prosody_loss(audio, take.pitch, read_pitch)
        total = matching + .14*anchor + .02*stopping + .20*prosody
        return torch.stack([total, matching, prosody, anchor, stopping])

    def validate():
        cuda = [device.index or torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.no_grad(), torch.random.fork_rng(devices=cuda):
            torch.manual_seed(8081)
            clean = torch.stack([score(example, 0) for example in dev_takes]).mean(0)
            mixed = torch.stack([score(example, args.mix) for example in dev_takes]).mean(0)
        fields = ["total","acoustic","pitch","stock_anchor","eos"]
        return dict(clean=dict(zip(fields,clean.tolist())),mixed=dict(zip(fields,mixed.tolist())))

    def scalar(metric):
        return .5*(metric["clean"]["total"]+metric["mixed"]["total"])

    initial = validate()
    best, best_step = scalar(initial), 0
    best_weights, metrics = None, []
    examples = take_batch(train_takes, random.Random(args.seed+1))
    print("Prepared",len(train_takes),len(dev_takes),"teacher clips, frozen baseline",initial,flush=True)
    for step in range(1,args.steps+1):
        optimizer.zero_grad(set_to_none=True)
        amount = args.mix * min(1., step/(.35*args.steps))
        for substep in range(2):
            loss = score(next(examples), amount if substep else 0.)[0]
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite Pocket distillation loss")
            (loss/2).backward()
        torch.nn.utils.clip_grad_norm_(parameters,.65,error_if_nonfinite=True)
        optimizer.step()
        if step % args.interval == 0 or step == args.steps:
            values = validate()
            metrics.append(dict(step=step, **values))
            print(step,values, flush=True)
            if scalar(values) < best:
                best, best_step = scalar(values), step
                best_weights = {name: adapter.merged().cpu() for name,adapter in adapters.items()}
    report = dict(training_clips=len(training), development_clips=len(development), rank=args.rank,
                  training_phrases=sum(r["_phrase"] for r in training),
                  development_phrases=sum(r["_phrase"] for r in development),
                  heldout_phrases=len(test_phrases),
                  steps=args.steps, max_mixed_history=args.mix, trainable=sum(x.numel() for x in parameters),
                  trainable_layers=list(adapters), initial=initial, selected_loss=best, selected_step=best_step,
                  pitch_readout=probe, development=metrics)
    if best_weights is not None:
        original = load_file(str(args.weights))
        with safe_open(str(args.weights), framework="pt", device="cpu") as source:
            metadata = source.metadata()
        for field, weights in best_weights.items():
            original[field] = weights.to(original[field].dtype).contiguous()
        destination = args.out/"model.safetensors"
        pending = args.out/"model-writing.safetensors"
        save_file(original, str(pending), metadata=metadata)
        pending.replace(destination)
        cfg["weights_path"] = str(destination.resolve())
        (args.out/"inference.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        report["checkpoint_sha256"] = digest(destination)
    (args.out/"training.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print("Selected step",best_step, "development loss",best,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("config","weights","reference","audit","waves","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--holdout",type=Path,nargs="+",required=True)
    parser.add_argument("--heldout-topic",nargs="+",default=[])
    for field in ("phrase-audit","phrase-waves","historical-split"):
        parser.add_argument("--"+field,type=Path)
    parser.add_argument("--phrase-lines",type=int,default=132)
    parser.add_argument("--phrase-dev",type=int,default=20)
    parser.add_argument("--phrase-test",type=int,default=24)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--lines",type=int,default=640)
    parser.add_argument("--dev",type=int,default=56)
    parser.add_argument("--steps",type=int,default=440)
    parser.add_argument("--interval",type=int,default=80)
    parser.add_argument("--rank",type=int,default=8)
    parser.add_argument("--mix",type=float,default=.26)
    parser.add_argument("--lr",type=float,default=1.05e-4)
    parser.add_argument("--seed",type=int,default=33991)
    args = parser.parse_args()
    if min(args.lines, args.dev, args.steps, args.interval, args.rank, args.threads) < 1:
        parser.error("Clip counts, steps, rank, interval and threads must be positive")
    if bool(args.phrase_audit)!=bool(args.phrase_waves):
        parser.error("Supply both the short phrase audit and its WAV directory")
    if args.phrase_audit and min(args.phrase_lines,args.phrase_dev,args.phrase_test)<1:
        parser.error("Short phrase split sizes must be positive")
    if args.lr <= 0 or not 0 <= args.mix <= 1:
        parser.error("Learning rate must be positive and the mixed fraction must be in [0, 1]")
    train(args)
