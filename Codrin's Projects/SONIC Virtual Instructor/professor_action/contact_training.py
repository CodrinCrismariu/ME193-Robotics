"""Generate compositional text supervision and train an exportable contact parser."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from head_display.contact_language import CLASSES, HANDS, KINDS, MID, RELATIONS, WINDOW, ContactLanguage, encode, tokenize
from professor_action.contact_protocol import EXCLUDED, NEW, ORIGINAL, PRIOR_FRESH, signature
from professor_action.spatial_language_eval import CONTROLS, FRESH

BODY = {
    "head": ("head", "skull", "face", "chin"), "torso": ("torso", "chest", "rib cage", "upper body"),
    "pelvis": ("pelvis", "waist", "beltline", "belt line", "lower back", "small of your back", "hips"),
    "shoulder": ("shoulder", "shoulder joint"), "elbow": ("elbow", "elbow joint"),
    "knee": ("knee", "knee joint", "kneecap"), "hip": ("hip", "hip joint", "side of the waist"),
}
SURFACE = {
    "near": ("on", "against", "at", "onto", "touching"),
    "front": ("in front of", "against the forward surface of", "on the front of", "forward of"),
    "back": ("behind", "to the rear of", "against the back of", "just behind"),
    "top": ("on top of", "above", "on the upper edge of", "on the crown of", "to the upper surface of", "on the uppermost part of"),
    "bottom": ("beneath", "under", "underneath", "below", "against the lower edge of"),
    "outer": ("against the outside of", "on the outer side of", "farther out than", "outside"),
    "inner": ("on the inner side of", "inside of", "against the inward face of", "closer to the middle than"),
}
TEMPLATES = (
    "{verb} {hand} {rel} {anchor}{tail}.",
    "{start}{rel} {anchor}, {verb} {hand}{tail}.",
    "{start}With {hand}, {make} {rel} {anchor}{tail}.",
    "{start}{verb} {hand} by moving it {rel} {anchor}{tail}.",
    "Please get {hand} {rel} {anchor}{tail}.",
    "{verb} {hand} over there, {rel} {anchor}{tail}.",
    "Can you {verb} {hand} {rel} {anchor}{tail}?",
    "{start}{rel} {anchor} is where {hand} should go{tail}.",
    "{verb} {hand} first, then keep it {rel} {anchor}{tail}.",
    "Could you bring {hand} into position {rel} {anchor}{tail}?",
)
DEV_TEMPLATES = (
    "I would like {hand} to stay {rel} {anchor}{tail}.",
    "Would you {verb} {hand} until it is {rel} {anchor}{tail}?",
)
PARTS = ("a gear train", "the sensor", "feedback", "a motor", "the controller", "torque", "the belt", "a bow", "a wave", "a knee brace", "an elbow joint", "your shoulder", "the upper body", "the head", "the hips")
DYNAMIC = ("take a bow", "bow", "squat down", "take a few steps back", "turn in place", "raise a hand", "offer a high five", "wave hello", "clap twice", "run in place", "look to the left", "pivot to the right", "lean to one side", "stand still", "jump", "nod twice", "step to your left", "greet them with a wave")
SPEECH_TEMPLATES = ("Explain {x}.", "Could you describe {x}?", "Tell me how people {x}.", "What do you know about {x}?", "How does {x} work?", "Talk through {x} without performing anything.", "Describe what it means to {x}. Please do not demonstrate it.", "Explain {x}. Keep your hands still.")
NEGATIVE_TEMPLATES = ("Describe what it means to {x} without doing the movement.", "Do not {x}. Describe it in words.", "Can you explain how to {x}, without moving your body?", "Only explain how to {x} instead of showing me.", "Talk about how people {x}. Keep both hands at rest.")
LEGACY_TEMPLATES = ("{x}.", "Please {x} now.", "Before explaining the lesson, {x}.", "Could you {x}, and then answer the question?", "{x} while explaining {topic}.", "{x} and then {other}.")


def normalized(text):
    return " ".join(tokenize(text))


def hash_json(item):
    return hashlib.sha256(json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def append_line(text, route, slots=None, anchor_tokens=()):
    return dict(text=text, route=route, slots=slots, anchor_tokens=anchor_tokens)


def surface_form(rng, slots, held_templates=False):
    hand, kind, side, rel = slots
    start = rng.choice(("", "", "Please, ", "For a moment, ", "If you can, "))
    tail = rng.choice(("", "", " and pause", " for a moment", " and hold still", " while talking", " then stop"))
    verb = rng.choice(("put", "place", "hold", "bring", "move", "settle", "rest", "position", "guide", "reach with"))
    make = rng.choice(("make contact", "tap", "reach", "arrive", "settle", "touch", "stop"))
    word = rng.choice(BODY[kind])
    relation = rng.choice(SURFACE[rel])
    if hand == "both":
        effector = rng.choice(("both hands", "both palms", "your two hands", "your hands together", "each palm", "one palm on each side", "your two palms", "your hands", "both of your hands"))
        if side == "bilateral":
            anchor = rng.choice((f"each {word}", f"both {word}s", f"your {word}s", f"the left and right {word}s", f"either {word}"))
        else:
            anchor = f"your {word}" if side == "mid" else f"your {side} {word}"
    else:
        effector = rng.choice((f"your {hand} hand", f"the {hand} palm", f"your {hand} palm", f"the palm of your {hand} hand", f"only your {hand} hand", f"your hand on the {hand}"))
        if side == "mid":
            anchor = f"your {word}"
        elif rng.random() < .3:
            anchor = f"the {'matching' if side == hand else rng.choice(('opposite','other'))} {word}"
        else:
            anchor = f"your {side} {word}"
    if kind == "head" and rel == "top" and rng.random() < .22:
        relation, anchor = "against", "your crown"
        word = "crown"
    if kind == "pelvis" and rel == "back" and rng.random() < .25:
        relation, anchor = "at", "the small of your back"
        word = "small of your back"
    template = rng.choice(DEV_TEMPLATES if held_templates else TEMPLATES)
    if rel == "near" and rng.random() < .25 and not held_templates:
        text = f"{start}{rng.choice(('tap','touch','make contact with'))} {anchor} {rng.choice(('with','using'))} {effector}{tail}."
    else:
        text = template.format(start=start, tail=tail, verb=verb, make=make, hand=effector, rel=relation, anchor=anchor)
    words, span = tokenize(text), tokenize(word)
    attention = [i + len(span) for i in range(len(words) - len(span) + 1) if words[i:i + len(span)] == span]
    return text[0].upper() + text[1:], attention


def generate(rng, size, blocked, forbidden, held_templates):
    rows = []
    while len(rows) < size:
        route = rng.choices(CLASSES[0], weights=(.22,.18,.60), k=1)[0]
        hand, kind = rng.choice(HANDS), rng.choice(KINDS)
        side = "mid" if kind in MID else rng.choice(("left", "right", "bilateral") if hand == "both" else ("left", "right"))
        relation = rng.choice(RELATIONS[:5] if kind in MID else RELATIONS)
        slots = hand, kind, side, relation
        if signature(slots) in blocked:
            continue
        text, attention = surface_form(rng, slots, held_templates)
        if route == "speech":
            if rng.random() < .45:
                text = rng.choice(NEGATIVE_TEMPLATES).format(x=text.rstrip(".?!").lower())
            else:
                text = rng.choice(SPEECH_TEMPLATES).format(x=rng.choice((*PARTS,*DYNAMIC)))
            slots, attention = None, []
        if route == "legacy":
            text = rng.choice(LEGACY_TEMPLATES).format(x=rng.choice(DYNAMIC).capitalize(), topic=rng.choice(PARTS), other=rng.choice(DYNAMIC))
            slots, attention = None, []
        key = normalized(text)
        if key not in forbidden:
            rows.append(append_line(text, route, slots, attention))
            forbidden.add(key)
    return rows


class AttentionLayer(nn.Module):
    def __init__(self, width, dropout=.12):
        super().__init__()
        self.qkv = nn.Linear(width, width * 3)
        self.project = nn.Linear(width, width)
        self.expand = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)
        self.head_width = width // 4

    def forward(self, x, valid):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, 4, self.head_width).permute(2, 0, 3, 1, 4).unbind(0)
        attn = (q @ k.transpose(-1, -2) * self.head_width ** -.5).masked_fill(~valid[:, None, None, :], -1.e4).softmax(-1)
        mix = (attn @ v).transpose(1, 2).reshape(batch, length, width)
        x = self.norm1(x + self.drop(self.project(mix)))
        return self.norm2(x + self.drop(self.expand(x)))


class Network(nn.Module):
    def __init__(self, size, width=80):
        super().__init__()
        self.embedding = nn.Embedding(size, width, padding_idx=0)
        self.position = nn.Parameter(torch.randn(WINDOW, width) * .12)
        self.layers = nn.ModuleList(AttentionLayer(width) for _ in range(2))
        self.slot = nn.Linear(width, len(CLASSES))
        self.readout = nn.ModuleList(nn.Linear(width * 2, len(labels)) for labels in CLASSES)

    def forward(self, ids):
        valid = ids != 0
        x = self.embedding(ids) + self.position
        for layer in self.layers:
            x = layer(x, valid)
        attention = self.slot(x).transpose(1, 2).masked_fill(~valid[:, None, :], -1.e4).softmax(-1)
        pool = attention @ x
        heads = [layer(torch.cat((pool[:, i, :], x[:, 0, :]), -1)) for i, layer in enumerate(self.readout)]
        return torch.cat(heads, -1), attention


def tensors(rows, vocab, device):
    inputs = np.stack([encode(r["text"], vocab) for r in rows])
    labels = np.asarray([[CLASSES[0].index(r["route"]), *[values.index(value) for values, value in zip(CLASSES[1:], r["slots"] or ())], *([-100]*4 if not r["slots"] else [])] for r in rows])
    cue = np.zeros((len(rows),WINDOW), np.float32)
    for i, row in enumerate(rows):
        for j in row["anchor_tokens"]:
            if 0 < j < WINDOW:
                cue[i,j] = 1
    cue /= np.maximum(1,cue.sum(axis=1,keepdims=True))
    return tuple(torch.as_tensor(x, device=device) for x in (inputs, labels, cue))


def loss_fn(logits, attention, labels, cue):
    columns = logits.split([len(values) for values in CLASSES], dim=-1)
    losses = [F.cross_entropy(column, labels[:, i], reduction="none") for i, column in enumerate(columns)]
    active = labels[:, 0] == 2
    lang = sum(part.sum() for part in losses[1:]) / active.sum().clamp(min=1) / 4
    alignment = -(cue * attention[:, 2, :].clamp(min=1.e-7).log()).sum() / active.sum().clamp(min=1)
    return losses[0].mean() + lang + .12 * alignment


def benchmarks(prompts):
    test = {label: (prompts[label], expected, "original") for label, expected in ORIGINAL.items()}
    for label, (prompt, route) in FRESH.items():
        test[label] = (prompt, PRIOR_FRESH.get(label,route), "prior_fresh")
    test.update({label: (prompt, route, "original_control") for label,(prompt,route) in CONTROLS.items()})
    test.update({label: (prompt, expected, "new_frozen") for label,(prompt,expected) in NEW.items()})
    return test


def score_baseline(row, expected):
    if row is None:
        return None
    goals = row.get("goals")
    if goals is None:
        return False
    route = expected if isinstance(expected,str) else "contact"
    if route != "contact":
        return bool(goals["intent"] == route and not goals["contacts"])
    hand, kind, side, relation = expected
    wanted = ("left","right") if hand == "both" else (hand,)
    anchor = lambda effector: kind if side == "mid" else f"{effector if side=='bilateral' else side}_{kind}"
    actual = {p["hand"]:p for p in goals["contacts"]}
    if set(actual) != set(wanted) or any(actual[e]["anchor"] != anchor(e) for e in wanted):
        return False
    if relation == "near":
        return all(np.linalg.norm(actual[e]["offset"]) < .2 for e in wanted)
    def direction(e):
        target_side = e if side == "bilateral" else side
        if relation in ("front","back"):
            return 0, 1 if relation == "front" else -1
        if relation in ("top","bottom"):
            return 2, 1 if relation == "top" else -1
        return 1, (1 if target_side == "left" else -1) * (1 if relation == "outer" else -1)
    return all(actual[e]["offset"][axis] * sign > 0 and np.linalg.norm(actual[e]["offset"]) < .45 for e in wanted for axis,sign in [direction(e)])


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    test = benchmarks(json.loads(args.prompts.read_text(encoding="utf-8-sig")))
    forbidden = {normalized(prompt) for prompt,_,_ in test.values()}
    training = generate(random.Random(args.seed),args.examples,EXCLUDED,forbidden,False)
    development = generate(random.Random(args.seed+1),700,EXCLUDED,forbidden,True)
    train_text = {normalized(r["text"]) for r in training}
    dev_text = {normalized(r["text"]) for r in development}
    test_text = {normalized(prompt) for prompt,_,_ in test.values()}
    observed = {signature(x["slots"]) for x in (*training,*development) if x["slots"]}
    assert not observed.intersection(EXCLUDED)
    assert len(train_text) == len(training) and len(dev_text) == len(development)
    assert not (train_text & dev_text or train_text & test_text or dev_text & test_text)
    vocab = {word:i+3 for i,word in enumerate(sorted({w for row in training for w in tokenize(row["text"])}))}
    args.data.mkdir(parents=True,exist_ok=True)
    splits = {"train":training,"development":development,"heldout":test}
    for name, corpus in splits.items():
        (args.data/f"{name}.json").write_text(json.dumps(corpus),encoding="utf-8")
    audit = dict(seed=args.seed, hash={k:hash_json(v) for k,v in splits.items()}, train_examples=len(training),
                 development_examples=len(development), frozen_cases=len(test), vocabulary_from_train=len(vocab),
                 excluded_signatures=sorted(EXCLUDED), mirrored_goal_intersection=0, exact_text_intersection=0,
                 supervised_landmarks=dict(Counter(x["slots"][1] for x in training if x["slots"])))
    (args.data/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    start = time.perf_counter()
    device = torch.device(args.device)
    samples, labels, cues = tensors(training, vocab, device)
    dev_x, dev_labels, dev_cues = tensors(development,vocab,device)
    net = Network(len(vocab)+3).to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=.002)
    best, state = float("inf"), None
    for epoch in range(args.epochs):
        net.train()
        for index in torch.randperm(len(samples),device=device).split(128):
            x = samples[index]
            masked = torch.rand(x.shape, device=device).lt(.04) & (x > 2)
            logits, attention = net(torch.where(masked, 1, x))
            loss = loss_fn(logits, attention, labels[index], cues[index])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        net.eval()
        with torch.no_grad():
            logits, attention = net(dev_x)
            dev_loss = float(loss_fn(logits,attention,dev_labels,dev_cues))
        if dev_loss < best:
            best, state = dev_loss, {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        print(f"epoch {epoch + 1}/{args.epochs} development loss {dev_loss:.4f}",flush=True)
    fit_seconds = time.perf_counter() - start
    args.bundle.mkdir(parents=True,exist_ok=True)
    net.cpu().load_state_dict(state)
    net.eval()
    torch.onnx.export(net,torch.zeros(1,WINDOW,dtype=torch.int64),str(args.bundle/"contact-language.onnx"),
                      input_names=["ids"],output_names=["logits","attention"],opset_version=17,dynamo=False)
    geometry_path = args.geometry or args.data.parent / "contact-geometry.json"
    if geometry_path.is_file():
        geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    else:
        from professor_action.contact_morphology import morphology
        geometry = morphology(args.scene)
    config = dict(vocabulary=vocab, geometry=geometry)
    (args.bundle/"contact-language.json").write_text(json.dumps(config),encoding="utf-8")
    engine = ContactLanguage(args.bundle)
    baselines = json.loads(args.baseline.read_text()) if args.baseline else {"rows":{}}
    extra_baseline = args.output.with_name("language-contact-frozen.json")
    if extra_baseline.is_file():
        baselines["rows"].update(json.loads(extra_baseline.read_text())["rows"])
    rows = {}
    for label,(prompt, expected, group) in test.items():
        row = engine.parse(prompt)
        route = expected if isinstance(expected,str) else "contact"
        goals = row["goals"] or {}
        row.update(prompt=prompt, group=group, expected=expected,
                   exact=bool(goals.get("intent")==route and (route!="contact" or tuple(row["slots"])==expected)),
                   route_correct=bool(goals.get("intent")==route),
                   baseline_lfm_exact=score_baseline(baselines["rows"].get(label),expected))
        if route == "contact":
            predicted_hands = {x["hand"] for x in goals.get("contacts",[])}
            expected_hands = set(HANDS[:2]) if expected[0]=="both" else {expected[0]}
            row["hand_set_correct"] = predicted_hands == expected_hands
            row["extra_hands"] = len(predicted_hands - expected_hands)
        rows[label] = row
        print(label, row["slots"], goals.get("intent"), row["exact"],flush=True)
    if args.cue_voice:
        voice = json.loads(args.cue_voice.read_text())
        cue_probe = engine.parse(test["crown-1"][0],voice["spoken_text"])
        cue_probe.update(voice_sha256=voice["output_sha256"],utterance=voice["spoken_text"])
    else:
        cue_probe = None
    groups = {}
    for group in sorted({r["group"] for r in rows.values()}):
        selected = [r for r in rows.values() if r["group"]==group]
        baseline = [r["baseline_lfm_exact"] for r in selected if r["baseline_lfm_exact"] is not None]
        groups[group] = dict(cases=len(selected), exact=sum(r["exact"] for r in selected), routes=sum(r["route_correct"] for r in selected),
                             exact_hand_sets=sum(r.get("hand_set_correct",False) for r in selected),
                             cases_with_extra_hands=sum(r.get("extra_hands",0)>0 for r in selected),
                             lfm_count=len(baseline), lfm_exact=sum(baseline))
    report = dict(checkpoint_sha256=hashlib.sha256((args.bundle/"contact-language.onnx").read_bytes()).hexdigest(),
                  model_bytes=(args.bundle/"contact-language.onnx").stat().st_size, epochs=args.epochs, fit_seconds=fit_seconds,
                  audit=audit,groups=groups,rows=rows,cue_probe=cue_probe,
                  evaluation="Free command-only inference, with a separate archived reply cue probe",
                  input_tokens_median=statistics.median(r["input_tokens"] for r in rows.values()),
                  inference_seconds_median=statistics.median(r["elapsed_seconds"] for r in rows.values()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=193)
    p.add_argument("--epochs", type=int, default=22)
    p.add_argument("--examples", type=int, default=10000)
    p.add_argument("--device", default="cuda")
    for option in ("scene","data","bundle","output","prompts"):
        p.add_argument(f"--{option}",type=Path,required=True)
    p.add_argument("--baseline",type=Path)
    p.add_argument("--cue-voice",type=Path)
    p.add_argument("--geometry",type=Path)
    train(p.parse_args())
