"""Train a small landmark word tagger from independent annotated speech forms."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from head_display.contact_language import KINDS, tokenize
from head_display.reach_clock import BUCKETS, PIECES, TAGS, WINDOW, encode
from professor_action.contact_training import BODY
from professor_action.reach_cue_protocol import FROZEN
from professor_action.reach_cue_protocol_v2 import FROZEN as FROZEN_V2

TRAIN_POSITIVE = (
    "I'll {verb} {target} with {hand} now.",
    "First I will bring {hand} {relation} {target}.",
    "I'll guide {hand} {relation} {target}, and then wait.",
    "When I get there, I can {verb} {target} with {hand}.",
    "My next action is to put {hand} {relation} {target}.",
    "Here {hand} comes to rest {relation} {target}.",
    "You can {verb} {target} with {hand} and pause.",
    "With {hand}, I'll {verb} {target} in one movement.",
    "I am moving {hand} {relation} {target}.",
    "Let me move {hand} {relation} {target} to show where it stops.",
    "Use {hand} to {verb} {target} slowly.",
    "In a moment {hand} will be {relation} {target}.",
    "Next I will set {hand} {relation} {target} before going on.",
    "You could use {hand} to {verb} {target}, then hold for a beat.",
)
DEV_POSITIVE = (
    "What you'll see now is {hand} moving {relation} {target}.",
    "Once we're set, let's have {hand} reach {relation} {target}.",
    "Here we go, I'm about to {verb} {target} using {hand}.",
    "This time {hand} will make its way {relation} {target}.",
)
TRAIN_NEGATIVE = (
    "Our diagram shows {target} on the left of the sheet.",
    "I'll explain what happens to {target} without doing the movement.",
    "Do not {verb} {target} with {hand}; leave both hands as they were.",
    "Imagine someone trying to {verb} {target} with {hand}. This is only an example.",
    "We'll talk about {target} and the forces acting on its joints.",
    "I said {target}, because it identifies one location on the body.",
    "My {target} stays here while my hands remain at rest.",
    "It was possible to {verb} {target} with {hand}, but I don't plan to show it.",
    "The illustration labels {target} and several other locations.",
    "Mentioning {target} in an explanation is different from demonstrating a pose.",
    "Remember to look at the example of {target} in your notes.",
)
DEV_NEGATIVE = (
    "No physical example yet. For now I will just describe {target}.",
    "I won't {verb} {target} with {hand}. I'm only talking about it.",
    "There is a section on {target} in the reference material.",
    "An example on the screen shows {target}; this is a spoken description.",
)
TRAIN_FILLERS = (
    "Let me take that slowly", "We can start from this point", "Feel free to follow along",
    "There are a few details to keep in mind", "Before I continue", "This will become clearer in a moment",
    "Let me check one thing", "I can say a bit more about the idea", "Here's the practical part",
    "You are welcome to stop me with a question", "Notice how steady the base is",
    "The next part is easier to see from the side", "One thing to highlight", "Give me a second",
    "Let's work through the example", "We have more options available", "Head a little farther down the page",
)
DEV_FILLERS = (
    "Begin by looking at the diagram", "There are two ways of thinking about this",
    "Pause for a second before the next part", "Let me set this up",
    "We can now move on to the example", "Questions are welcome after the explanation",
)
HANDS = (
    "my left hand", "my right hand", "the left palm", "the right palm", "both my hands", "my palms",
    "both of my palms", "your left hand", "the palm of your right hand", "the palm of my left hand", "my fingertips",
)
RELATIONS = ("against", "next to", "ahead of", "behind", "to", "below", "up to", "onto", "on top of", "toward")
VERBS = ("touch", "tap", "gently touch", "find", "reach", "lightly tap", "make contact with", "rest against")
MARK = re.compile(r"<([a-z]+)>(.*?)</\1>")


def decode_marked(text):
    match = MARK.search(text)
    if not match:
        return tokenize(text), []
    head, span, tail = tokenize(text[:match.start()]), tokenize(match[2]), tokenize(text[match.end():])
    tags = [(len(head) + i, TAGS.index(match[1])) for i in range(len(span))]
    return head + span + tail, tags


def vocabulary_terms(kind):
    forms = BODY[kind] + (("crown", "top of the head") if kind == "head" else ())
    return forms


def marked_target(kind, form):
    words = tokenize(form)
    word_index = len(words) - (2 if words[-1] == "joint" else 1)
    words[word_index] = f"<{kind}>" + words[word_index] + f"</{kind}>"
    return " ".join(words)


def generated(rng, size, allowed, seen, development):
    positives, negatives, fillers = (DEV_POSITIVE, DEV_NEGATIVE, DEV_FILLERS) if development else (TRAIN_POSITIVE, TRAIN_NEGATIVE, TRAIN_FILLERS)
    records = []
    while len(records) < size:
        kind = rng.choice(KINDS)
        form = rng.choice(vocabulary_terms(kind))
        possessive = rng.choice(("my ", "your ", "the ", "my left ", "my right ", ""))
        hand, relation, verb = rng.choice(HANDS), rng.choice(RELATIONS), rng.choice(VERBS)
        roll = rng.random()
        if roll < .51:
            template = rng.choice(positives)
            core = template.format(target=possessive + marked_target(kind, form), hand=hand, relation=relation, verb=verb)
        elif roll < .8:
            template = rng.choice(negatives)
            core = template.format(target=possessive + form, hand=hand, relation=relation, verb=verb)
        else:
            core = rng.choice(fillers) + ". " + rng.choice(fillers) + "."
        if rng.random() < .59:
            core = rng.choice(fillers) + ". " + core
        if rng.random() < .25:
            core += " " + rng.choice(fillers) + "."
        tokens, tags = decode_marked(core)
        if allowed(tokens) and tuple(tokens) not in seen:
            seen.add(tuple(tokens))
            records.append((tokens, tags))
    return records


def heldout_text(clocks, fresh):
    archived = json.loads(clocks.read_text(encoding="utf-8-sig"))["turns"]
    fresh_voice = json.loads(fresh.read_text(encoding="utf-8-sig"))
    full = [turn["reply"] for turn in archived.values()] + [fresh_voice["reply"]]
    committed = [" ".join(word["word"] for word in turn["words"]
                           if clip["start_s"] <= word["start_s"] < clip["end_s"])
                 for turn in archived.values() for clip in turn["clips"]]
    committed.extend(phrase["text"] for phrase in fresh_voice["phrases"])
    frozen = [" ".join(decode_marked(text)[0]) for _, text in (*FROZEN,*FROZEN_V2)]
    return {tuple(tokenize(text)) for text in full + committed + frozen if len(tokenize(text)) >= 3}


def cropped(rows, probability, allowed, rng):
    result = []
    for tokens,tags in rows:
        if rng.random() < probability and len(tokens) >= 8:
            if tags:
                target = tags[0][0]
                lo = max(0,target-rng.randrange(2,10))
                hi = min(len(tokens),target+rng.randrange(2,12))
            else:
                lo = rng.randrange(0,len(tokens)-6)
                hi = min(len(tokens),lo+rng.randrange(5,15))
            shortened = tokens[lo:hi]
            spans = [(i-lo,kind) for i,kind in tags if lo<=i<hi]
            if allowed(shortened):
                result.append((shortened,spans))
    return result


class Tagger(nn.Module):
    def __init__(self, size, width=48, lexical=False):
        super().__init__()
        self.word = nn.Embedding(size, width, padding_idx=0)
        self.character = nn.Embedding(BUCKETS + 1, width, padding_idx=0)
        self.context = nn.ModuleList(nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation)
                                     for dilation in (1,2,4))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in self.context)
        self.dropout = nn.Dropout(.12)
        self.readout = nn.Linear(width * 2, len(TAGS))
        self.lexical = nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,len(TAGS))) if lexical else None

    def forward(self, ids, chars):
        valid = (ids != 0).unsqueeze(-1)
        mean_length = (chars != 0).sum(dim=-1, keepdim=True).clamp(min=1)
        x = self.word(ids) + self.character(chars).sum(dim=2) / mean_length
        word_logits = self.lexical(x) if self.lexical else None
        for conv, norm in zip(self.context,self.norm):
            body = F.gelu(conv((x * valid).transpose(1,2)).transpose(1,2))
            x = norm(x + self.dropout(body))
        aggregate = (x * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp(min=1)
        return self.readout(torch.cat((x, aggregate.expand_as(x)), dim=-1)), word_logits


class Probabilities(nn.Module):
    def __init__(self, tagger):
        super().__init__()
        self.tagger = tagger

    def forward(self, ids, chars):
        context, lexical = self.tagger(ids, chars)
        confidence = context.softmax(-1)
        return confidence if lexical is None else lexical.softmax(-1) * (.32 + .68 * confidence)


def tensors(rows, vocab):
    prepared = [encode(tokens,vocab) for tokens,_ in rows]
    ids, chars = (torch.from_numpy(np.stack(a)) for a in zip(*prepared))
    labels = np.where(ids.numpy() == 0, -100, 0)
    for i, (_, tags) in enumerate(rows):
        for token, category in tags:
            if token < WINDOW:
                labels[i,token] = category
    return ids, chars, torch.from_numpy(labels)


def lexical_targets(rows):
    counts = {}
    for words, tags in rows:
        for i, cls in tags:
            counts.setdefault(words[i],Counter())[cls] += 1
    vocabulary = {word: count.most_common(1)[0][0] for word,count in counts.items() if len(count)==1}
    targets = torch.full((len(rows),WINDOW),-100,dtype=torch.int64)
    for i,(words,_) in enumerate(rows):
        for j,word in enumerate(words[:WINDOW]):
            targets[i,j] = vocabulary.get(word,0)
    return targets


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2) + "\n", encoding="utf-8")


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(193)
    blocked = heldout_text(args.clocks,args.fresh)
    blocked_lengths = {len(text) for text in blocked}
    def allowed(tokens):
        return not any(tuple(tokens[i:i+n]) in blocked for n in blocked_lengths for i in range(len(tokens)-n+1))
    seen = set()
    train_rows = generated(random.Random(193), 4200, allowed, seen, False)
    dev_rows = generated(random.Random(194), 900, allowed, seen, True)
    commands = json.loads((args.source / "train.json").read_text(encoding="utf-8"))
    sampled = random.Random(195).sample(commands,1600)
    n_annotated = 0
    for row in sampled:
        tokens = tokenize(row["text"])
        if not allowed(tokens) or tuple(tokens) in seen:
            continue
        tags = [(i-1,TAGS.index(row["slots"][1])) for i in row["anchor_tokens"]] if row["slots"] else []
        seen.add(tuple(tokens))
        train_rows.append((tokens,tags))
        n_annotated += len(tags)
    if args.lexical:
        train_texts = {tuple(row[0]) for row in train_rows}
        dev_texts = {tuple(row[0]) for row in dev_rows}
        train_extra = [r for r in cropped(train_rows,.40,allowed,random.Random(196)) if tuple(r[0]) not in dev_texts]
        train_texts.update(tuple(r[0]) for r in train_extra)
        dev_extra = [r for r in cropped(dev_rows,.40,allowed,random.Random(197)) if tuple(r[0]) not in train_texts]
        train_rows += train_extra
        dev_rows += dev_extra
    split = {name: hashlib.sha256(json.dumps(rows).encode()).hexdigest()
             for name, rows in (("train",train_rows),("dev",dev_rows))}
    assert all(allowed(tokens) for tokens,_ in train_rows + dev_rows)
    assert not ({tuple(tokens) for tokens,_ in train_rows} & {tuple(tokens) for tokens,_ in dev_rows})
    words = Counter(token for tokens,_ in train_rows for token in tokens)
    vocab = {token: i + 2 for i,token in enumerate(sorted(words))}
    audit = dict(train_rows=len(train_rows),dev_rows=len(dev_rows),source_annotated_tokens=n_annotated,
                 vocabulary_from_train=len(vocab),heldout_reply_and_clip_fragments=len(blocked),
                 protected_fragment_overlap=0, train_dev_text_overlap=0, split_sha256=split,
                 blocked_text_sha256=hashlib.sha256(json.dumps(sorted(blocked)).encode()).hexdigest(),
                 protocol_sha256=hashlib.sha256(Path(__file__).with_name("reach_cue_protocol.py").read_bytes()).hexdigest())
    write(args.data / "audit.json",audit)
    write(args.data / "train.json",train_rows)
    write(args.data / "development.json",dev_rows)
    ids, chars, labels = tensors(train_rows,vocab)
    dev_ids, dev_chars, dev_labels = tensors(dev_rows,vocab)
    net = Tagger(len(vocab) + 2,lexical=args.lexical)
    lex_targets = lexical_targets(train_rows) if args.lexical else None
    weights = torch.tensor([.57] + [4.] * len(KINDS))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0025)
    best_loss, state = float("inf"), None
    started = time.monotonic()
    for epoch in range(args.epochs):
        net.train()
        for index in torch.randperm(len(ids)).split(128):
            batch = ids[index]
            masked = torch.where((torch.rand(batch.shape)<.09) & (batch>1),1,batch)
            logits, lexical = net(masked,chars[index])
            loss = F.cross_entropy(logits.transpose(1,2),labels[index],weight=weights)
            if lexical is not None:
                loss += .5 * F.cross_entropy(lexical.transpose(1,2),lex_targets[index],weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            predictions = torch.cat([net(x,c)[0] for x,c in zip(dev_ids.split(128),dev_chars.split(128))])
            dev_loss = float(F.cross_entropy(predictions.transpose(1,2),dev_labels,weight=weights))
        if dev_loss<best_loss:
            best_loss, state = dev_loss, {k: v.detach().clone() for k,v in net.state_dict().items()}
        print(f"Epoch {epoch + 1}/{args.epochs}, development loss {dev_loss:.4f}",flush=True)
    net.load_state_dict(state)
    net.eval()
    args.bundle.mkdir(parents=True,exist_ok=True)
    path = args.bundle / "reach-word-cues.onnx"
    torch.onnx.export(Probabilities(net),(torch.ones(1,WINDOW,dtype=torch.int64),torch.ones(1,WINDOW,PIECES,dtype=torch.int64)),
                      str(path),input_names=["ids","chars"],output_names=["probs"],opset_version=17,dynamo=False)
    write(args.bundle / "reach-word-cues.json",dict(vocabulary=vocab,tags=TAGS,threshold=1.0))
    write(args.data / "training.json",dict(lexical_backoff=args.lexical,fit_seconds=time.monotonic()-started,epochs=args.epochs,
                                           model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                           model_bytes=path.stat().st_size, audit=audit))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("bundle","source","data","clocks","fresh"):
        p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--lexical",action="store_true")
    train(p.parse_args())
