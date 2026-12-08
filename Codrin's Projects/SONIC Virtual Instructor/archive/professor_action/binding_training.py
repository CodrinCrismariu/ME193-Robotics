"""Train shared anatomical argument token roles with a frozen compositional holdout."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from head_display.binding_language import ANCHOR, MAX_WORDS, TAG, BindingLanguage, anonymize, decode, encode
from head_display.contact_language import ContactLanguage, HANDS, KINDS, MID, RELATIONS, tokenize
from professor_action.contact_training import AttentionLayer, BODY, SURFACE
from professor_action.contact_protocol import EXCLUDED, signature

VERBS = ("put","place","hold","bring","move","rest","settle","position","raise","press")
CONTACT = ("tap","touch","reach","contact","make contact with","move to","reach toward")
TEMPLATES = (
    "{verb} {hand} {rel} {body}.",
    "{contact} {body} with {hand}.",
    "With {hand}, {contact} {body}.",
    "{contact} {body}, using {hand}.",
    "{rel} {body}, {verb} {hand} and pause.",
    "Without moving anything else, {verb} {hand} {rel} {body}.",
    "{body} is where {hand} should go.",
    "{body} is your destination. Reach there with {hand}.",
    "Use {hand} to {contact} {body}.",
    "Bring {hand} across until it reaches {body}.",
    "Give {body} a quick tap with {hand}.",
    "Can you {verb} {hand} {rel} {body} and then hold?",
    "For a moment, let {hand} stay {rel} {body}.",
    "Join {hand} {rel} {body} and hold them in place.",
    "Leave {hand} just {rel} {body}.",
    "Find {body} and let {hand} come to rest there.",
    "Use {hand}. Bring it near {body} for a moment.",
    "Bring {hand} over. See if you can {contact} {body}.",
)
DEV_FORMATS = (
    "After a pause, have {hand} stay {rel} {body}.",
    "I'd like {body} to meet {hand}, then keep still.",
    "While standing in place, reach with {hand} until you {contact} {body}.",
    "{body} is the target. See whether {hand} can reach it.",
)
DISTRACTORS = ("While looking left, ","After glancing right, ","Before turning left, ",
               "When leaning right, ","Keeping a little space to your left, ")
DUMMIES = ("talvik","nerum","velka","pirrel","tosken","marven","selith","jarven","berrel","kelwen")
DEV_DUMMIES = ("obrel","votrem","mollen","vellin")
MARK = re.compile(r"^role([0-9])x")


def seal(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path,value):
    path.write_text(json.dumps(value,indent=2))


def marked(word,role):
    return f"role{TAG.index(role)}x{word}"


def effector(rng,hand,side):
    if hand=="both":
        forms = ("{m} hands","{m} palms","your two {m}","your {m} together","your {m}",
                 "{m} palm","one palm on {m} side","{m} of your hands")
        style = rng.randrange(len(forms)) if side!="bilateral" else rng.randrange(len(forms)+1)
        if style==len(forms):
            return "one "+marked("palm","hand-both")
        word = ("both","both","palms","hands","palms","each","each","both")[style]
        return forms[style].format(m=marked(word,"hand-both"))
    rel=marked(hand,"hand-"+hand)
    return rng.choice(("your {m} hand","the {m} palm","your {m} palm","the palm of your {m} hand",
                       "only your {m} hand","your hand on the {m}","the hand on your {m}",
                       "the palm on your {m} side","your {m} arm")).format(m=rel)


def anchor(rng,noun,hand,side):
    if side=="mid":
        return rng.choice(("your {m}","the {m}", "your {m} itself")).format(m=marked(noun,"body-mid"))
    if side=="bilateral":
        forms = ("{m} {n}","the {m} {n}","your left and right {m}","your {m}","one by {m} {n}")
        style=rng.randrange(len(forms))
        word=("each","two",noun,noun,"each")[style]
        return forms[style].format(m=marked(word,"body-bilateral"),n=noun)
    if hand!="both" and rng.random() < .42:
        if hand==side:
            return rng.choice(("the {m} {n}","your {n} on the {m} side", "the {n} on that {m} side")).format(
                m=marked(rng.choice(("same","matching")),"body-same"),n=noun)
        return rng.choice(("the {m} {n}","the {n} on the {m} side", "your {n} on the {m} side",
                           "the {n} on your {m} side")).format(
            m=marked(rng.choice(("other","opposite")),"body-opposite"),n=noun)
    return rng.choice(("your {m} {n}","the {m} {n}","your {n} on the {m}","the {n} on your {m} side")).format(
                    m=marked(side,"body-"+side),n=noun)


def generate(rng,count,slots,forbidden,dev=False):
    records=[]
    dummies=DEV_DUMMIES if dev else DUMMIES
    while len(records)<count:
        hand,kind,side,relation = rng.choice(slots)
        noun = rng.choice(dummies)
        h = effector(rng,hand,side)
        b = anchor(rng,noun,hand,side)
        # A single-palm phrase only implies two hands if the remainder distributes them.
        if h.startswith("one role") and side=="bilateral" and "palm" in h:
            b = f"{marked('each','body-bilateral')} {noun}"
        text=rng.choice(DEV_FORMATS if dev else TEMPLATES).format(
            verb=rng.choice(VERBS),contact=rng.choice(CONTACT),hand=h,body=b,rel=rng.choice(SURFACE[relation]))
        if rng.random()<.18:
            text=rng.choice(DISTRACTORS)+text
        role_words,roles=[],[]
        for word in tokenize(text):
            match=MARK.match(word)
            role = int(match.group(1)) if match else 0
            word = word[match.end():] if match else word
            role_words.append(ANCHOR if word==noun else word)
            roles.append(role)
        key = tuple(role_words)
        if key in forbidden or len(roles)>MAX_WORDS:
            continue
        assert sum(0<r<4 for r in roles)==1 and sum(r>=4 for r in roles)==1
        forbidden.add(key)
        records.append((role_words,roles,(hand,kind,side,relation)))
    return records


class Network(nn.Module):
    def __init__(self,vocab,width=48):
        super().__init__()
        self.embedding=nn.Embedding(vocab,width,padding_idx=0)
        self.position=nn.Parameter(torch.zeros(MAX_WORDS,width))
        self.context=nn.ModuleList(AttentionLayer(width,.10) for _ in range(2))
        self.roles=nn.Linear(width,len(TAG))

    def forward(self,ids):
        valid=ids!=0
        hidden=self.embedding(ids)+self.position
        for layer in self.context:
            hidden=layer(hidden,valid)
        return self.roles(hidden)


def tensors(rows,vocab,device):
    xs=np.stack([encode(x,vocab) for x,_,_ in rows])
    ys=np.full_like(xs,-100)
    for i,(_,roles,_) in enumerate(rows):
        ys[i,:len(roles)]=roles
    return torch.as_tensor(xs,device=device),torch.as_tensor(ys,device=device)


def development(net,x,rows):
    both=0
    with torch.inference_mode():
        chunks=[net(v).cpu().numpy() for v in x.split(80)]
    for values,(_,roles,slots) in zip(np.concatenate(chunks),rows,strict=True):
        hand,kind,side,_ = slots
        predict=decode(values[:len(roles)],kind,("left","right"))
        both+=predict[:2]==(hand,side)
    return both/len(rows)


def check(model,test):
    observations={}
    for ident,(prompt,expect,group) in test.items():
        start=model.parse(prompt)
        goals=start["goals"] or {}
        actual=goals.get("intent")
        if actual=="contact":
            actual=start["slots"]
        observations[ident]=dict(prompt=prompt,expected=expect,actual=actual,
                                pass_exact=actual==expect,group=group,
                                error=start["error"],goals=start["goals"],elapsed_s=start["elapsed_seconds"])
    return observations


def run(args):
    torch.manual_seed(8820)
    torch.set_num_threads(3)
    rng=random.Random(8820)
    device=torch.device(args.device)
    proposed=json_read(args.holdout)
    previous=json_read(args.previous)
    if set(proposed) & set(previous):
        raise ValueError("Duplicate held-out case IDs")
    if any(signature(expect) not in EXCLUDED
           for _,expect in proposed.values() if isinstance(expect,list)):
        raise ValueError("New contacts must exercise the frozen exclusion set")
    test = dict(previous)
    test.update({key:[*value,"independent_additional"] for key,value in proposed.items()})
    aliases=sorted({tuple(tokenize(word)) for names in BODY.values() for name in names
                    for word in (name,name+"s")} | {("crown",)},key=lambda x:(-len(x),x))
    aliases=[list(word) for word in aliases]
    forbidden={tuple(anonymize(tokenize(row[0]),aliases)) for row in test.values()}
    slots = [
        (hand,kind,side,relation)
        for hand,kind,side,relation in itertools.product(HANDS,KINDS,("mid","left","right","bilateral"),RELATIONS)
        if not (kind in MID and (side!="mid" or relation in ("inner","outer")))
        and not (kind not in MID and side=="mid")
        and not (side=="bilateral" and hand!="both")
        and signature((hand,kind,side,relation)) not in EXCLUDED
    ]
    frozen=dict(excluded=[list(x) for x in sorted(EXCLUDED)],independent_holdout_sha256=seal(args.holdout),
                original_holdout_sha256=seal(args.previous),retained_fields=["route","landmark_kind","relation"],
                domain="canonicalized role spans",seed=8820,
                frozen_cases=len(test),fitting_semantic_signatures=len({signature(x) for x in slots}))
    if args.recover:
        if (args.out/"binding-state.pt").exists() or json_read(args.out/"protocol.json")!=frozen:
            raise ValueError("Recovery requires the same frozen protocol with no saved state")
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        write(args.out/"protocol.json",frozen)
    train=generate(rng,12500,slots,forbidden)
    dev=generate(rng,1000,slots,forbidden,True)
    vocab={w:i+2 for i,w in enumerate(sorted({w for words,_,_ in train for w in words}))}
    x,y=tensors(train,vocab,device)
    dx,_=tensors(dev,vocab,device)
    net=Network(len(vocab)+2).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.008)
    weight=torch.tensor([.18]+[1.]*(len(TAG)-1),device=device)
    best=None
    scores=[]
    for step in range(1,1101):
        net.train()
        idx=torch.randint(len(x),(64,),device=device)
        logits=net(x[idx])
        loss=F.cross_entropy(logits.flatten(0,1),y[idx].flatten(),weight=weight)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step in (200,400,700,900,1100):
            net.eval()
            value=development(net,dx,dev)
            scores.append(dict(step=step,dev_pair_accuracy=value))
            print(scores[-1],flush=True)
            if best is None or value>best[0]:
                best=(value,step,{k:v.detach().clone() for k,v in net.state_dict().items()})
        if step==700:
            for param in opt.param_groups:
                param["lr"]*=.35
    _,step,state=best
    net.load_state_dict(state)
    export=net.cpu().eval()
    torch.save(export.state_dict(),args.out/"binding-state.pt")
    onnx=args.out/"contact-bind.onnx"
    torch.onnx.export(export,torch.ones((1,MAX_WORDS),dtype=torch.int64),str(onnx),opset_version=17,
                      input_names=["ids"],output_names=["roles"],dynamo=False)
    write(args.out/"contact-bind.json",dict(tags=list(TAG),vocabulary=vocab,aliases=aliases))
    base=ContactLanguage(args.baseline)
    model=BindingLanguage(args.baseline,args.out)
    probe=np.stack([encode(words,vocab) for words,_,_ in dev[:16]])
    with torch.inference_mode():
        values=export(torch.from_numpy(probe)).detach().numpy()
    difference=max(np.max(np.abs(model.binding.run(None,{"ids":i[None]})[0][0]-j))
                   for i,j in zip(probe,values,strict=True))
    if difference>1e-4:
        raise ValueError(f"ONNX parity failed: {difference}")
    by_model={"v1":check(base,test),"binding":check(model,test)}
    summary={}
    for key,rows in by_model.items():
        summary[key]={}
        for group in sorted({t[2] for t in test.values()}):
            selected=[v for v in rows.values() if v["group"]==group]
            contacts=[v for v in selected if isinstance(v["expected"],list)]
            controls=[v for v in selected if isinstance(v["expected"],str)]
            summary[key][group]=dict(strict_pass=sum(v["pass_exact"] for v in contacts),
                                     contact_total=len(contacts),controls_pass=sum(v["pass_exact"] for v in controls),
                                     control_total=len(controls))
    unchanged=all(by_model["v1"][key]["actual"]==by_model["binding"][key]["actual"]
                  for key,(_,goal,_) in test.items() if isinstance(goal,str))
    result=dict(**frozen,training=len(train),development=len(dev),development_scores=scores,
                chosen_step=step,parameters=sum(p.numel() for p in export.parameters()),
                buffer_bytes=onnx.stat().st_size,max_onnx_logit_difference=float(difference),
                checkpoint_sha256=seal(onnx),negative_controls_unchanged=unchanged,
                summary=summary,tests=by_model,rows=by_model["binding"])
    write(args.report,result)
    print(json.dumps(summary,indent=2),flush=True)
    print("Controls unchanged:",unchanged,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("holdout","previous","baseline","out","report"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--recover",action="store_true")
    run(parser.parse_args())

