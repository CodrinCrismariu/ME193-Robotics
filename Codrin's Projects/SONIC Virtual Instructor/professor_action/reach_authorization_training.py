"""Fit and test strict phrase authorization separately from learned landmark timing."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import time

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit

from head_display.contact_language import ContactLanguage, tokenize
from head_display.reach_authorization import BUCKETS, features
from head_display.reach_clock import WordCueTagger, find_spoken_cue, spoken_cue
from professor_action.contact_protocol import ORIGINAL
from professor_action.reach_cue_protocol import FROZEN
from professor_action.reach_cue_protocol_v2 import FROZEN as FROZEN_V2

TRAIN_POS = (
    "I will {action} next.", "I'm about to {action} so you can see it.", "I'll {action} now.",
    "I am going to {action} for the demonstration.", "You can watch me {action} at this point.",
    "My hands are moving {where}.", "My next movement will take {hand} {where}.",
    "Let me now {action}.", "Here I {action} with a steady motion.", "I'm moving {hand} {where} to show the position.",
    "I am putting {hand} {where}.", "In a moment I'll {action} to show the position.",
    "I bring {hand} {where} now.", "The movement I'm making brings {hand} {where}.",
    "You will see me {action} in this part.", "Watch as I {action}, then wait for the next part.",
    "While you watch, I'll {action} very slowly.", "My demonstration starts when I {action}.",
)
DEV_POS = (
    "The next part is physical: I will {action} in front of you.",
    "Start watching now, as I begin to {action}.",
    "I'm ready for the example, so I will {action} with a controlled approach.",
    "For this demonstration my palm is travelling {where}.",
    "Notice me actually begin to {action}.",
)
TRAIN_NEG = (
    "I will not {action}; there is no demonstration.", "I'm not going to {action} today.",
    "I'll explain what it would mean to {action} without moving.",
    "If I had time I might {action} as a separate example.",
    "Someone asked what it means to '{action}'. I won't try it.",
    "I will describe how to {action} instead of doing it.",
    "I'm about to describe how people {action}. Just listen for now.",
    "If I were to {action}, you would see a different position.",
    "The sentence 'I will {action}' is only a quotation.",
    "You can {action}, but I'm just describing it.",
    "I showed how to {action} earlier. Now let's discuss it.",
    "Keep {hand} still. Don't move it {where}.",
    "I mentioned that one could {action}, without inviting anyone to do it.",
    "My explanation concerns the area {where}. There will be no movement.",
    "For this answer I'll talk about the area {where} and keep my hands still.",
    "It says 'I will {action}' on the screen. I'm reading it aloud.",
    "It is possible to {action} when you practice at home.",
    "I'm describing {part} only. Notice the way this joint is named.",
    "I will {action} only if we move on to a completely different example.",
    "Here we discuss {part}; the hands remain where they are.",
)
DEV_NEG = (
    "I am going to discuss how someone could {action}, without showing it.",
    "For now I won't {action}. We can review the words first.",
    "Read the example where the speaker says 'I will {action}'. No action is required.",
    "Suppose I chose to {action}; that would be the second option.",
    "I'll keep still as I describe what {part} looks like.",
    "I would like you to imagine me taking {hand} {where}; I'm staying in place.",
)
FILLERS = (
    "That makes sense and is a useful starting point.", "There are several details to cover before continuing.",
    "Let me go through the next idea with you.", "We can check the graph on the screen now.",
    "Give me a moment to check the note.", "This is one way to understand the procedure.",
    "I will start with a few words about the example.", "My next comment is about choosing the right camera view.",
    "You can follow along, and ask if it gets confusing.", "I will give you another explanation if time allows.",
    "I will explain the data in the order you requested.", "I am going to read the first paragraph now.",
)
DEV_FILLERS = ("Let's start from the underlying principle.", "I have a couple of details to explain first.",
               "My next step is to describe the experiment.", "Here is what I can say to help you understand.")
PARTS = ("head", "skull", "crown", "shoulder", "elbow", "knee", "waist", "hips", "chest", "torso", "back", "pelvis", "kneecap", "forehead", "chin", "hip joint", "shoulder joint", "rib cage")
HANDS = ("my left hand", "my right palm", "both my hands", "the palm of my right hand", "each hand", "my fingertips", "both palms")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def specimen(text):
    return tuple(tokenize(re.sub(r"</?\w+>","",text)))


def clip_strings(turn):
    return [" ".join(w["word"] for w in turn["words"] if c["start_s"]<=w["start_s"]<c["end_s"]) for c in turn["clips"]]


def fresh_turn(voice):
    clips = [dict(start_s=p["source_start_s"],end_s=p["source_start_s"]+p["seconds"]) for p in voice["phrases"]]
    words = [dict(word=w["word"],start_s=w["start_s"],end_s=w["end_s"],source=w.get("source",p["word_timing_source"]))
             for p in voice["phrases"] for w in p["words"]]
    return dict(heard=voice["prompt"],reply=voice["reply"],clips=clips,words=words)


def generate(seed, sizes, positives, negatives, fillers, blocked, seen):
    rng = random.Random(seed)
    out = []
    lengths = {len(x) for x in blocked}
    for label,count,templates in ((1,sizes[0],positives),(0,sizes[1],negatives)):
        n = 0
        while n<count:
            noun = rng.choice(PARTS)
            part = rng.choice(("my ","the ","my left ","my right ")) + noun
            hand = rng.choice(HANDS)
            where = rng.choice(("behind", "below", "on top of", "near", "against", "towards", "on", "around")) + " " + part
            action = rng.choice(("tap "+part, "touch "+part+" with "+hand, "bring "+hand+" "+where,
                                 "put "+hand+" "+where, "reach with "+hand+" "+where, "make contact with "+part))
            text = rng.choice(templates).format(action=action,part=part,where=where,hand=hand)
            if rng.random() < .25:
                text = rng.choice(fillers) + " " + text
            if rng.random() < .12:
                text += " " + rng.choice(fillers)
            words = specimen(text)
            if words in seen or any(tuple(words[i:i+l]) in blocked for l in lengths for i in range(len(words)-l+1)):
                continue
            seen.add(words)
            out.append((text,label))
            n += 1
    for text in fillers:
        if specimen(text) not in blocked and specimen(text) not in seen:
            out.append((text,0))
            seen.add(specimen(text))
    return out


def matrix(rows):
    rowid, columns, values = [], [], []
    for i,(text,_) in enumerate(rows):
        x = features(text)
        rowid.extend([i]*len(x));columns.extend(x);values.extend(x.values())
    return csr_matrix((values,(rowid,columns)),shape=(len(rows),BUCKETS)), np.array([y for _,y in rows])


def fit(x, labels, c):
    def objective(parameters):
        weights,bias = parameters[:-1],parameters[-1]
        scores = x @ weights + bias
        error = expit(scores) - labels
        loss = np.mean(np.logaddexp(0,scores) - labels*scores) + c/2 * np.dot(weights,weights)
        slope = np.r_[x.T @ error / len(labels) + c*weights,error.mean()]
        return loss,slope
    return minimize(objective,np.zeros(BUCKETS+1),jac=True,method="L-BFGS-B",options={"maxiter":85}).x


def rates(labels, decision):
    positive=labels==1
    tp=int((decision&positive).sum());fp=int((decision&~positive).sum())
    return dict(precision=tp/max(1,tp+fp),recall=tp/max(1,int(positive.sum())),
                negative_false_authorization_rate=fp/max(1,int((~positive).sum())),true_positives=tp,false_positives=fp,
                positives=int(positive.sum()),negatives=int((~positive).sum()))


def model_selection(train, dev):
    x,y=matrix(train); u,v=matrix(dev)
    trials=[]
    for c in (.0002,.0008,.003):
        params=fit(x,y,c)
        probabilities=expit(u @ params[:-1] + params[-1])
        for threshold in np.r_[np.linspace(.35,.99,65),.999,1.]:
            stats=rates(v,probabilities>=threshold)
            if stats["precision"]>=.97 and stats["negative_false_authorization_rate"]<=.02:
                trials.append((params,c,float(threshold),stats))
    if not trials:
        return params,c,1.,rates(v,probabilities>=1.)
    return max(trials,key=lambda z:(z[3]["recall"],z[3]["precision"],z[2]))


def test_cues(literal, strict, model, archived, fresh):
    outputs = {}
    for label,turn in {**archived,**fresh}.items():
        parsed = model.parse(turn["heard"])
        words,clips = turn["words"],turn["clips"]
        basic = spoken_cue(model,parsed,clips,words,tagger=literal)
        gated = spoken_cue(model,parsed,clips,words,tagger=strict)
        score = None
        if basic:
            for clip,text in zip(clips,clip_strings(turn)):
                if clip["start_s"]-.001<=basic["start_s"]<clip["end_s"]+.001:
                    score = strict.authorization.probability([text]);break
        outputs[label] = dict(literal=basic,strict=gated,authorization_at_literal_clip=score,parse_slots=parsed["slots"])
        if label in ORIGINAL:
            outputs[label]["strict_reference_landmark"] = find_spoken_cue(strict,ORIGINAL[label][1],clips,words,strict.threshold)
    return outputs


def frozen_test(literal, strict, protocol):
    labels=[]; plain=[]; contextual=[]; conjunction=[]; rows=[]
    for target,text in protocol:
        words=list(specimen(text)); labels.append(int("<"+target+">" in text))
        spans=[dict(word=word,start_s=float(i),end_s=float(i+1),source="synthetic") for i,word in enumerate(words)]
        clip=[dict(start_s=0.,end_s=float(len(words)))]
        a = find_spoken_cue(literal,target,clip,spans,literal.threshold)
        b = find_spoken_cue(strict,target,clip,spans,strict.threshold)
        score = strict.authorization.probability(words)
        plain.append(bool(a));contextual.append(score>=strict.authorization.threshold);conjunction.append(bool(b))
        rows.append(dict(text=text,target=target,positive=bool(labels[-1]),probability=score,literal=a,strict=b))
    return dict(literal=rates(np.asarray(labels),np.asarray(plain)),authorization=rates(np.asarray(labels),np.asarray(contextual)),
                conjunction=rates(np.asarray(labels),np.asarray(conjunction)),rows=rows)


def main(args):
    archived=read(args.clocks)["turns"]
    fresh={"shoulder-fresh":fresh_turn(read(args.shoulder)),"hip-fresh":fresh_turn(read(args.hip))}
    held = {specimen(text) for _,text in (*FROZEN,*FROZEN_V2)}
    for turn in (*archived.values(),*fresh.values()):
        held.add(specimen(turn["reply"]));held.update(specimen(x) for x in clip_strings(turn))
    blocked={words for words in held if len(words)>=3}
    seen=set()
    train=generate(871,(2100,3000),TRAIN_POS,TRAIN_NEG,FILLERS,blocked,seen)
    dev=generate(872,(550,750),DEV_POS,DEV_NEG,DEV_FILLERS,blocked,seen)
    assert not ({specimen(t) for t,_ in train} & {specimen(t) for t,_ in dev})
    args.data.mkdir(parents=True,exist_ok=True)
    for name,rows in (("train",train),("development",dev)):
        (args.data/(name+".json")).write_text(json.dumps(rows),encoding="utf-8")
    start=time.monotonic()
    params,regularization,threshold,dev_result=model_selection(train,dev)
    args.bundle.mkdir(parents=True,exist_ok=True)
    for name in ("contact-language.onnx","contact-language.json","reach-word-cues.onnx"):
        shutil.copyfile(args.literal/name,args.bundle/name)
    artifact=args.bundle/"reach-phrase-authorization.npz"
    np.savez_compressed(artifact,weights=params[:-1].astype("f4"),bias=params[-1],threshold=threshold)
    configuration=dict(read(args.literal/"reach-word-cues.json"),strict_phrase_authorization=True)
    (args.bundle/"reach-word-cues.json").write_text(json.dumps(configuration),encoding="utf-8")
    development=dict(threshold=threshold,regularization=regularization,fit_seconds=time.monotonic()-start,
                     constraints_met=dev_result["precision"]>=.97 and dev_result["negative_false_authorization_rate"]<=.02,**dev_result)
    (args.data/"calibration.json").write_text(json.dumps(development,indent=2),encoding="utf-8")
    literal=WordCueTagger(args.literal);strict=WordCueTagger(args.bundle);model=ContactLanguage(args.bundle)
    frozen={"initial":frozen_test(literal,strict,FROZEN),"revision":frozen_test(literal,strict,FROZEN_V2)}
    actual=test_cues(literal,strict,model,archived,fresh)
    out=dict(calibration=dict(threshold=strict.threshold),development=development,frozen=frozen,actual=actual,
             train_phrases=len(train),development_phrases=len(dev),
             blocked_fragments=len(blocked),zero_train_dev_text_intersection=True,
             artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),artifact_bytes=artifact.stat().st_size)
    args.output.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(development,flush=True)
    print({k:v["conjunction"] for k,v in frozen.items()},flush=True)
    print({k:(None if not v["strict"] else v["strict"]["word"],v["authorization_at_literal_clip"]) for k,v in actual.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("literal","bundle","data","clocks","shoulder","hip","output"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
