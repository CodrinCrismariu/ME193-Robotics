"""Calibrate cue detection on synthetic development text, then verify recorded word clocks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from head_display.contact_language import ContactLanguage, KINDS, tokenize
from head_display.reach_clock import TAGS, WordCueTagger, find_spoken_cue, spoken_cue
from professor_action.contact_protocol import ORIGINAL
from professor_action.reach_cue_protocol import FROZEN
from professor_action.reach_cue_protocol_v2 import FROZEN as FROZEN_V2

# Reference positions marked from the frozen audible replies, independent of model output.
ARCHIVE_WORDS = {
    "shoulder-1": [(15, "shoulder")], "shoulder-2": [(19, "shoulder")],
    "behind-1": [(15, "back")], "behind-2": [],
    "knee-1": [(13, "knee")], "knee-2": [],
    "crown-1": [(12, "head")], "crown-2": [(13, "crown"), (16, "head")],
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def pseudo_words(tokens):
    return [dict(word=token, start_s=float(i), end_s=float(i+1), source="synthetic") for i,token in enumerate(tokens)]


def query(tagger, tokens, tags, target):
    return tagger.word_scores(pseudo_words(tokens), target), {i for i,kind in tags if kind == TAGS.index(target)}


def measured(queries, threshold):
    tp = false = missed = neg_hits = 0
    positive = sum(bool(indices) for _,indices in queries)
    negative = len(queries) - positive
    for scores, indices in queries:
        activated = np.flatnonzero(scores >= threshold)
        first = int(activated[0]) if len(activated) else None
        if first is not None and first in indices:
            tp += 1
        elif first is not None:
            false += 1
            neg_hits += int(not indices)
        if indices and first not in indices:
            missed += 1
    return dict(precision=tp / max(tp + false, 1), exact_word_recall=tp / max(positive, 1),
                negative_false_activation_rate=neg_hits / max(negative, 1), correct_words=tp,
                missed_or_wrong_words=missed, false_activations=false, positive_queries=positive,
                negative_queries=negative, negative_activations=neg_hits)


def calibrate(tagger, development, min_precision=.98):
    queries = [query(tagger,tokens,tags,target) for tokens,tags in development for target in KINDS]
    # Choose for exact word selection, subject to conservative development-only error bounds.
    thresholds = np.r_[np.linspace(.02,.98,97),np.linspace(.982,.998,9),.999,.9999,1.]
    scored = [(float(t),measured(queries,t)) for t in thresholds]
    eligible = [(t,m) for t,m in scored if m["precision"] >= min_precision and m["negative_false_activation_rate"] <= .02]
    threshold, metrics = max(eligible, key=lambda pair:(pair[1]["exact_word_recall"],pair[1]["precision"],pair[0])) if eligible else scored[-1]
    return dict(threshold=threshold, criterion=f"Maximize exact-word recall with >={min_precision:.0%} precision and <=2% negative activation, using development text only", meets_development_constraints=bool(eligible), **metrics)


def mark_frozen(text):
    # Same data encoding as training, loaded only after the decision threshold is saved.
    from professor_action.reach_cue_training import decode_marked
    return decode_marked(text)


def annotated_indices(words, markers):
    result = []
    for index, word in markers:
        if tokenize(words[index]["word"]) != [word]:
            raise ValueError(f"The frozen word reference changed at index {index} ({word})")
        result.append(index)
    return result


def receipt(cue, intended, words):
    return dict(cue_start_s=cue["start_s"] if cue else None, trigger=cue,
                expected_words=[words[i] for i in intended],
                exact=(cue["word_index"] in intended) if cue else not intended)


def archived_turn(model, tagger, label, turn, previous, threshold):
    words, clips = turn["words"], turn["clips"]
    expected = annotated_indices(words, ARCHIVE_WORDS[label])
    parsed = model.parse(turn["heard"])
    active = spoken_cue(model,parsed,clips,words,threshold,tagger=tagger)
    reference = find_spoken_cue(tagger,ORIGINAL[label][1],clips,words,threshold)
    return dict(reply=turn["reply"], parse_mode=(parsed["goals"] or {}).get("mode"),
                parse_slots=parsed["slots"], previous_cue_start_s=previous.get("cue_start_s"),
                tagger_with_reference_landmark=receipt(reference,expected,words), **receipt(active,expected,words))


def live_turn(model, tagger, voice, threshold):
    clips = [dict(start_s=p["source_start_s"],end_s=p["source_start_s"]+p["seconds"]) for p in voice["phrases"]]
    words = [dict(word=w["word"],start_s=w["start_s"],end_s=w["end_s"],source=w.get("source",p["word_timing_source"]))
             for p in voice["phrases"] for w in p["words"]]
    expected = annotated_indices(words,[(36,"shoulder")])
    parsed = model.parse(voice["prompt"])
    active = spoken_cue(model,parsed,clips,words,threshold,tagger=tagger)
    return dict(prompt=voice["prompt"],reply=voice["reply"],voice_sha256=voice["output_sha256"],
                parse_slots=parsed["slots"], **receipt(active,expected,words))


def main(args):
    model = ContactLanguage(args.bundle)
    tagger = WordCueTagger(args.bundle)
    development = read(args.data / "development.json")
    if args.literal:
        # Literal identification is calibrated separately from contextual authorization.
        # Existing annotation vocabulary is derived exclusively from training rows.
        counts = {}
        for tokens,tags in read(args.data / "train.json"):
            for i,kind in tags:
                counts.setdefault(tokens[i],set()).add(kind)
        names = {word:next(iter(kinds)) for word,kinds in counts.items() if len(kinds)==1}
        development = [(tokens,[(i,names[word]) for i,word in enumerate(tokens) if word in names])
                       for tokens,_ in development]
    calibration = calibrate(tagger,development,.99 if args.literal else (.95 if args.lexical else .98))
    threshold = calibration["threshold"]
    write(args.data / "calibration.json",calibration)
    config_path = args.bundle / "reach-word-cues.json"
    write(config_path,dict(read(config_path),threshold=threshold))
    protocol = FROZEN_V2 if args.lexical or args.literal else FROZEN
    frozen = [query(tagger,*mark_frozen(text),target) for target,text in protocol]
    comparison = read(args.previous)
    rows = {label:archived_turn(model,tagger,label,turn,comparison["rows"].get(label,{}),threshold)
            for label,turn in read(args.clocks)["turns"].items()}
    fresh = live_turn(model,tagger,read(args.fresh),threshold)
    # Verify a routing gate still withholds an otherwise valid cue.
    gate_word = pseudo_words([fresh["trigger"]["word"]]) if fresh["trigger"] else []
    negative_gate = spoken_cue(model,{"slots": ["right","shoulder","left","near"],
                                    "goals": {"mode":"ordinary","intent":"speech"}},
                              [{"start_s":0.,"end_s":1.}],gate_word,threshold,tagger=tagger) is None
    onnx_path = args.bundle / "reach-word-cues.onnx"
    protocol_path = Path(__file__).with_name("reach_cue_protocol_v2.py" if args.lexical or args.literal else "reach_cue_protocol.py")
    output = dict(inference_model_sha256=hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
                  independent_protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                  calibration=calibration, detector="literal word identification" if args.literal else "contextual cue activation", training=read(args.data/"training.json"),
                  clock="Seconds from first scheduled response PCM, preserving native or waveform word-clock source",
                  independent_frozen=measured(frozen,threshold),rows=rows,fresh=fresh,
                  comparatives=dict(previous_accepted_development_positive_fraction=comparison["calibration"]["accepted_positive_fraction"],
                                    archived_previous_activated=sum(bool(r["trigger"]) for r in comparison["rows"].values()),
                                    archived_new_activated=sum(bool(r["trigger"]) for r in rows.values()),
                                    archived_new_exact=sum(r["exact"] for r in rows.values()),
                                    archived_reference_landmark_exact=sum(r["tagger_with_reference_landmark"]["exact"] for r in rows.values())),
                  ordinary_route_gate_withheld=negative_gate)
    write(args.out,output)
    print("Calibration",calibration,flush=True)
    print("Frozen",output["independent_frozen"],flush=True)
    print("Archive",{label:row["trigger"] for label,row in rows.items()},flush=True)
    print("Fresh",fresh["trigger"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle","data","clocks","fresh","previous","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--lexical",action="store_true")
    p.add_argument("--literal",action="store_true")
    main(p.parse_args())
