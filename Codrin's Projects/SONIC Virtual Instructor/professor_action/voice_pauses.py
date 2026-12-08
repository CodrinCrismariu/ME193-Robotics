"""Fit pause timing from aligned Qwen examples and compare matched student recordings."""
import argparse
from collections import defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

import numpy as np
import soundfile as sf


WORD = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)*", re.I)
PUNCTUATION = {".": "sentence", "?": "sentence", "!": "sentence",
               ";": "clause", ":": "clause", ",": "comma"}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def norm(token):
    return token.lower().replace("’", "'")


def boundaries(row):
    """Return punctuation between two neighboring, recognizably aligned words."""
    words = list(WORD.finditer(row["text"]))
    aligned = [(norm(part.group()), entry) for entry in row.get("words", ())
               for part in WORD.finditer(entry["text"])]
    matcher = SequenceMatcher(None, [norm(word.group()) for word in words],
                              [text for text, _ in aligned], autojunk=False)
    matched = {block.a+i: block.b+i for block in matcher.get_matching_blocks() for i in range(block.size)}
    for i, (left, right) in enumerate(zip(words, words[1:])):
        bridge = row["text"][left.end():right.start()]
        marks = [PUNCTUATION[mark] for mark in bridge if mark in PUNCTUATION]
        if not marks or i not in matched or matched.get(i+1) != matched[i]+1:
            continue
        before = aligned[matched[i]][1]["end"]
        after = aligned[matched[i+1]][1]["start"]
        if after-before >= .055:
            yield i, marks[-1], before, after


def quiet_span(audio, rate, before, after):
    """Find a sustained, low-energy interval within the aligned word gap."""
    margin = round(.012*rate)
    start = max(0, round(before*rate)+margin)
    stop = min(len(audio), round(after*rate)-margin)
    width = max(1, round(.01*rate))
    count = (stop-start)//width
    if count < 4:
        return None
    levels = audio[start:start+count*width].astype("float32").reshape(count,width)/32768
    quiet = np.sqrt(np.mean(levels*levels,axis=1)) < .002
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    spans = list(zip(edges[::2],edges[1::2]))
    if not spans:
        return None
    left,right = max(spans,key=lambda pair:pair[1]-pair[0])
    if right-left < 4:
        return None
    return start+left*width,start+right*width


def detected(row, audio, rate):
    for index, kind, before, after in boundaries(row):
        span = quiet_span(audio,rate,before,after)
        if span is not None:
            yield index, kind, span


def fit(rows, teacher):
    classes = defaultdict(list)
    clips = 0
    for row in rows:
        if not any(boundaries(row)):
            continue
        audio, rate = sf.read(teacher/(row["id"]+".wav"), dtype="int16")
        had_pause = False
        for _, kind, (left,right) in detected(row,audio,rate):
            classes[kind].append((right-left)/rate)
            had_pause = True
        clips += had_pause
    return dict(clips=clips, pauses={name: dict(count=len(values), median_s=float(np.median(values)))
                                    for name,values in classes.items() if len(values)>=12})


def adjust(audio, rate, observations, thresholds):
    edits, shifts = [], {}
    for index, kind, (left, right) in observations:
        current = (right-left)/rate
        target = thresholds.get(kind)
        if target is None or abs(target["median_s"]-current)<.05:
            continue
        # Retain the original edges and at least 60 ms of the intended pause.
        delta = np.clip(.75*(target["median_s"]-current),max(.06-current,-.18),.18)
        samples = round(delta*rate)
        margin = round(.015*rate)
        insert_at = (left+right)//2
        if samples<0:
            limit = right-left-2*margin
            samples = -min(-samples,max(0,limit))
        if samples:
            edits.append((insert_at, samples))
            shifts[index] = samples/rate
    chunks = []
    cursor = 0
    for at, samples in edits:
        if samples < 0:
            left = at+samples//2
            chunks.append(audio[cursor:left])
            cursor = left-samples
        else:
            chunks.extend((audio[cursor:at],np.zeros(samples,dtype=audio.dtype)))
            cursor = at
    chunks.append(audio[cursor:])
    return np.concatenate(chunks), shifts


def evaluate(folder, out, model):
    qwen_rows = read_rows(folder/"evaluation/Qwen-aligned-audit.jsonl")
    piper_rows = {row["id"]:row for row in read_rows(folder/"evaluation/Piper70-aligned-audit.jsonl")}
    out.mkdir(parents=True,exist_ok=True)
    pairs, changed = [], 0
    for teacher in qwen_rows:
        ident = teacher["id"]
        audio, rate = sf.read(folder/"piper70"/(ident+".wav"),dtype="int16")
        reference, ref_rate = sf.read(folder/"teacher"/(ident+".wav"),dtype="int16")
        target = {index:(hi-lo)/ref_rate for index, _, (lo,hi) in detected(teacher,reference,ref_rate)}
        spans = list(detected(piper_rows[ident],audio,rate))
        candidate, changes = adjust(audio,rate,spans,model["pauses"])
        changed += bool(changes)
        sf.write(out/(ident+".wav"),candidate,rate,subtype="PCM_16")
        for index, kind, (lo,hi) in spans:
            if index not in target:
                continue
            baseline = (hi-lo)/rate
            pairs.append(dict(kind=kind, target_s=target[index], baseline_s=baseline,
                              calibrated_s=baseline+changes.get(index,0.)))
    error = lambda mode: [abs(event[mode+"_s"]-event["target_s"]) for event in pairs]
    return dict(lines=len(piper_rows), changed_lines=changed, matched_pauses=len(pairs),
                median_absolute_error_s={mode:float(np.median(error(mode))) for mode in ("baseline","calibrated")},
                pairs=pairs)


def run(out):
    refresh = Path("data/professor-action/voice_refresh")
    polish = Path("experiments/voice-polish-v1")
    original = json.loads(Path("checkpoints/piper-articulation/training.json").read_text())
    used = set(original["candidate_ids"]) | {row["id"] for row in read_rows(polish/"data/train.jsonl")}
    fresh = [r for r in read_rows(refresh/"train.jsonl") if r["id"] not in used and not r["word_error"]
             and 2<=r["seconds"]<=8 and 6<=len(r.get("words",()))<=26]
    model = fit(fresh,Path("data/professor-action/teacher"))
    if not model["pauses"]:
        raise ValueError("The clean training subset had no measurable phrase pauses.")
    report = dict(training_candidates=len(fresh), model=model, evaluated={
        label:evaluate(folder,out/label,model) for label,folder in (("refresh",refresh),("polish",polish))
    })
    (out/"pauses.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(dict(training=model, evaluated={
        label:{k:v for k,v in result.items() if k!="pairs"} for label,result in report["evaluated"].items()
    }),indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
