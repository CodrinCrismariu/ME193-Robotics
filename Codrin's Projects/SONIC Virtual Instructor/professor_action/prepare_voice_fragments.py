"""Collect short, word-aligned Qwen clips for Pocket's conversational phrases."""
from argparse import ArgumentParser
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
import random
import re

import numpy as np
from scipy.signal import resample_poly
import sherpa_onnx
import soundfile as sf

from professor_action.compare_voice_whisper import normalized


WORD = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.I)
PUNCT = re.compile(r"[.!?,;:](?:[\"'\u2019\u201d)]*)\s")
SOUND_MARK = re.compile(r"\b(?:buzz|buzzing|buzzer|static)\b",re.I)


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fragments(text):
    words = list(WORD.finditer(text))
    boundaries = [0]
    for index,(left,right) in enumerate(zip(words,words[1:]),1):
        if PUNCT.search(text[left.end():right.start()]):
            boundaries.append(index)
    boundaries.append(len(words))
    for start,end in zip(boundaries,boundaries[1:]):
        if 3 <= end-start <= 10:
            stop = words[end].start() if end < len(words) else len(text)
            yield start,end,text[words[start].start():stop].strip()


def align(row):
    wanted = [normalized(match.group().replace("’","'"))[0] for match in WORD.finditer(row["text"])]
    clock = [(spoken,item) for item in row["words"] for spoken in normalized(item["text"])]
    if not wanted or not clock:
        return {}
    matching = SequenceMatcher(None,wanted,[spoken for spoken,_ in clock],autojunk=False)
    return {before+offset: clock[after+offset][1]
            for before,after,size in matching.get_matching_blocks() for offset in range(size)}


def window(start,end,timing,words,seconds):
    if not all(index in timing for index in range(max(0,start-1),min(end+1,words))):
        return None
    first,last = timing[start]["start"],timing[end-1]["end"]
    before = timing[start-1]["end"] if start else 0.
    after = timing[end]["start"] if end < words else seconds
    if (start and first-before < .055) or (end < words and after-last < .055):
        return None
    low = min(first-.015,max(first-.105,.5*(first+before))) if start else max(0.,first-.105)
    high = max(last+.015,min(last+.115,.5*(last+after))) if end < words else min(seconds,last+.115)
    if not 0.75 <= high-low <= 3.25:
        return None
    return low,high


def candidate_rows(args, ref_hash):
    protected = [row for path in args.holdout for row in rows(path)]
    held_ids = {row["id"] for row in protected}
    held_text = {tuple(normalized(part)) for item in protected for part in
                 [item["text"],*item.get("fragments",()),*(t for _,_,t in fragments(item["text"]))]}
    corpus = rows(args.audit)
    random.Random(args.seed).shuffle(corpus)
    used = set(held_text)
    for row in corpus:
        if (not row.get("accepted") or row.get("split")!="train" or row.get("word_error")!=0
                or row["id"] in held_ids or row.get("topic") in args.exclude_topic
                or not row.get("words") or tuple(normalized(row["text"])) in held_text):
            continue
        wav = args.source/(row["id"]+".wav")
        info = wav.with_suffix(".json")
        if not wav.is_file() or not info.is_file() or json.loads(info.read_bytes()).get("reference_sha256")!=ref_hash:
            continue
        timing = align(row)
        word_count = len(list(WORD.finditer(row["text"])))
        for start,end,text in fragments(row["text"]):
            identity = tuple(normalized(text))
            interval = window(start,end,timing,word_count,row["seconds"])
            if interval is None or identity in used or (start==0 and end==word_count and row["seconds"]>3.25):
                continue
            used.add(identity)
            uid = sha256(f"{row['id']}:{start}:{end}:{text}".encode()).hexdigest()[:16]
            yield dict(id=uid,text=text,topic=row["topic"],parent=row["id"],range_s=interval),wav


def build(args):
    args.out.mkdir(parents=True,exist_ok=True)
    audio_root = args.out/"teacher"
    audio_root.mkdir(exist_ok=True)
    model = args.recognizer
    reader = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(model/"tiny.en-encoder.int8.onnx"), decoder=str(model/"tiny.en-decoder.int8.onnx"),
        tokens=str(model/"tiny.en-tokens.txt"), language="en",task="transcribe",num_threads=3,
        enable_segment_timestamps=True)
    ref_hash = sha256(args.reference.read_bytes()).hexdigest()
    accepted = []
    decisions = Counter()
    for example,wav in candidate_rows(args,ref_hash):
        if len(accepted)>=args.limit or sum(decisions.values())>=args.audit_limit:
            break
        samples,sr = sf.read(wav,dtype="int16")
        first,last = (round(second*sr) for second in example["range_s"])
        snippet = samples[first:last]
        edge = max(1,round(.005*sr))
        if snippet.ndim!=1 or len(snippet)<sr*.7:
            decisions["invalid_audio"]+=1
            continue
        pcm=snippet.astype("f4")/32768
        if max(np.sqrt(np.mean(pcm[:edge]**2)),np.sqrt(np.mean(pcm[-edge:]**2)))>.025:
            decisions["active_cut"]+=1
            continue
        factor=gcd(sr,16000)
        stream=reader.create_stream()
        stream.accept_waveform(16000,resample_poly(pcm,16000//factor,sr//factor))
        reader.decode_stream(stream)
        heard=" ".join(stream.result.text.split())
        if normalized(heard)!=normalized(example["text"]) or SOUND_MARK.search(heard):
            decisions["readback"]+=1
            continue
        item=dict(example,heard=heard,seconds=len(snippet)/sr,split="train",accepted=True,
                  word_error=0,source_sha256=sha256(wav.read_bytes()).hexdigest())
        accepted.append(item)
        sf.write(audio_root/(example["id"]+".wav"),snippet,sr,subtype="PCM_16")
        (audio_root/(example["id"]+".json")).write_text(json.dumps(dict(item,reference_sha256=ref_hash))+"\n")
        decisions["accepted"]+=1
        if len(accepted)%40==0:
            print("Audit decisions",dict(decisions),flush=True)
    if not accepted:
        raise RuntimeError("No phrase clips passed the alignment and readback checks")
    (args.out/"train.jsonl").write_text("".join(json.dumps(row)+"\n" for row in accepted),encoding="utf-8")
    summary=dict(accepted=len(accepted),distinct_parent_clips=len({r["parent"] for r in accepted}),
                 duration_s=[round(float(np.min([x["seconds"] for x in accepted])),3),
                             round(float(np.max([x["seconds"] for x in accepted])),3)],
                 median_s=float(np.median([x["seconds"] for x in accepted])),
                 under_two_seconds=sum(x["seconds"]<2 for x in accepted),
                 ends_inside_sentence=sum(not x["text"].endswith((".","?","!")) for x in accepted),
                 decisions=dict(decisions),reference_sha256=ref_hash)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(summary,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("audit","source","reference","recognizer","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--holdout",nargs="+",type=Path,required=True)
    parser.add_argument("--exclude-topic",nargs="+",default=[])
    parser.add_argument("--seed",type=int,default=44097)
    parser.add_argument("--limit",type=int,default=200)
    parser.add_argument("--audit-limit",type=int,default=360)
    args = parser.parse_args()
    if args.limit < 1 or args.audit_limit < args.limit:
        parser.error("Specify a positive clip limit and an audit limit at least that large")
    build(args)
