"""Speech boundaries and sample-accurate cuts of an already verified complete recording."""
import json
import re
import wave

import numpy as np

from head_display.voice import digest

STOP = re.compile(r"""[.!?]+["'”’)]*(?=\s|$)""")
ABBREV = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof|e\.g|i\.e|vs|St|[A-Z](?:\.[A-Z])+|[A-Z])\.$", re.I)
WORDS = re.compile(r"[a-z]+(?:'[a-z]+)*", re.I)
ADJUNCT = re.compile(r"\s+(?=(?:by|between|using|through|from|with)\s)", re.I)
FLUSH = object()  # a source item for speakable(): commit the held words now


def clauses(sentence):
    words = sentence.split()
    while len(words) > 20:
        window=range(6,min(24,len(words)-4))
        choices=[i for i in window if words[i-1].endswith((",", ";", ":"))]
        if not choices:
            choices=[i for i in window if words[i].lower() in
                     ("and","but","because","while","which","although","where","whereas","wherever","unless")]
        if choices:
            n=choices[0]
        elif len(words)<=34:
            break
        else:
            bridges=[i for i in range(13,min(30,len(words)-5)) if words[i].lower() in
                     ("with","by","at","from","for","without","through","when","that","before","after")]
            n=bridges[0] if bridges else 26
        yield " ".join(words[:n])
        words = words[n:]
    if words:
        yield " ".join(words)


WEAK_ENDINGS = {"a","an","the","my","your","its","their","our","this","that","to","of","at","by","and","or","in",
                "on","for","with","from","as","is","are","was","be","how","what","which","who","than","so","but","if"}


def speakable(fragments, limited=lambda:False, sentence_limit=None, *, incremental_clauses=False,
              sentence_chunks=False, keep_short_tails=False, early_adjuncts=False,
              wait_for_sentence=lambda:False, starving=lambda words:False):
    buffer = ""
    completed=0
    opening=True
    for fragment in fragments:
        if fragment is FLUSH:
            # The source is about to pause (a body action runs before the reply continues): speak what is held.
            rest = buffer.strip()
            buffer = ""
            if rest:
                yield from clauses(rest)
                opening = False
            continue
        buffer += fragment
        while True:
            stop = next((m for m in STOP.finditer(buffer)
                         if (m.end()<len(buffer) or (m.start()>0 and buffer[m.start()-1].isalpha())) and not ABBREV.search(buffer[:m.end()].strip())), None)
            if sentence_chunks or (not opening and wait_for_sentence()):
                if stop is None:
                    if sentence_chunks:
                        break
                    # A long unpunctuated sentence must not starve playback.
                    words = list(re.finditer(r"\S+(?=\s)", buffer))
                    if len(words) <= 34:
                        break
                    phrase = next(clauses(buffer[:words[34].end()]))
                    yield phrase
                    end = words[len(phrase.split())-1].end()
                    buffer = buffer[end:].lstrip()
                    continue
                sentence = buffer[:stop.end()].strip()
                if sentence_chunks or len(sentence.split()) > 34:
                    yield from clauses(sentence)
                else:
                    yield sentence
                completed+=1
                if sentence_limit and completed>=sentence_limit:
                    return
                buffer=buffer[stop.end():].lstrip()
                continue
            # Wait for the following word to distinguish spoken pauses from decimal separators.
            boundary = next((m for m in re.finditer(r"[,;:]\s+(?=\S)",buffer)
                             if len(buffer[:m.start()].split())>=(4 if opening else 7)),None)
            # The opening can also end before a conjunction when a complete clause
            # precedes it. Waiting for the whole sentence can cost many decoding steps.
            join = next((m for m in re.finditer(r"\s+(?=(?:and|but|which|while|because|so that|by|with|of|before|after|when|where|that|in|from|for|to|used|using|such)\s)",buffer,re.I)
                         if len(buffer[:m.start()].split())>=4),None) if opening else None
            if incremental_clauses and not opening:
                # Commit a later clause as soon as its conjunction arrives from the tutor.
                end=stop.start() if stop else len(buffer)
                join=next((m for m in re.finditer(r"\s+(?=(?:and|but|because|while|which|where|when|before|after|so that|although|whereas)\s)",buffer,re.I)
                           if len(buffer[:m.start()].split())>=6 and
                           (not keep_short_tails or len(buffer[m.end():end].split())>=4)),None)
                if early_adjuncts:
                    # Start the voice while the tutor is still generating a long phrase.
                    # Leave enough words on both sides to avoid a one-word audio chunk.
                    prep=next((m for m in ADJUNCT.finditer(buffer,0,end)
                               if len(buffer[:m.start()].split())>=7 and
                               len(buffer[m.end():end].split())>=4),None)
                    if prep and (join is None or prep.start()<join.start()):
                        join=prep
            if join and (stop is None or join.start()<stop.start()) and (boundary is None or join.start()<boundary.start()):
                yield buffer[:join.start()].strip()
                buffer=buffer[join.end():]
                opening=False
                continue
            if boundary and (stop is None or boundary.start()<stop.start()):
                yield buffer[:boundary.start()+1].strip()
                buffer=buffer[boundary.end():]
                opening=False
                continue
            if opening and stop is None:
                words=list(re.finditer(r"\S+(?=\s)",buffer))
                if len(words)>=8:
                    boundary=words[6].end()
                    # Avoid splitting immediately after a determiner or a preposition.
                    for word in reversed(words[3:7]):
                        if word.group().lower().strip(",") not in {"a","an","the","my","its","to","of","at","by","and","or","in"}:
                            boundary=word.end();break
                    yield buffer[:boundary].strip()
                    buffer=buffer[boundary:].lstrip();opening=False
                    continue
            if not opening and stop is None:
                # Queued audio is about to run out: speak the completed words now instead of
                # waiting for the end of a long sentence (cut after a content word).
                words=list(re.finditer(r"\S+(?=\s)",buffer))
                if len(words)>=5 and starving(len(words)):
                    cut=words[-1]
                    for word in reversed(words[3:]):
                        if word.group().lower().strip(",") not in WEAK_ENDINGS:
                            cut=word;break
                    yield buffer[:cut.end()].strip()
                    buffer=buffer[cut.end():].lstrip()
                    continue
            if stop is None:
                break
            yield from clauses(buffer[:stop.end()])
            completed+=1
            opening=False
            if sentence_limit and completed>=sentence_limit:
                return
            buffer = buffer[stop.end():].lstrip()
    rest = buffer.strip()
    if rest and (not limited() or re.search(r"""[.!?]["'”’)]*$""",rest)):
        yield from clauses(rest)


def cached_layout(cache, text):
    """Map phrase boundaries to aligned words. An unaligned take plays whole."""
    if cache is None:
        return None
    path = cache/"face.json"
    if not path.is_file():
        return [(text, None)]
    face = json.loads(path.read_text())
    if face.get("source_sha256")==digest(cache/"voice.wav") and face.get("phrase_cuts"):
        cuts=face["phrase_cuts"]
        if " ".join(row[0] for row in cuts)==text:
            return [(phrase,(a,b,face)) for phrase,a,b in cuts]
    starts = face.get("word_starts", {})
    phrases = list(speakable([text]))
    mark = [0.]
    words = 0
    for phrase in phrases[:-1]:
        words += len(WORDS.findall(phrase))
        t = starts.get(str(words))
        if t is None or t <= mark[-1] or t >= face["seconds"]:
            return [(text, None)]
        mark.append(t)
    mark.append(face["seconds"])
    return [(phrase,(a,b,face)) for phrase,a,b in zip(phrases,mark,mark[1:])]


def slice_take(cache, folder, text, cut):
    a,b,face = cut
    folder.mkdir(parents=True,exist_ok=True)
    source, target = cache/"voice.wav", folder/"voice.wav"
    with wave.open(str(source)) as src, wave.open(str(target),"wb") as dst:
        rate = src.getframerate()
        lo, hi = round(a*rate), round(b*rate)
        dst.setparams(src.getparams())
        src.setpos(lo)
        dst.writeframes(src.readframes(hi-lo))
    seconds = (hi-lo)/rate
    info = json.loads((cache/"voice.json").read_text())
    info.update(spoken_text=text, output_sha256=digest(target), seconds=seconds, cached=True,
                source_sha256=info["output_sha256"], source_start_sample=lo, source_end_sample=hi)
    (folder/"voice.json").write_text(json.dumps(info))
    fps = face["fps"]
    axis = np.arange(len(face["weights"]))/fps
    at = lo/rate + np.arange(1+int(np.ceil(seconds*fps)))/fps
    weights = np.array([np.interp(at,axis,col) for col in np.asarray(face["weights"]).T]).T
    result = dict(fps=fps, seconds=seconds, weights=np.round(weights,5).tolist())
    (folder/"face.json").write_text(json.dumps(result,separators=(",",":")))
    return info



def voice_groups(source, slow, keep_opener=False):
    """Amortize the reference encoder over later clauses. Publish the first useful sentence immediately.

    A bare opener ("Sure thing!") is dropped unless `keep_opener`: in live turns it is the only speech available
    while an inline tool call streams in (~2.5 s on the Uno), so dropping it left the robot silent.
    """
    pending=[]
    first=True
    for text in source:
        if first and not keep_opener and re.fullmatch(r"(sure|sure thing|certainly|absolutely|of course)[!., ]*",text,re.I):
            continue
        if first or not slow:
            yield text
            first=False
            continue
        if pending and len((" ".join(pending)+" "+text).split())>42:
            yield " ".join(pending)
            pending=[]
        pending.append(text)
        if len(" ".join(pending).split())>=27:
            yield " ".join(pending)
            pending=[]
    if pending:
        yield " ".join(pending)
