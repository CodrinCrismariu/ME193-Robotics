"""Replay unseen wording and the original recorded handshake opening through the trained word aligner."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from head_display.articulation import aligned_spoken_words
from head_display.speech_cue import SpeechCue
from speech_features import Meaning
from sonic import ROOT


def measure(bundle, output):
    cue = SpeechCue(bundle / "speech-cue.npz")
    encoder = Meaning(threads=1)
    handshake = "Explain what a handshake is."
    sequence = "Offer a left-handed high five, then step back."
    trials = [
        (handshake, 0, "That's a great question!", ()),
        (handshake, 0, "Before we try it, there is one idea to keep in mind.", ()),
        (handshake, 0, "Let's measure the motor instead.", ()),
        (handshake, 0, "A handshake is a common greeting.", ("handshake",)),
        (handshake, 0, "Let me offer my hand.", ("offer", "hand")),
        (handshake, 0, "Allow me to extend my right hand to greet you.", ("extend", "hand", "greet")),
        (handshake, 0, "A handshake comes first and the discussion follows.", ("handshake",)),
        (handshake, 0, "First comes the discussion and only much later, a handshake.", ("handshake",)),
        (sequence, 0, "There are two parts to the demonstration.", ()),
        (sequence, 0, "First I will raise my left hand for a high five.", ("raise", "hand", "high", "five")),
        (sequence, 0, "Our palms meet above our heads to celebrate.", ("palms", "meet", "heads", "celebrate")),
        (sequence, 1, "I can also explain how the sensor works.", ()),
        (sequence, 1, "Give me a moment and then I'll retreat a little.", ("retreat",)),
        (sequence, 1, "Finally I take a single step backwards.", ("step", "backwards")),
        ("Please show a bow to the audience.", 0, "The topic deserves a little background.", ()),
        ("Please show a bow to the audience.", 0, "Here I bend forward from my waist.", ("bend", "forward", "waist")),
    ]
    def tokens(s):
        return [(i*.3, (i+1)*.3, w) for i, w in enumerate(re.findall("[a-z]+(?:'[a-z]+)*", s.lower()))]
    def stages(s):
        v=encoder.encode(tokens(s)).mean(0)
        return cue.stages(s, v/max(np.linalg.norm(v),1e-8))
    rows=[]
    for prompt,phase,speech,expected in trials:
        plan=stages(prompt)
        family=plan[phase][0] if phase<len(plan) else None
        words=tokens(speech)
        hit=None if family is None else cue.locate(family,words,encoder.encode(words))
        chosen=words[hit[0]][2] if hit is not None else None
        rows.append(dict(prompt=prompt,speech=speech,stage=phase,
                         family=str(cue.weights["families"][family]) if family is not None else None,
                         matched=chosen,index=hit[0] if hit is not None else None,expected=list(expected),
                         passes=chosen in expected if expected else chosen is None))
    original=ROOT/"runs/professor-action/final-ten/handshake"
    hits=[]
    for part in sorted((f for f in original.iterdir() if f.is_dir() and f.name.isdigit()),key=lambda f:int(f.name)):
        if not (part/"voice.json").is_file():continue
        words=aligned_spoken_words(part/"voice.wav")
        if not words:continue
        result=cue.locate(stages(handshake)[0][0],words,encoder.encode(words))
        hits.append(dict(part=int(part.name),words=[w for _,_,w in words],
                         first=None if result is None else dict(word=words[result[0]][2],local_s=words[result[0]][0])))
        if result is not None:break
    summary=dict(passed=sum(r["passes"] for r in rows),total=len(rows),tests=rows,original_acoustic_replay=hits)
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(summary,indent=2))
    print(summary["passed"],"/",len(rows),[(r["speech"],r["matched"]) for r in rows if not r["passes"]],hits,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    measure(args.bundle,args.out)

