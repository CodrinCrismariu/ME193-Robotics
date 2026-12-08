"""Tiny learned question/physical-request and course-topic heads for the scratch LM."""
from pathlib import Path
import re
from zlib import crc32
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SIZE=32768


def features(text):
    words=re.findall(r"[a-z0-9']+",text.casefold())
    grams=set(words)
    for n in (2,3):
        grams.update(" ".join(words[i:i+n]) for i in range(len(words)-n+1))
    for word in words:
        if len(word)>4:
            padded="^"+word+"$"
            grams.update("~"+padded[i:i+4] for i in range(len(padded)-3))
    return np.unique([crc32(g.encode())%SIZE for g in grams]).astype(np.int32)


class CourseIntent:
    def __init__(self):
        with np.load(ROOT/"checkpoints/course-intent.npz",allow_pickle=False) as d:
            self.motion=d["motion"]
            self.offset=d["offset"]
            self.topics=d["topics"]
            self.bias=d["bias"]
            self.labels=d["labels"]
            self.scope_prompts=dict(zip(("other","unclear"),map(str,d["scope_prompts"])))

    def topic(self,text):
        ids=features(text)
        logits=self.topics[:,ids].sum(1)+self.bias
        z=np.exp(logits-logits.max())
        which=int(z.argmax())
        return str(self.labels[which]),float(z[which]/z.sum())

    def coach(self,prompt,draft,generate):
        ids=features(prompt)
        asks=float(self.motion[ids].sum()+self.offset)>0
        result=dict(draft)
        if not asks:
            result["motion"]="gesture along with the spoken explanation"
        topic,confidence=self.topic(prompt)
        if topic in self.scope_prompts and confidence>.70 and not asks:
            result["teaching_question"]=self.scope_prompts[topic]
            return result
        previous,_=self.topic(result["reply"])
        if topic not in ("other","unclear") and confidence>.48 and topic!=previous:
            explanation=generate("Explain "+topic+".")
            result["reply"]=explanation["reply"]
        return result

