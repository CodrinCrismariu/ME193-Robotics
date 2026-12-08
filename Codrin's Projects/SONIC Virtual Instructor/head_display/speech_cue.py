"""Word-level action grounding from learned weights and the current spoken transcript."""
from pathlib import Path
import zlib
import numpy as np
from head_display.action_plan import condition


def word_feature(token,semantic):
    word="^"+token.lower().strip(".,?!;:'\"")+"$"
    grams=[word]+[word[i:i+3] for i in range(max(0,len(word)-2))]
    x=np.zeros(192,"f4")
    for gram in grams:
        h=zlib.crc32(gram.encode());x[h%len(x)]+=1 if h&0x80000000 else -1
    return np.r_[semantic, x/max(1.,np.linalg.norm(x))].astype("f4")


class SpeechCue:
    def __init__(self,path):
        with np.load(Path(path),allow_pickle=False) as d:
            self.weights={k:d[k] for k in d.files}
    def intent(self,text,embedding):
        w=self.weights
        return int((w["prompt_w"]@condition(text,embedding)+w["prompt_b"]).argmax())
    def stages(self,text,embedding):
        w=self.weights
        first=self.intent(text,embedding)
        if "path_w" not in w:return [(first,1.)]
        logits=w["path_w"]@condition(text,embedding)+w["path_b"]
        logits=np.where(w["stage_ids"][:,0]==first,logits,-np.inf)
        i=int(np.argmax(logits))
        return [(int(f),float(edge)) for f,edge in zip(w["stage_ids"][i],w["stage_edges"][i]) if f>=0]

    def locate(self,family,words,vectors):
        if not len(words):return None
        w=self.weights
        features=np.stack([word_feature(word,vec) for (_,_,word),vec in zip(words,vectors)])
        h=np.maximum(0.,features@w["word_w"].T+w["word_b"])
        scores=(h@w["score_w"].T+w["score_b"])[:,family]
        hits=np.flatnonzero(scores>=w["threshold"])
        if not len(hits):return None
        i=int(hits[0])
        return i,float(scores[i])

