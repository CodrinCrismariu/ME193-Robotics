"""Generate a whole-action latent from text. Only learned weights and motion bases ship."""
from pathlib import Path
import re
import zlib
import numpy as np
import onnxruntime as ort

def lexical(text):
    tokens=re.findall(r"[a-z]+",text.lower());v=np.zeros(512,"f4")
    for word in tokens+[" ".join(pair) for pair in zip(tokens,tokens[1:])]:
        h=zlib.crc32(word.encode());v[h%len(v)]+=1. if h&0x80000000 else -1.
    return v/max(1.,np.linalg.norm(v))

def condition(text,embedding):
    return np.r_[embedding,lexical(text)].astype("f4")

def interpolate(data,n):
    points=np.linspace(0,len(data)-1,n);lo=points.astype(int)
    return (data[lo]+(data[np.minimum(len(data)-1,lo+1)]-data[lo])*(points-lo)[:,None]).astype("f4")

class ActionPlan:
    def __init__(self,folder):
        root=Path(folder);opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
        opt.add_session_config_entry("session.intra_op.allow_spinning","0")
        self.net=ort.InferenceSession(str(root/"action-plan.onnx"),opt,providers=["CPUExecutionProvider"])
        with np.load(root/"action-plan.npz") as d:
            self.mean=d["mean"];self.basis=d["basis"];self.scale=d["scale"];self.alpha=d["alpha"]
            self.meaning_threshold=float(d["threshold"])
    def sample(self,text,embedding,rng):
        v=condition(text,embedding);shape=self.net.get_inputs()[0].shape[0]
        n=shape if isinstance(shape,int) else 20
        language=np.repeat(v[None],n,axis=0)
        latent=rng.standard_normal((n,len(self.scale))).astype("f4")
        schedule=np.linspace(len(self.alpha)-1,0,16,dtype=int)
        for i,k in enumerate(schedule):
            t=np.full((n,1),k/(len(self.alpha)-1),"f4")
            goal,activity,score,length=self.net.run(None,dict(text=language,state=latent,time=t))
            if i==0 and float(activity[0])<self.meaning_threshold:return None
            noise=(latent-self.alpha[k]**.5*goal)/(1-self.alpha[k])**.5
            nxt=self.alpha[schedule[i+1]] if i+1<len(schedule) else 1.
            latent=(nxt**.5*goal+(1-nxt)**.5*noise).astype("f4")
        # A learned verifier ranks generated latent samples against the language condition.
        _,_,score,length=self.net.run(None,dict(text=language,state=latent,time=np.zeros((n,1),"f4")))
        best=int(np.argmax(score.ravel()))
        seq=((latent[best]*self.scale)@self.basis+self.mean).reshape(72,-1)
        return interpolate(seq,int(np.clip(np.rint(length[best].item()),24,130)))

