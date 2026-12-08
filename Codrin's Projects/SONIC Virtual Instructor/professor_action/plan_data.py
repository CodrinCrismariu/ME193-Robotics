"""Learn a global trajectory basis from recorded Kimodo SONICs for the diffusion prior."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch

from head_display.action_plan import condition,interpolate
from professor_action.action_examples import prompt_vector
from sonic import ROOT
from speech_features import Meaning

def prepare():
    root=ROOT/"data/professor-action";out=root/"diffusion-plans";out.mkdir(exist_ok=True)
    rng=np.random.default_rng(193);model=Meaning(threads=1)
    @lru_cache(None)
    def vector(t):return condition(t,prompt_vector(model,t))
    blob=torch.load(ROOT/"checkpoints/professor-action/action-final/action.pt",map_location="cpu",weights_only=True)["codec"]
    mean=blob["mean"].numpy();basis=blob["basis"].numpy()
    trajectories=[];labels=[];lengths=[];parents=[];vectors=[];label_names=[];index={}
    for f in sorted((root/"kimodo-validated").glob("*.npz")):
        with np.load(f) as d:
            m=json.loads(str(d["meta"]));z=d["fsq"].reshape(-1,256).astype("f4")/16
        label=tuple(m["families"]+[m["side"]])
        if label not in index:index[label]=len(index)+1;label_names.append(label)
        n=len(trajectories);trajectories.append(interpolate((z-mean)@basis,72).ravel())
        labels.append(index[label]);lengths.append(len(z))
        descriptors=[fam.replace("_"," ") for fam in m["families"]]
        side=m["side"];direction="" if side=="none" else side+" "
        short=" then ".join([direction+descriptors[0],*descriptors[1:]])
        texts=[" then ".join(m["texts"]),short,
               "Please demonstrate a "+short+".","Show a "+short+" while explaining it.",
               "What does a "+short+" look like?","Teach the class about a "+short+"."]
        if side=="right":texts+=["Explain what a "+" then ".join(descriptors)+" is."]
        with np.load(root/"kimodo-speech"/(f.stem+"-speaking.npz")) as q:texts.append(str(q["text"]))
        for s in dict.fromkeys(texts):parents.append(n);vectors.append(vector(s))
    negative=[]
    for fam in sorted({x for name in label_names for x in name[:-1]}):
        label=fam.replace("_"," ")
        for s in ("Explain "+label+" in words only.","Just describe the "+label+" without performing it.",
                  "Keep your body relaxed while you talk about "+label+".","Please skip showing the "+label+".",
                  "Discuss "+label+" without demonstrating it.","Tell me about "+label+" and leave the demonstration out."):
            negative.append(vector(s))
    lines=list(map(json.loads,(root/"distillation/voice-lines.jsonl").read_text().splitlines()))
    for i in rng.choice(len(lines),140,replace=False):
        s=lines[i];negative.append(vector("Tell me about "+s["topic"]+"."))
        negative.append(vector(s["text"]))
    with threadpool_limits(limits=3):
        pca=PCA(n_components=128,svd_solver="randomized",n_oversamples=24,random_state=193)
        data=np.stack(trajectories);code=pca.fit_transform(data).astype("f4")
    scale=np.maximum(code.std(axis=0),.05).astype("f4")
    np.savez_compressed(out/"train.npz",code=code/scale,labels=labels,lengths=lengths,parents=parents,
                        text=vectors,negative=negative)
    np.savez_compressed(out/"basis.npz",basis=pca.components_.astype("f4"),mean=pca.mean_.astype("f4"),scale=scale)
    (out/"training.json").write_text(json.dumps(dict(trajectories=len(code),captions=len(vectors),labels=label_names,
                                              explained=float(pca.explained_variance_ratio_.sum())),indent=2))
    print("trajectories",len(code),"captions",len(vectors),"variance",pca.explained_variance_ratio_.sum())
if __name__=="__main__":prepare()

