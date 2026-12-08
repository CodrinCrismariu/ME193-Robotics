"""Learn which spoken word cues a deliberate motion from acoustically aligned Kimodo and Qwen takes."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torch.nn import functional as F

from head_display.speech_cue import word_feature
from sonic import ROOT
from speech_features import Meaning


def train(out):
    torch.set_num_threads(2);torch.manual_seed(193)
    rng=np.random.default_rng(193)
    base=ROOT/"data/professor-action";folder=base/"diffusion-plans"
    align={r["id"]:r for r in map(json.loads,(ROOT/"runs/professor-action/motion-speech/aligned-audit.jsonl").read_text().splitlines())}
    labelbank=json.loads((folder/"training.json").read_text())["labels"]
    families=sorted({row[0] for row in labelbank});FAM=len(families)
    items=np.load(folder/"train.npz");per_clip=np.array([families.index(labelbank[k-1][0]) for k in items["labels"]])
    intent=LogisticRegression(C=18,max_iter=400).fit(items["text"],per_clip[items["parents"]])
    paths=sorted({tuple(row[:-1]) for row in labelbank})
    path_per_clip=np.array([paths.index(tuple(labelbank[k-1][:-1])) for k in items["labels"]])
    path_model=LogisticRegression(C=18,max_iter=400).fit(items["text"],path_per_clip[items["parents"]])
    stages=np.full((len(paths),max(map(len,paths))),-1,dtype="i4")
    edges=np.ones_like(stages,dtype="f4");lengths={key:[] for key in paths}
    for i,path in enumerate(paths):
        stages[i,:len(path)]=[families.index(family) for family in path]
    meaning=Meaning(threads=1);cache={}
    def encode(text):
        if text not in cache:
            words=re.findall("[a-z]+(?:'[a-z]+)*",text.lower())
            vec=meaning.encode([(0,0,w) for w in words])
            cache[text]=np.stack([word_feature(w,v) for w,v in zip(words,vec)])
        return cache[text]
    supervised={};bags={}
    for f in sorted((base/"kimodo-speech").glob("*.npz")):
        with np.load(f) as pair, np.load(base/"kimodo-validated"/str(pair["source"])) as source:
            meta=json.loads(str(source["meta"]));fam=families.index(meta["families"][0])
            lengths[tuple(meta["families"])].append(np.cumsum(meta["seconds"])/sum(meta["seconds"]))
            for name,desc in zip(meta["families"],meta["texts"]):
                bags[desc]=families.index(name)
            row=align[str(pair["audio_id"])];q=source["pose"].astype("f4")
            limit=min(len(q),round(meta["seconds"][0]*50))
            peak=int(np.argmax(gaussian_filter1d(np.linalg.norm(q[:limit,7:]-q[0,7:],axis=1),3)))
            when=(int(pair["motion_start"])-int(pair["audio_start"]))*0.08+peak/50
            words=row["words"];i=min(range(len(words)),key=lambda t:abs((words[t]["start"]+words[t]["end"])/2-when))
            text=row["text"];vector=encode(text)
            if len(vector)!=len(words):continue
            supervised[(text,fam,i)]=(vector,fam,i)
    if len(supervised)<25:raise ValueError("Missing matched word and motion examples")
    X=[];Y=[];I=[];dev=[];bag_x=[];bag_y=[]
    for j,(v,fam,idx) in enumerate(supervised.values()):
        if j%7==5:dev.append((v,fam,idx));continue
        X.extend(v);I.extend([fam]*len(v));Y.extend([float(i==idx) for i in range(len(v))])
    # Language-only paraphrases annotate the first salient word. Physical targets come
    # from the recordings above. No descriptions or annotated words ship to the board.
    examples=0
    extras=(base/"gesture-language.tsv").read_text(encoding="utf-8-sig").splitlines()[1:]
    stems=[r["text"].strip() for r in align.values()]
    for row in extras:
        if not row.strip():continue
        name,descriptions=row.split("\t");fam=families.index(name)
        for desc in descriptions.split("|"):
            before,_,rest=desc.partition("[");cue,_,rest=rest.partition("]")
            plain=before+cue+rest
            cue_index=len(re.findall("[a-z]+(?:'[a-z]+)*",before.lower()));examples+=1
            for prefix in ("",stems[int(rng.integers(len(stems)))].split(",")[0]+". "):
                v=encode(prefix+plain);at=cue_index+len(re.findall("[a-z]+(?:'[a-z]+)*",prefix.lower()))
                X.extend(v);I.extend([fam]*len(v));Y.extend([float(i==at) for i in range(len(v))])
    for i,path in enumerate(paths):
        edges[i,:len(path)]=np.median(lengths[path],axis=0)
    for text,fam in bags.items():
        v=encode(text);bag_x.append(torch.from_numpy(v));bag_y.append(fam)
    general=[r for r in map(json.loads,(base/"distillation/accepted-round2.jsonl").read_text().splitlines())
             if r["topic"] in {"encoder","camera","feedback","microphone","calibration","torque","battery","audio","quaternion","timing"}]
    negatives=[]
    for j in rng.choice(len(general),min(140,len(general)),replace=False):negatives.extend(encode(general[j]["text"]))
    # Neutral and unrelated words appear with every action condition.
    neg=torch.from_numpy(np.stack(negatives));x=torch.from_numpy(np.stack(X));y=torch.tensor(Y);idx=torch.tensor(I)
    b=torch.nn.utils.rnn.pad_sequence(bag_x,batch_first=True);length=torch.tensor([len(v) for v in bag_x]);by=torch.tensor(bag_y)
    mask=torch.arange(b.shape[1])[None]<length[:,None]
    model=nn.Sequential(nn.Linear(x.shape[-1],120),nn.ReLU(),nn.Linear(120,FAM))
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.003)
    pos=torch.where(y==1)[0]
    for k in range(1000):
        ids=torch.cat((torch.randint(len(x),(128,)),pos[torch.randint(len(pos),(48,))]))
        bi=torch.randint(len(b),(24,));wb=model(b[bi]);peak=wb.masked_fill(~mask[bi,:,None],-20).amax(1)
        logits=model(x[ids])[torch.arange(len(ids)),idx[ids]]
        loss=F.binary_cross_entropy_with_logits(logits,y[ids])+.45*F.cross_entropy(peak,by[bi])+.35*F.softplus(model(neg[torch.randint(len(neg),(96,))])).mean()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        opt_thresh=np.arange(-.5,3.6,.25)
        def quality(t):
            hits=0
            for v,fam,i in dev:
                where=np.flatnonzero(model(torch.from_numpy(v))[:,fam].detach().numpy()>=t)
                hits+=bool(len(where) and abs(int(where[0])-i)<=1)
            return hits
        threshold=float(max(opt_thresh,key=lambda t:(quality(t),-abs(t-.75))))
    out.mkdir(exist_ok=True,parents=True)
    fp=lambda x:x.detach().numpy().astype("f4")
    np.savez_compressed(out/"speech-cue.npz",prompt_w=intent.coef_.astype("f4"),prompt_b=intent.intercept_.astype("f4"),
        word_w=fp(model[0].weight),word_b=fp(model[0].bias),score_w=fp(model[2].weight),score_b=fp(model[2].bias),
        families=np.array(families),threshold=threshold,stage_ids=stages,stage_edges=edges,
        path_w=path_model.coef_.astype("f4"),path_b=path_model.intercept_.astype("f4"))
    info=dict(acoustically_aligned_unique_targets=len(supervised),teacher_trajectory_pairs=len(list((base/"kimodo-speech").glob("*.npz"))),
        instruction_captions=len(items["parents"]),annotated_language_paraphrases=examples,caption_bags=len(bag_x),neutral_words=len(neg),development_lines=len(dev),
        within_one_word_on_development=quality(threshold),threshold=threshold)
    (out/"cue-training.json").write_text(json.dumps(info,indent=2));print(info,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);train(p.parse_args().out)

