"""Train the local speech-to-phoneme and coarticulated oral-motion heads on BEAT2."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from character.clay_portrait.bind_acoustics import ROOT, RATE, OFFSETS, ORAL, CHECKPOINT, audio_features

def phones(path):
    text=path.read_text(encoding="utf8").split('name = "phones"',1)[1]
    found=re.findall(r'xmin\s*=\s*([\d.]+)\s+xmax\s*=\s*([\d.]+)\s+text\s*=\s*"([^"]*)"',text)
    return [(float(lo),float(hi),re.sub(r"\d","",name).upper() or "SIL") for lo,hi,name in found]

def records():
    data=ROOT/"assets/beat2"
    items=json.loads((data/"manifest.json").read_text())
    rows=[];names=set()
    readout=np.load(ROOT/"checkpoints/facial-readout.npz")
    for item in items:
        stem=item["id"];parts=phones(data/"words"/(stem+".TextGrid"));names.update(p for l,r,p in parts)
        with np.load(data/"pose"/(stem+".npz")) as arc:
            x=np.c_[arc["expressions"],arc["poses"][:,66:69]]
        y=np.clip((x-readout["centre"])/readout["scale"]@readout["weights"]+readout["average"],0,1)[:,ORAL].astype("f4")
        f=audio_features(data/"audio"/(stem+".wav"))
        count=min(len(f),int(len(y)*RATE/30))
        time=np.arange(count)/RATE;t=time*30;lo=t.astype(int);alpha=(t-lo).astype("f4")
        y=y[lo]*(1-alpha[:,None])+y[np.minimum(len(y)-1,lo+1)]*alpha[:,None]
        rows.append((stem,item["split"],f[:count],y,parts))
    vocab=sorted(names)
    return rows,vocab,readout["names"][ORAL]

def combine(rows,vocab,names):
    F=[];Y=[];P=[]
    for name,tag,f,y,parts in rows:
        if tag not in names:continue
        labels=np.full(len(f),vocab.index("SIL"),"i8")
        for lo,hi,p in parts:
            labels[round(lo*RATE):round(hi*RATE)]=vocab.index(p)
        F.append(f);Y.append(y);P.append(labels)
    return np.concatenate(F),np.concatenate(Y),np.concatenate(P)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--epochs",type=int,default=7);ap.add_argument("--threads",type=int,default=3)
    args=ap.parse_args()
    torch.manual_seed(193);torch.set_num_threads(args.threads);rng=np.random.default_rng(193)
    with threadpool_limits(args.threads):rows,vocab,names=records()
    X,Y,P=combine(rows,vocab,{"train"});xt,yt,pt=combine(rows,vocab,{"val","test"})
    runs={k:[r[0] for r in rows if r[1]==k] for k in ("train","val")};del rows
    print(len(X),len(xt),len(runs["train"]),len(runs["val"]),vocab,flush=True)
    mu=Y.mean(0);sd=np.maximum(.035,Y.std(0));y=(Y-mu)/sd;del Y
    net=nn.ModuleDict({"a":nn.Linear(40*len(OFFSETS),160),"b":nn.Linear(160,114),"phone":nn.Linear(114,len(vocab)),
                       "c":nn.Linear(114+3*len(vocab),110),"oral":nn.Linear(110,len(ORAL))})
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.001)
    def batch(x,p,i):
        x=x[np.clip(i[:,None]+OFFSETS,0,len(x)-1)].reshape(len(i),-1)
        h=torch.relu(net["b"](torch.relu(net["a"](torch.from_numpy(x)))))
        logit=net["phone"](h)
        q=np.ones((len(i),3,len(vocab)),"f4")*.002/len(vocab)
        for k,off in enumerate((-3,0,3)):
            for delta,v in ((-1,.18),(0,.64),(1,.18)):
                j=np.clip(i+off+delta,0,len(p)-1)
                q[np.arange(len(i)),k,p[j]]+=v
        q=torch.from_numpy(q)
        prediction=torch.softmax(logit.detach(),dim=-1)
        q=q*.84+prediction[:,None,:]*.16
        z=net["oral"](torch.relu(net["c"](torch.cat((h,q.flatten(1)),dim=1))))
        return logit,z
    def evaluate():
        yh=[];ph=[]
        for idx in np.array_split(np.arange(len(xt)),max(1,len(xt)//700)):
            l,z=batch(xt,pt,idx);ph.append(l.argmax(-1).numpy());yh.append(z.numpy()*sd+mu)
        yp=np.concatenate(yh);pp=np.concatenate(ph);c=[]
        for k in range(len(ORAL)):
            c.append(float(np.corrcoef(yt[:,k],yp[:,k])[0,1]))
        non_sil=pt!=vocab.index("SIL")
        return dict(validation_frame_accuracy=float(np.mean(pp==pt)),validation_speech_phone_accuracy=float(np.mean(pp[non_sil]==pt[non_sil])),
             mae=np.abs(yp-yt).mean(0),mean_mae=np.abs(yt-mu).mean(0),correlations=c)
    out=ROOT/"assets/likeness/private/clay-portrait/phonetics"
    out.mkdir(parents=True,exist_ok=True);best=-100
    for epoch in range(args.epochs):
        net.train()
        if epoch==4:
            for group in opt.param_groups:group["lr"]*=.45
        order=rng.permutation(len(X))
        for step in range(0,len(order),1024):
            idx=order[step:step+1024]
            logit,z=batch(X,P,idx)
            loss=nn.functional.cross_entropy(logit,torch.from_numpy(P[idx]))+.74*nn.functional.smooth_l1_loss(z,torch.from_numpy(y[idx]))
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        net.eval()
        with torch.no_grad():result=evaluate()
        score=result["validation_speech_phone_accuracy"]+.65*float(np.mean(result["correlations"]))
        print(epoch+1,round(result["validation_speech_phone_accuracy"],3),dict((str(names[k]),round(result["correlations"][k],3))
                for k in (2,4,9,15,16,17)),flush=True)
        if score>=best:
            best=score;model=dict(phones=np.asarray(vocab),oral_ids=np.array(ORAL),yscale=sd,ymean=mu)
            for k in net:model.update({k+"_w":net[k].weight.detach().numpy(),k+"_b":net[k].bias.detach().numpy()})
            temp=CHECKPOINT.with_suffix(".part.npz");np.savez_compressed(temp,**model);temp.replace(CHECKPOINT)
            report=dict(train_frames=len(X),validation_frames=len(xt),train_clips=runs["train"],heldout_clips=runs["val"],
                    source="BEAT2 released 30 Hz FLAME/jaw, original audio and TextGrid phoneme intervals",
                    speaker_overlap="Official clip split can contain the same speakers in both sets",epoch=epoch+1,
                    phone_frame_accuracy=result["validation_frame_accuracy"],non_silence_phone_accuracy=result["validation_speech_phone_accuracy"],
                    oral={str(key):dict(correlation=round(result["correlations"][k],4),mae=round(float(result["mae"][k]),4),
                        constant_mae=round(float(result["mean_mae"][k]),4)) for k,key in enumerate(names)})
            (out/"validation.json").write_text(json.dumps(report,indent=2),encoding="utf8")

if __name__=="__main__":main()
