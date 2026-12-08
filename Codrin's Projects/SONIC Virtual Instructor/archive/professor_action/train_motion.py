"""Fit the motion vocabulary on training speakers only, then teach the causal action model."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from professor_action.token_model import ActionLM, Codec, CONTEXT, Inference, SampledInference

def load_clips(data,deliberate,extra=None):
    clips=[]; paired_sources={}
    for f in sorted([*data.glob("*.npz"),*(deliberate.glob("*.npz") if deliberate else []),*(extra.glob("*.npz") if extra else [])]):
        with np.load(f,allow_pickle=False) as d:
            if "split" not in d:continue
            if "motion_start" in d and "motion_end" not in d:
                paired_sources[f.stem]=(Path(str(d["source"])).stem,int(d["motion_start"]))
            prompt=d["prompt"].astype("f4") if "prompt" in d else np.zeros(384,"f4")
            clips.append(dict(name=f.stem,split=str(d["split"]),frames=d["fsq"],features=d["features"],prompt=prompt,motion_end=int(d["motion_end"]) if "motion_end" in d else len(d["fsq"])))
    lengths={c["name"]:len(c["frames"]) for c in clips}
    for c in clips:
        if c["name"] in paired_sources:
            source,start=paired_sources[c["name"]]
            c["motion_end"]=start+lengths[source]
    return clips

def run(a):
    torch.manual_seed(193);torch.set_num_threads(a.threads)
    rng=np.random.default_rng(193);dev=a.device
    a.out.mkdir(parents=True,exist_ok=True)
    clips=load_clips(a.data,a.actions,a.extra)
    bank=np.load(a.prompt_bank)["prompts"].astype("f4") if a.prompt_bank else None
    train=[c for c in clips if c["split"]=="train"];val=[c for c in clips if c["split"]!="train"]
    if not train:raise ValueError("Training split is empty")
    if a.one_clip:train=[next(c for c in train if c["name"]==a.one_clip)]
    if a.complete and (len([c for c in train if not c["prompt"].any()])!=161 or
                       len([c for c in val if not c["prompt"].any()])!=10):
        raise ValueError("The complete BEAT2 train/evaluation split is required")
    def tensor(x):return torch.as_tensor(x,device=dev)
    def samples(group,maxrows):
        rows=np.concatenate([c["frames"] for c in group])
        return tensor(rows[rng.choice(len(rows),min(len(rows),maxrows),replace=False)]).float()/16
    data=samples(train,a.fit_rows)
    codec=Codec(a.vocab).to(dev)
    codec.fit(data,iters=a.kmeans)
    ids=torch.cat([codec.encode(x) for x in data.split(1024)])
    opt=torch.optim.AdamW(codec.residual.parameters(),lr=.002)
    for _ in range(a.codec_steps):
        idx=torch.randint(len(ids),(256,),device=dev)
        pred=codec(ids[idx]);target=data[idx]
        err=F.l1_loss(pred,target)+.45*F.l1_loss(pred.diff(dim=1),target.diff(dim=1))
        opt.zero_grad();err.backward();opt.step()
    for c in clips:
        with torch.no_grad():
            x=tensor(c["frames"]).float()/16
            c["ids"]=torch.cat([codec.encode(v) for v in x.split(1024)]).cpu().numpy()
    policy=ActionLM(a.vocab,clock=a.clock).to(dev);optim=torch.optim.AdamW(policy.parameters(),lr=.0005,weight_decay=.02)
    def batch(group,n):
        # Draw both speech and commands when available. Never cross a clip or speaker boundary.
        speech=[c for c in group if not c["prompt"].any()]
        acts=[c for c in group if c["prompt"].any()]
        X=np.zeros((n,CONTEXT,395 if a.clock else 394),"f4");P=np.zeros((n,384),"f4")
        R=np.zeros((n,CONTEXT),"f4");Y=np.zeros((n,CONTEXT,2),"i8");H=np.full_like(Y,a.vocab);V=np.zeros((n,CONTEXT),bool)
        for j in range(n):
            pool=acts if acts and (not speech or rng.random()<.4) else speech
            c=pool[rng.integers(len(pool))];end=rng.integers(1,len(c["ids"])+1);beg=max(0,end-CONTEXT);k=end-beg
            X[j,-k:,:394]=c["features"][beg:end];P[j]=c["prompt"];Y[j,-k:]=c["ids"][beg:end];V[j,-k:]=True
            if P[j].any():
                R[j,-k:]=np.maximum(0.,(c["motion_end"]-1-np.arange(beg,end))*.08)
            if bank is not None and not P[j].any() and rng.random()<.75:
                P[j]=bank[rng.integers(len(bank))]
            if a.clock:X[j,-k:,394]=np.clip(np.arange(beg,end)*.08/4,0.,3.)
            if beg:H[j,-k:]=c["ids"][beg-1:end-1]
            elif k>1:H[j,-k+1:]=c["ids"][0:end-1]
        return tuple(map(tensor,(X,P,H,V,Y,R)))
    def losses(group,n,training):
        x,p,h,valid,y,remaining=batch(group,n)
        # Corrupt a little dated motion history to reduce exposure bias during free-running playback.
        if training:
            drop=(torch.rand_like(valid,dtype=torch.float32)<.08)&valid
            if a.clock:drop=drop | ((torch.rand((len(h),1),device=h.device)<.24)&valid)
            h=torch.where(drop[...,None],torch.full_like(h,a.vocab),h)
        first,second,forecast=policy.logits(x,p,h,valid,y)
        lo=F.cross_entropy(first[valid],y[...,0][valid])+F.cross_entropy(second[valid],y[...,1][valid])
        if forecast is not None:lo=lo+.32*F.smooth_l1_loss(forecast[valid],remaining[valid])
        return lo,float((first[valid].argmax(-1)==y[...,0][valid]).float().mean())
    first_loss=None
    for i in range(a.steps):
        policy.train();loss,_=losses(train,a.batch,True)
        if first_loss is None:first_loss=loss.item()
        optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),1.0);optim.step()
        if i%100==0:print(i,round(loss.item(),3),flush=True)
    policy.eval();codec.eval()
    report=dict(train=[c["name"] for c in train],held_out=[c["name"] for c in val],training_steps=a.steps,
        vocab=a.vocab,params=sum(p.numel() for p in policy.parameters()),initial_loss=first_loss,final_loss=loss.item())
    with torch.no_grad():
        if val:
            rv=samples(val,4096)
            out=torch.cat([codec(codec.encode(v)) for v in rv.split(256)])
            report["heldout_codec_mae"]=float((rv-out).abs().mean())
            results=[losses(val,a.batch,False) for _ in range(12)]
            report["heldout_cross_entropy"]=float(np.mean([z.item() for z,_ in results]))
            report["heldout_first_id_accuracy"]=float(np.mean([acc for _,acc in results]))
    torch.save(dict(vocab=a.vocab,clock=a.clock,codec=codec.cpu().state_dict(),policy=policy.cpu().state_dict()),a.out/"action.pt")
    (a.out/"metrics.json").write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k not in ("train","held_out")},flush=True)
    if a.export:export(a.out)

def export(out,sampling=False):
    blob=torch.load(out/"action.pt",map_location="cpu",weights_only=True)
    k=blob["vocab"];codec=Codec(k);codec.load_state_dict(blob["codec"])
    net=ActionLM(k,clock=blob.get("clock",False));net.load_state_dict(blob["policy"])
    model=(SampledInference(net,codec) if sampling else Inference(net,codec)).eval()
    torch.backends.mha.set_fastpath_enabled(False)
    x=(torch.zeros(1,CONTEXT,net.speech.in_features),torch.zeros(1,384),torch.full((1,CONTEXT,2),k),torch.ones(1,CONTEXT,dtype=torch.bool))
    if sampling:x=x+(torch.zeros(1,2,k),)
    torch.onnx.export(model,x,str(out/"action-tokens.onnx"),opset_version=17,input_names=["features","prompt","history","valid"]+(["noise"] if sampling else []),output_names=["ids","frames"]+(["remaining"] if sampling and blob.get("clock",False) else []),**({"dynamo":False} if "dynamo" in __import__("inspect").signature(torch.onnx.export).parameters else {}))
    np.savez(out/"action-config.npz",vocab=k,context=CONTEXT)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--actions",type=Path)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cpu")
    p.add_argument("--steps",type=int,default=1800);p.add_argument("--vocab",type=int,default=256)
    p.add_argument("--codec-steps",type=int,default=450);p.add_argument("--kmeans",type=int,default=18)
    p.add_argument("--batch",type=int,default=32);p.add_argument("--fit-rows",type=int,default=40000)
    p.add_argument("--threads",type=int,default=3);p.add_argument("--complete",action="store_true")
    p.add_argument("--extra",type=Path);p.add_argument("--clock",action="store_true");p.add_argument("--prompt-bank",type=Path)
    p.add_argument("--export",action="store_true");p.add_argument("--one-clip")
    run(p.parse_args())

