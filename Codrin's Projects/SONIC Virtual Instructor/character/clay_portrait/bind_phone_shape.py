"""Estimate vowel and consonant lip shape contrasts from the measured BEAT2 articulators."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from character.clay_portrait.bind_acoustics import ROOT,RATE
from character.clay_portrait.bind_train_acoustics import phones

def train():
    root=ROOT/"assets/beat2";capture=np.load(ROOT/"checkpoints/facial-readout.npz")
    vocab=np.load(ROOT/"checkpoints/portrait-acoustic-face.npz")["phones"].tolist()
    counts=np.zeros(len(vocab));phase=np.linspace(0,1,9)
    total=np.zeros((len(vocab),len(phase),3));square=total.copy()
    held=[]
    for clip in json.loads((root/"manifest.json").read_text()):
        name=clip["id"]
        with np.load(root/"pose"/(name+".npz")) as data:
            x=np.c_[data["expressions"],data["poses"][:,66:69]]
        y=np.clip((x-capture["centre"])/capture["scale"]@capture["weights"]+capture["average"],0,1)
        # Anatomical opening, protrusion and horizontal stretch are independent
        # observed action-unit groups. Normalize each recording to remove its
        # speaker's rest-mouth offset before learning each phone's position.
        z=np.column_stack((y[:,24]-.78*y[:,26]+.20*y[:,33:35].mean(1),
                            y[:,37]+.24*y[:,31]-.14*y[:,45:47].mean(1),
                            y[:,45:47].mean(1)+.32*y[:,43:45].mean(1)-.35*y[:,37]))
        z=(z-np.median(z,axis=0))/np.maximum(.015,z.std(0))
        for a,b,p in phones(root/"words"/(name+".TextGrid")):
            if p not in vocab or p in ("SPN","SIL") or not .027<=b-a<=.55:continue
            i=vocab.index(p);t=np.clip((a+(b-a)*phase)*30,0,len(z)-1)
            j=t.astype(int);f=(t-j)[:,None];v=z[j]*(1-f)+z[np.minimum(j+1,len(z)-1)]*f
            if clip["split"]=="train":
                counts[i]+=1;total[i]+=v;square[i]+=v**2
            else:held.append((i,v))
    mean=total/np.maximum(1,counts[:,None,None])
    mid=mean[:,2:7].mean(1);eligible=counts>100
    scale=(np.percentile(mid[eligible],90,axis=0)-np.percentile(mid[eligible],10,axis=0))*.5
    center=np.median(mid[eligible],axis=0)
    def corr(a,b):return [float(np.corrcoef(a[:,i],b[:,i])[0,1]) for i in range(3)]
    a=np.array([values[4] for i,values in held]);b=np.array([mean[i,4] for i,values in held])
    f=ROOT/"checkpoints/portrait-phoneme-shapes.npz"
    np.savez_compressed(f,phones=np.asarray(vocab),means=mean.astype("f4"),scale=scale.astype("f4"),center=center.astype("f4"))
    for k in ('W','IY','UW','AH','M','P','F'):
        i=vocab.index(k);print(k,int(counts[i]),np.round((mid[i]-center)/scale,2))
    report=dict(labels=["opening","protrusion","spread"],train_tokens=int(counts.sum()),validation_tokens=len(held),
                validation_correlation_at_phone_centers=corr(a,b),phone_counts=dict(zip(vocab,counts.astype(int).tolist())))
    out=ROOT/"assets/likeness/private/clay-portrait/phonetics/shape-validation.json"
    out.write_text(json.dumps(report,indent=2),encoding="utf8");print(report['validation_correlation_at_phone_centers'])
if __name__=="__main__":
    with threadpool_limits(2):train()
