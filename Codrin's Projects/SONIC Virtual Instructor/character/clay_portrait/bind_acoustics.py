"""Acoustically align the spoken take and infer recorded oral articulation at 50 Hz."""
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]

RATE=50
OFFSETS=np.array([-4,-2,-1,0,1,2,4])
ORAL=[22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48]
CHECKPOINT=ROOT/"checkpoints/portrait-acoustic-face.npz"


@lru_cache(maxsize=1)
def filterbank():
    hz=np.linspace(0,8000,257)
    hz_to_mel=lambda x:2595*np.log10(1+x/700)
    edges=700*(10**(np.linspace(hz_to_mel(65),hz_to_mel(7650),42)/2595)-1)
    l,c,r=edges[:-2,None],edges[1:-1,None],edges[2:,None]
    return np.maximum(0,np.minimum((hz-l)/(c-l),(r-hz)/(r-c))).T.astype("f4")


def audio_features(path):
    raw,sr=sf.read(path,dtype="float32",always_2d=True)
    wave=raw.mean(1)
    if sr!=16000:
        g=math.gcd(sr,16000)
        wave=signal.resample_poly(wave,16000//g,sr//g).astype("f4")
    count=max(2,round(len(wave)/320))
    padded=np.pad(wave,(200,520));windows=np.lib.stride_tricks.sliding_window_view(padded,400)[::320][:count]
    power=abs(np.fft.rfft(windows*np.hanning(400),512,axis=1))**2
    mel=np.log(np.maximum(1.e-8,power.astype("f4")@filterbank()))
    # Preserve dynamics and remove spectral coloration / level of this microphone.
    return ((mel-np.percentile(mel,70,axis=0).astype("f4"))/4.).clip(-5,4).astype("f4")


def align_phone_frames(logit,tokens,path_prior=None):
    """Forced left-to-right frame alignment with optional lexical word-time anchors."""
    n=len(logit);m=len(tokens)
    if not m or m>n:return None
    acoustic=logit[:,np.array(tokens)]
    if path_prior is not None:acoustic=acoustic+path_prior
    previous=np.full(m,-1.e20);previous[0]=acoustic[0,0]
    record=np.zeros((n,m),np.uint8)
    for i in range(1,n):
        advance=np.r_[-1.e20,previous[:-1]]-.22
        go=advance>previous
        previous=acoustic[i]+np.where(go,advance,previous)
        record[i]=go
    j=m-1;path=np.empty(n,dtype=int)
    for i in range(n-1,-1,-1):
        path[i]=j;j-=int(record[i,j])
    return path if j==0 else None


@lru_cache(maxsize=1)
def dictionary():
    result={}
    with gzip.open(ROOT/"checkpoints/portrait-cmudict.dict.gz","rt",encoding="utf8") as stream:
        for line in stream:
            pieces=line.split("#",1)[0].split()
            if len(pieces)<2:continue
            name=pieces[0]
            if "(" not in name:result[name]=[re.sub(r"\d","",v) for v in pieces[1:]]
    return result


@lru_cache(maxsize=1)
def parameters():
    with np.load(CHECKPOINT,allow_pickle=False) as archive:
        return {k:archive[k] for k in archive.files}


@lru_cache(maxsize=1)
def shape_dictionary():
    with np.load(ROOT/"checkpoints/portrait-phoneme-shapes.npz",allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def affine(x,p,name):return x@p[name+"_w"].T+p[name+"_b"]


def forward_frames(features):
    p=parameters()
    idx=np.clip(np.arange(len(features))[:,None]+OFFSETS,0,len(features)-1)
    x=features[idx].reshape(len(idx),-1)
    h=np.maximum(0,affine(x,p,"a"));h=np.maximum(0,affine(h,p,"b"))
    logit=affine(h,p,"phone")
    return h,(logit-logsumexp(logit,axis=1,keepdims=True))


def transcript(wav,word_spans=None):
    voice=wav.with_name("voice.json");result=wav.with_name("result.json");reply=wav.with_name("reply.txt")
    data=json.loads(result.read_text("utf8")) if result.is_file() else {}
    words=word_spans if word_spans is not None else data.get("metrics",{}).get("word_spans",[])
    spoken=json.loads(voice.read_text("utf8")).get("spoken_text","") if voice.is_file() else ""
    if not spoken and reply.is_file():
        from voice.speech import spoken_form
        spoken=spoken_form(reply.read_text("utf8"))
    tokens=re.findall(r"[a-z]+(?:'[a-z]+)*",spoken.lower())
    if len(words)!=len(tokens):words=[]
    return tokens,words


def phonetics(wav,logit,p,word_spans=None):
    vocab={str(name):idx for idx,name in enumerate(p["phones"])}
    tags,windows=transcript(wav,word_spans);lex=dictionary();sequence=[vocab["SIL"]];owners=[-1]
    for i,name in enumerate(tags):
        pronunciation=lex.get(name)
        if pronunciation is None:
            for suffix,ending in (("er",["ER"]),("ing",["IH","NG"]),("ed",["D"]),("s",["Z"])):
                if not name.endswith(suffix):continue
                stem=name[:-len(suffix)]
                base=lex.get(stem) or lex.get(stem+"e")
                if base:
                    pronunciation=base+ending;break
        pronunciation=pronunciation or ["SPN"]
        sequence.extend(vocab.get(k,vocab["SPN"]) for k in pronunciation);owners.extend([i]*len(pronunciation))
        # Word-boundary silence can be skipped in continuous speech. The Viterbi
        # alignment places it only across a detected CTC gap long enough to breathe.
        if windows and i+1<len(tags) and windows[i+1]["start"]-windows[i]["end"]>.11:
            sequence.append(vocab["SIL"]);owners.append(-1)
    if len(sequence)==1:return None,[]
    sequence.append(vocab["SIL"]);owners.append(-1)
    prior=None
    if windows:
        clock=np.arange(len(logit))[:,None]/RATE;bounds=np.array([(windows[j]["start"]-.12,windows[j]["end"]+.12)
                if j>=0 else (-1e6,1e6) for j in owners])
        excess=np.maximum(0,bounds[:,0]-clock)+np.maximum(0,clock-bounds[:,1])
        prior=-(excess/.057)**2
    if vocab["SPN"] in sequence:
        logit=logit.copy()
        logit[:,vocab["SPN"]]=logsumexp(logit[:,[k for k in range(len(vocab)) if k!=vocab["SIL"]]],axis=1)-2.2
    best=align_phone_frames(logit,sequence,prior)
    if best is None:return None,[]
    track=np.asarray(sequence)[best];events=[]
    for j,(token,word) in enumerate(zip(sequence,owners)):
        r=np.flatnonzero(best==j)
        if len(r):events.append(dict(phone=str(p["phones"][token]),word_index=word,word=tags[word] if word>=0 else "",
                                     start=float(r[0]/RATE),end=float((r[-1]+1)/RATE)))
    return track,events


def conditioning(phones,n):
    return np.column_stack([phones[np.clip(np.arange(len(phones))+d,0,len(phones)-1)]
                            for d in (-3,0,3)]).reshape(len(phones),n*3)


class AcousticTake:
    def __init__(self,wave,word_spans=None):
        self.events=[];self.channels=None;self.seal=None;self.dental=None;self.geometry=None
        if not wave:return
        p=parameters();f=audio_features(wave);hidden,logit=forward_frames(f);n=len(p["phones"])
        labels,self.events=phonetics(Path(wave),logit,p,word_spans)
        posterior=np.exp(logit)
        self.mel, self.phone_hidden, self.phone_posterior = f, hidden, posterior
        if labels is not None:
            aligned=gaussian_filter1d(np.eye(n,dtype="f4")[labels],1.10,axis=0,mode="nearest")
            phone=.84*aligned+.16*posterior
        else:phone=posterior
        state=np.column_stack((hidden,conditioning(phone,n)))
        z=affine(np.maximum(0,affine(state,p,"c")),p,"oral")
        calibrated=z*p["yscale"]+p["ymean"]
        # Regression averages ambiguous closures. Restore within-take contrast
        # only up to the variance observed in the captured training coordinates.
        gain=np.clip(p["yscale"]/np.maximum(calibrated.std(0),.025),1,1.85)
        self.channels=np.clip((calibrated-calibrated.mean(0))*gain+calibrated.mean(0),0,1).astype("f4")
        self.oral_ids=p["oral_ids"].astype(int)
        dental_ids=np.isin(p["phones"],["F","V"])
        self.dental=(phone[:,dental_ids].sum(1)).astype("f4")
        shapes=shape_dictionary()
        if not np.array_equal(shapes["phones"],p["phones"]):raise ValueError("Mismatched acoustic / shape vocabularies")
        reference=shapes["means"];geometry=phone@reference[:,4]
        clock=np.arange(len(f))/RATE
        for event in self.events:
            take=(clock>=event["start"])&(clock<event["end"])
            if not take.any():continue
            label=list(p["phones"]).index(event["phone"])
            phase=np.clip((clock[take]-event["start"])/max(1.e-5,event["end"]-event["start"])*8,0,8)
            j=phase.astype(int);frac=(phase-j)[:,None]
            geometry[take]=reference[label,j]*(1-frac)+reference[label,np.minimum(j+1,8)]*frac
        self.geometry=np.tanh((gaussian_filter1d(geometry,1.03,axis=0,mode="nearest")-shapes["center"])/(1.30*shapes["scale"]))
        seal=np.zeros(len(f))
        if labels is not None:
            clock=np.arange(len(f))/RATE
            for event in self.events:
                if event["phone"] not in ("B","P","M","SIL"):continue
                start,end=event["start"],event["end"];duration=end-start
                # Bilabial stops release into the following sound. The contact
                # solve alone is anatomical; the phone and timing were inferred.
                center=start+(.48 if event["phone"]=="M" else .30)*duration
                hold=max(.020,min(.095,.37*duration))
                if event["phone"]=="SIL":
                    if duration<.085:continue
                    lo=start+.028;hi=max(lo,end-.035);attack=.080;release=.072
                else:
                    lo=center-hold/2;hi=center+hold/2;attack=.058;release=.055
                dist=np.maximum(0,lo-clock)/attack+np.maximum(0,clock-hi)/release
                ramp=np.where(dist>=1,0,(1-np.clip(dist,0,1))**2*(1+2*np.clip(dist,0,1)))
                seal=np.maximum(seal,ramp)
        else:
            idx=[str(x) in ("B","P","M","SIL") for x in p["phones"]]
            seal=np.clip((posterior[:,idx].sum(1)-.23)/.65,0,1)
        self.seal=seal.astype("f4")


    def sample(self,t):
        out=np.zeros(56,"f4")
        if self.channels is None:return out
        time=np.clip(t*RATE,0,len(self.channels)-1);k=int(time);j=min(k+1,len(self.channels)-1);a=time-k
        out[self.oral_ids]=self.channels[k]*(1-a)+self.channels[j]*a
        out[51]=self.seal[k]*(1-a)+self.seal[j]*a
        out[52]=self.dental[k]*(1-a)+self.dental[j]*a
        out[53:56]=self.geometry[k]*(1-a)+self.geometry[j]*a
        return out
