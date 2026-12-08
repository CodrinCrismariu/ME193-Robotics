"""Reply-timed speech gestures and joint-space composition with an explicit instruction."""
from pathlib import Path
import numpy as np
from action_diffusion import control_tokens
from cospeech import SpeechMotion
from speech_features import Meaning, RATE, acoustic, estimate_words, waveform
from sonic import REST, ROOT, FPS, g1_observations, rollout

EXPLAIN="gesture along with the spoken explanation"


def timed_features(meaning,reply,voice):
    if voice:
        x=waveform(voice)
        seconds=len(x)/16000
        word_file=Path(voice).with_name("word-times.tsv")
        entries=[]
        if word_file.exists():
            for line in word_file.read_text(encoding="utf-8-sig").splitlines():
                t,word=line.split("\t",1)
                if word.strip():
                    entries.append((float(t),word.strip().lower()))
        if entries:
            words=[(t,entries[i+1][0] if i+1<len(entries) else seconds,w) for i,(t,w) in enumerate(entries)]
            timing="synthesizer word boundaries"
        else:
            words=estimate_words(reply,seconds)
            timing="length-weighted word boundaries with measured audio"
    else:
        seconds=max(2,len(reply.split())/2.65)
        words=estimate_words(reply,seconds)
        timing="estimated word boundaries without audio"
        x=np.zeros(max(1,round(seconds*16000)),np.float32)
    times=np.arange(max(12,int(np.ceil(seconds*RATE))))/RATE
    feats=np.c_[meaning.frames(words,times),acoustic(x,times,words)]
    return feats,{"speech_seconds":round(seconds,3),"word_timing":timing,"spoken_words":len(words)}


class Expressive:
    def __init__(self,encoder):
        self.net=SpeechMotion.load(ROOT/"checkpoints/cospeech.pt")
        self.meaning=Meaning()
        self.encoder=encoder
        obs=g1_observations(REST[None],np.array([[1,0,0,0]]),[0])
        self.neutral=self.encoder.run(None,{"obs_dict":obs})[0][0]

    def encode(self,poses):
        obs=g1_observations(poses[:,7:],poses[:,3:7],np.arange(0,len(poses),4))
        return np.concatenate([self.encoder.run(None,{"obs_dict":row[None]})[0] for row in obs])

    def speech(self,reply,voice,seed):
        feats,details=timed_features(self.meaning,reply,voice)
        return (*self.net.generate(feats,seed),details)

    def fade(self,z):
        phase=np.arange(len(z))/RATE
        f=np.minimum(phase/.32,(phase[-1]-phase)/.28).clip(0,1)
        return self.neutral+(z-self.neutral)*f[:,None]

    def compose(self,explicit,spoken,upper,robot,decoder):
        # Integrate the intentional movement, then apply a learned speech residual
        # to joints with spare excursion. The envelope is derived from the actual
        # generated trajectory, so the same algorithm works for any command.
        original_tokens=control_tokens(explicit)
        ref=rollout(original_tokens,robot,decoder)[:-1]
        n=len(explicit)
        count=min(n,len(upper))
        if count<2:
            return explicit
        layout=np.arange(len(ref))
        reference=ref[:,7+12:]
        diff=np.quantile(abs(reference-REST[12:]),.85,axis=0)
        weights=np.zeros(17)
        weights[:3]=.42/(1+(diff[:3]/.18)**3)
        for arm in (slice(3,10),slice(10,17)):
            movement=np.linalg.norm(diff[arm][:4])
            weights[arm]=.78/(1+(movement/.8)**4)
        speak=np.stack([np.interp(layout,np.arange(count)*4,v) for v in upper[:count].T],axis=1)
        envelope=np.minimum(layout/16,(count*4-layout)/14).clip(0,1)
        mod=ref.copy()
        mod[:,19:]=reference+(speak-REST[12:]).clip(-2.,2.)*weights*envelope[:,None]
        # Re-encode only the change; preserve the command model's own native tokens.
        changed=explicit+(.90*(self.encode(mod)-self.encode(ref)))
        if len(spoken)>n:
            tail=spoken[n:].copy()
            alpha=np.minimum(np.arange(len(tail))/5,1.)[:,None]
            tail=changed[-1:]*(1-alpha)+tail*alpha
            changed=np.concatenate([changed,tail])
        return changed.clip(-1,15/16)

