"""Sample multi-joint speech phrases from a learned conditional Gaussian mixture.

The checkpoint stores moments of continuous trajectories, conditioned on acoustic
and word features. It contains no demonstration sequences or playable clips.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import solve_triangular
from hand_participation import Participation
from speech_features import RATE,Meaning,acoustic,waveform
from echo_motion import word_times
from sonic import ROOT

KNOTS=11
STRIDE=3
OVERLAP=3
ADVANCE=KNOTS-OVERLAP
WIDTH=17
SEM=8


def phrase_features(features,starts,projection,center):
    # Compare local word meaning and stressed syllables in three parts of a phrase.
    small=np.c_[(features[:,:384]-center) @ projection,features[:,384:391]]
    offsets=np.arange((KNOTS-1)*STRIDE+1)
    chunks=np.array_split(offsets,3)
    values=[]
    for off in chunks:
        rows=small[(starts[:,None]+off).clip(0,len(small)-1)]
        values.extend((rows.mean(axis=1),rows[:,:,SEM:SEM+2].max(axis=1)))
    return np.concatenate(values,axis=1)


def timing_features(features,projection,center):
    meaning=(features[:,:384]-center)@projection
    acoustic=features[:,384:]
    acoustic=(acoustic-acoustic.mean(0))/np.maximum(.04,acoustic.std(0))
    x=np.c_[meaning,acoustic].clip(-4,4)
    points=np.arange(len(x))[:,None]+np.array([-3,-1,0,1,3])
    return x[points.clip(0,len(x)-1)].reshape(len(x),-1)


def phrasing_clock(features,times,weights):
    x=timing_features(features,weights["sem_projection"],weights["sem_center"])
    # Predict the pace from real speech. Keep learned timing local to each
    # phrase by pinning the endpoints, so silence cannot accumulate clock drift.
    pace=np.exp(np.clip(x@weights["timing_reg"],-.85,.85))
    frame_times=np.arange(len(pace)+1)/RATE
    running=np.r_[0,pace.cumsum()]/RATE
    anchors=np.unique(np.r_[np.arange(0,len(pace),STRIDE*ADVANCE),len(pace)])
    adjusted=np.interp(np.interp(times,frame_times,running),running[anchors],frame_times[anchors])
    return adjusted


class Phrasing:
    def __init__(self):
        with np.load(ROOT/"checkpoints/phrasing.npz",allow_pickle=False) as state:
            self.weights={k:state[k] for k in state.files}
        self.meaning=Meaning()
        self.participation=Participation()

    def conditions(self,reply,voice):
        samples=waveform(voice)
        seconds=len(samples)/16000
        words,_=word_times(reply,voice,seconds)
        n=max(2,int(np.ceil(seconds*RATE)))
        t=np.arange(n)/RATE
        return np.c_[self.meaning.frames(words,t),acoustic(samples,t,words)]

    def sample(self,features,seed,times):
        w=self.weights
        rng=np.random.default_rng(seed)
        ends=(KNOTS-1)*STRIDE
        starts=np.arange(0,max(1,len(features)-ends)+ADVANCE*STRIDE-1,ADVANCE*STRIDE)
        cond=phrase_features(features,starts,w["sem_projection"],w["sem_center"])
        cond=((cond-w["fc"])/w["fs"]).clip(-3,3)
        joint_count=(len(starts)-1)*ADVANCE+KNOTS
        path=np.zeros((joint_count,WIDTH))
        for i,f in enumerate(cond):
            at=i*ADVANCE
            overlap=path[at:at+OVERLAP].reshape(-1)
            c=np.r_[f,overlap] if i else f
            prefix="continued" if i else "initial"
            distance=c[None]-w[prefix+"_mean"]
            score=[]
            for delta,scale,offset in zip(distance,w[prefix+"_chol"],w[prefix+"_log_prior"]):
                z=solve_triangular(scale,delta,lower=True,check_finite=False)
                score.append(offset-.5*float(z@z))
            # Soft posteriors preserve several plausible trajectories for the same reply.
            logits=np.array(score)/(.72 if i==0 else 1.35)
            prob=np.exp(logits-logits.max())
            k=rng.choice(len(prob),p=prob/prob.sum())
            mu=w["ym"][k]+w[prefix+"_reg"][k]@distance[k]
            sample=mu+w[prefix+"_noise"][k]@rng.standard_normal(len(mu))
            sample=sample.reshape(KNOTS,WIDTH)
            if i:
                fade=np.linspace(0,1,OVERLAP)[:,None]
                sample[:OVERLAP]=overlap.reshape(OVERLAP,WIDTH)*(1-fade)+sample[:OVERLAP]*fade
            path[at:at+KNOTS]=sample
        path=path*w["ys"]+w["yc"]
        curve=PchipInterpolator(np.arange(len(path))*STRIDE/RATE,path,axis=0)
        clock=phrasing_clock(features,times,w)
        return np.clip(curve(np.clip(clock,0,(len(path)-1)*STRIDE/RATE)),w["low"],w["high"])

    def apply(self,joints,features,seed):
        q=joints.copy()
        style=self.sample(features,seed,np.arange(len(q))/30)
        # The human upper-body fit supplies arm phrasing. The direct G1 model
        # keeps its balance reference and contributes torso and arm timing.
        weight=np.array([.45,.45,.40]+[.77]*14)
        q[:,12:]=q[:,12:]*(1-weight)+style*weight
        return self.participation.apply(q,features,seed)
