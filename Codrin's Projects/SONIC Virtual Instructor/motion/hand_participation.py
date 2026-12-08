"""Generate continuous paired-arm poses with a motion-capture-trained switching regression."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp
from scipy.interpolate import PchipInterpolator
from motion.speech_features import RATE
from motion.sonic import ROOT

HOP=7


def speech_inputs(features,projection,center):
    sound=features[:,384:391]
    sound=(sound-sound.mean(0))/np.maximum(.045,sound.std(0))
    semantic=(features[:,:384]-center)@projection
    return gaussian_filter1d(np.c_[semantic,sound].clip(-4,4),2,axis=0,mode="nearest")


class Participation:
    def __init__(self, path=None):
        with np.load(path or ROOT/"checkpoints/participation.npz",allow_pickle=False) as d:
            self.w={k:d[k] for k in d.files}

    def apply(self,q,features,seed,*,pose_fps=30,variation=True):
        w=self.w
        cond=speech_inputs(features,w["projection"],w["center"])
        grid=np.arange(0,len(cond),HOP)
        rng=np.random.default_rng(np.random.SeedSequence([seed,1747]))
        # All hidden regimes, persistence, speech distributions and paired-arm
        # decoders are fitted. There are no named hand states in this representation.
        dx=cond[grid,None,:]-w["smean"]
        likelihood=-.5*(np.log(w["svar"])+dx**2/w["svar"]).sum(axis=2)
        log_trans=np.log(w["transition"])
        filters=[]
        for value in likelihood:
            start=np.log(w["start"]) if not filters else logsumexp(filters[-1][:,None]+log_trans,axis=0)
            post=start+value
            filters.append(post-logsumexp(post))
        states=np.empty(len(grid),int)
        for i in range(len(grid)-1,-1,-1):
            p=filters[i].copy()
            if i+1<len(grid):
                p+=log_trans[:,states[i+1]]
            states[i]=rng.choice(len(p),p=np.exp(p-logsumexp(p)))

        t=np.arange(len(q))/pose_fps
        at=np.minimum(np.rint(t*RATE).astype(int),len(cond)-1)
        inputs=np.c_[(q[:,15:]-w["qc"])/w["qs"],cond[at]]
        # Interpolate whole coordinate maps between latent knots so state changes
        # have continuous positions and velocities on the higher-rate control grid.
        knots=grid/RATE
        mix=np.empty((len(t),len(w["start"])))
        for k in range(mix.shape[1]):
            mix[:,k]=np.interp(t,knots,(states==k).astype(float))
        mix=gaussian_filter1d(mix,2.4,axis=0,mode="nearest")
        y=np.zeros((len(t),14))
        for k in np.unique(states):
            prediction=(inputs-w["xm"][k])@w["coef"][k]+w["ym"][k]
            y+=prediction*mix[:,k,None]
        # Regressing the mean alone damps conversational strokes. Draw the
        # missing temporal variation from the same motion-capture fit.
        if variation:
            dt=int(w["lag"])/RATE
            kt=np.arange(max(3,int(np.ceil(t[-1]/dt))+1))*dt
            kid=states[np.minimum(np.rint(kt*RATE/HOP).astype(int),len(states)-1)]
            e=np.empty((len(kt),14))
            pair=w["initial_residual"][kid[0]]@rng.standard_normal(28)
            e[0],e[1]=pair[14:],pair[:14]
            for i in range(2,len(e)):
                k=kid[i]
                e[i]=np.r_[e[i-1],e[i-2]]@w["dynamics"][k]+w["innovation"][k]@rng.standard_normal(14)
            y+=PchipInterpolator(kt,e,axis=0)(t)
        q[:,15:]=y*w["qs"]+w["qc"]
        return q

