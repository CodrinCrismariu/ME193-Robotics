"""Learn bilateral motion dynamics and pose reconstruction directly from BEAT2.

The hidden groups are fitted on paired joint positions and velocities. During
training, continuous corruption of the references includes mirror mixing. At
inference only learned probabilities and whole-joint regression matrices are used.
"""
import json
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from hand_participation import HOP,speech_inputs
from sonic import ROOT


def posterior(emit,trans,start,lengths):
    gammas=[]
    counts=np.full_like(trans,.5)
    initial=np.full_like(start,.5)
    offset=0
    for n in lengths:
        e=emit[offset:offset+n]
        a=np.empty_like(e)
        b=np.zeros_like(e)
        a[0]=np.log(start)+e[0]
        for i in range(1,n):
            a[i]=e[i]+logsumexp(a[i-1][:,None]+trans,axis=0)
        for i in range(n-2,-1,-1):
            b[i]=logsumexp(trans+e[i+1]+b[i+1],axis=1)
        g=a+b
        gamma=np.exp(g-logsumexp(g,axis=1)[:,None])
        joint=a[:-1,:,None]+trans+e[1:,None,:]+b[1:,None,:]
        counts+=np.exp(joint-logsumexp(joint,axis=(1,2))[:,None,None]).sum(0)
        initial+=gamma[0]
        gammas.append(gamma)
        offset+=n
    return np.concatenate(gammas),counts/counts.sum(1,keepdims=True),initial/initial.sum()


def fit():
    rng=np.random.default_rng(749)
    rows=json.loads((ROOT/"data/cospeech_summary.json").read_text())["clips"]
    with np.load(ROOT/"checkpoints/phrasing.npz",allow_pickle=False) as f:
        projection,center=f["sem_projection"],f["sem_center"]
    records=[]
    for entry in rows:
        with np.load(ROOT/"data/cospeech_clips"/(entry["id"]+".npz")) as d:
            q=gaussian_filter1d(d["target"][:,67:].astype(float),.7,axis=0,mode="nearest")
            ff=speech_inputs(d["features"].astype(float),projection,center)
        records.append((entry["split"],q,ff))
    training=np.vstack([q for split,q,_ in records if split=="train"])
    qc,qs=training.mean(0),training.std(0).clip(.06)
    descriptors,speech,motions,group_index,lengths=[],[],[],[],[]
    for split,q,f in records:
        if split!="train":
            continue
        z=(q-qc)/qs
        frames=np.arange(0,len(q),HOP)
        pos=gaussian_filter1d(z,3,axis=0)[frames]
        vel=np.gradient(z,axis=0)
        energy=np.log(.008+gaussian_filter1d(abs(vel),3,axis=0)[frames])
        descriptors.append(np.c_[pos,energy])
        lengths.append(len(frames))
        group_index.append(np.minimum(np.rint(np.arange(len(q))/HOP).astype(int),len(frames)-1)+sum(lengths[:-1]))
        speech.append(f)
        motions.append(q)
    obs=np.vstack(descriptors)
    oq,os=obs.mean(0),obs.std(0).clip(.05)
    obs=((obs-oq)/os).clip(-5,5)
    states=18
    _,labels=kmeans2(obs,states,iter=18,minit="++",seed=749)
    gamma=np.eye(states)[labels]
    trans=(np.eye(states)*4+1)/(states+4)
    initial=np.ones(states)/states
    for _ in range(5):
        count=gamma.sum(0)[:,None]
        mean=(gamma.T@obs)/count
        var=((gamma.T@(obs**2))/count-mean**2).clip(.09)
        emission=np.stack([-.5*np.sum(np.log(v)+(obs-m)**2/v,axis=1) for m,v in zip(mean,var)],axis=1)
        gamma,trans,initial=posterior(emission,np.log(trans),initial,lengths)
    idx=np.concatenate(group_index)
    speech=np.vstack(speech)
    true=np.vstack(motions)
    # Symmetry is corruption during training only. The physical reflection
    # follows the G1 joint axes, and the target is always the original capture.
    signs=np.array([1,-1,-1,1,-1,1,-1])
    mirrored=np.c_[true[:,7:]*signs,true[:,:7]*signs]
    mix=[]
    perturb=[]
    eligible=[]
    at=0
    lag=4
    for q in motions:
        points=np.arange(0,len(q)+24,24)
        mix.append(np.interp(np.arange(len(q)),points,rng.uniform(0,.78,len(points)))[:,None])
        jitter=gaussian_filter1d(rng.normal(size=q.shape),3,axis=0,mode="nearest")
        perturb.append(.55*jitter/np.maximum(jitter.std(0),.01))
        eligible.extend(range(at+2*lag,at+len(q)))
        at+=len(q)
    mix=np.vstack(mix)
    reference=(true*(1-mix)+mirrored*mix-qc)/qs+np.vstack(perturb)
    eligible=np.asarray(eligible)
    target=(true-qc)/qs
    x=np.c_[reference,speech]
    xm,ym,coef,smean,svar=[],[],[],[],[]
    dynamics,innovation,initial_residual=[],[],[]
    for k in range(states):
        weight=gamma[idx,k]
        weight=weight/weight.sum()
        mx=weight@x
        my=weight@target
        centered=x-mx
        cov=centered.T@(centered*weight[:,None])
        xy=centered.T@((target-my)*weight[:,None])
        xm.append(mx);ym.append(my)
        coef.append(np.linalg.solve(cov+.02*np.eye(x.shape[1]),xy))
        residual=target-(centered@coef[-1]+my)
        past=np.c_[residual[eligible-lag],residual[eligible-2*lag]]
        weights=weight[eligible]
        weights=weights/weights.sum()
        xy=past.T@(residual[eligible]*weights[:,None])
        cov=past.T@(past*weights[:,None])
        transition=np.linalg.solve(cov+.012*np.eye(28),xy)
        noise=residual[eligible]-past@transition
        noise_cov=noise.T@(noise*weights[:,None])
        dynamics.append(transition)
        innovation.append(np.linalg.cholesky(noise_cov+1e-6*np.eye(14)))
        initial_residual.append(np.linalg.cholesky(cov+1e-6*np.eye(28)))
        ms=weight@speech
        smean.append(ms)
        svar.append((weight@(speech-ms)**2).clip(.12)+.45)
    path=ROOT/"checkpoints/participation.npz"
    np.savez_compressed(path,projection=projection,center=center,start=initial,transition=trans,
                        qc=qc,qs=qs,xm=xm,ym=ym,coef=coef,smean=smean,svar=svar,lag=lag,
                        dynamics=dynamics,innovation=innovation,initial_residual=initial_residual)
    print(len(lengths),"training recordings,",len(obs),"bilateral motion windows,",states,"learned regimes.",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        fit()

