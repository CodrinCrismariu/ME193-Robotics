"""Fit a conditional trajectory distribution to the training speakers of BEAT2."""
import json
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import cho_solve
from gesture_phrasing import KNOTS,STRIDE,OVERLAP,WIDTH,SEM,phrase_features,timing_features
from sonic import ROOT


def fit():
    entries=json.loads((ROOT/"data/cospeech_summary.json").read_text())["clips"]
    valid=[r["id"] for r in entries if r["split"]=="train"]
    def read(clip):
        return np.load(ROOT/"data/cospeech_clips"/(clip+".npz"),allow_pickle=False)
    # Learn semantic directions that predict human posture and arm dynamics.
    # Remove each recording's mean to avoid treating a speaker's stance as meaning.
    cov_x=np.zeros((384,384))
    cov_xy=None
    pool=[]
    for ident in valid:
        with read(ident) as data:
            sem=gaussian_filter1d(data["features"][:,:384].astype(float),3.5,axis=0)[::5]
            raw=data["target"][:,64:].astype(float)
            q=gaussian_filter1d(raw,2.5,axis=0)
            vel=np.gradient(q,axis=0)
            effort=gaussian_filter1d(abs(vel),3.5,axis=0)
            body=np.c_[q,vel,effort][::5]
        x=sem-sem.mean(0)
        y=(body-body.mean(0))/np.maximum(body.std(0),.025)
        cov_x+=x.T@x
        cross=x.T@y
        cov_xy=cross if cov_xy is None else cov_xy+cross
        pool.append(sem[::3])
    regular=cov_x+.12*np.diag(np.maximum(np.diag(cov_x),.001))
    chol=np.linalg.cholesky(regular)
    directions,_,_=np.linalg.svd(np.linalg.solve(chol,cov_xy),full_matrices=False)
    projection=np.linalg.solve(chol.T,directions[:,:SEM])
    pooled=np.concatenate(pool)
    center=pooled.mean(0)
    projection/=np.maximum((pooled@projection).std(0),1e-6)
    f_all,y_all=[],[]
    gram=rhs=None
    for ident in valid:
        with read(ident) as data:
            f=data["features"].astype(float)
            q=gaussian_filter1d(data["target"][:,64:].astype(float),.8,axis=0,mode="nearest")
        pace=gaussian_filter1d(np.linalg.norm(np.gradient(q[:,3:],axis=0),axis=1),1.2)
        logpace=np.log(.025+pace)
        logpace-=np.median(logpace)
        timing=timing_features(f,projection,center)
        xx,xy=timing.T@timing,timing.T@logpace.clip(-1.8,1.8)
        gram=xx if gram is None else gram+xx
        rhs=xy if rhs is None else rhs+xy
        starts=np.arange(0,len(q)-(KNOTS-1)*STRIDE,5)
        if not len(starts):
            continue
        f_all.append(phrase_features(f,starts,projection,center))
        y_all.append(q[starts[:,None]+np.arange(KNOTS)*STRIDE])
    f,y=np.concatenate(f_all),np.concatenate(y_all)
    fc,fs=f.mean(0),f.std(0).clip(.003)
    yc,ys=y.mean((0,1)),y.std((0,1)).clip(.08)
    low,high=np.quantile(y.reshape(-1,WIDTH),[.004,.996],axis=0)
    f=((f-fc)/fs).clip(-3,3)
    y=((y-yc)/ys).clip(-4,4).reshape(len(y),-1)
    # Learn anonymous groups of trajectories in the leading motion subspace.
    eigen,basis=np.linalg.eigh(np.cov(y.T))
    compact=(y-y.mean(0))@basis[:,-18:]/(eigen[-18:]**.28)
    _,clusters=kmeans2(compact,28,iter=20,minit="++",seed=193)
    state=dict(sem_projection=projection,sem_center=center,fc=fc,fs=fs,yc=yc,ys=ys,low=low,high=high)
    state["timing_reg"]=np.linalg.solve(gram+.018*np.diag(np.maximum(np.diag(gram),1)),rhs)
    state["ym"]=[]
    for k in range(28):
        mask=clusters==k
        targets=y[mask]
        state["ym"].append(targets.mean(0))
        dy=targets-targets.mean(0)
        for prefix,x in (("initial",f[mask]),("continued",np.c_[f[mask],targets[:,:OVERLAP*WIDTH]])):
            m=x.mean(0)
            dx=x-m
            cov=dx.T@dx/(len(x)-1)
            # Ridge-soft observations tolerate synthetic rather than recorded speech.
            diag=np.r_[np.full(f.shape[1],.75),np.full(x.shape[1]-f.shape[1],.07)]
            scale=np.linalg.cholesky(cov+np.diag(diag))
            cross=dy.T@dx/(len(x)-1)
            regression=cho_solve((scale,True),cross.T).T
            residual=dy.T@dy/(len(x)-1)-regression@cross.T
            value,basis=np.linalg.eigh((residual+residual.T)*.5)
            params={"mean":m,"chol":scale,"reg":regression,"noise":basis*np.sqrt(value.clip(.0001)),
                    "log_prior":np.log(len(x)/len(y))-np.log(np.diag(scale)).sum()}
            for name,v in params.items():
                state.setdefault(prefix+"_"+name,[]).append(v)
    np.savez_compressed(ROOT/"checkpoints/phrasing.npz",**{k:np.asarray(v,np.float32) for k,v in state.items()})
    print(f"Fit {len(y)} speech windows from {len(valid)} training recordings",flush=True)


if __name__=="__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        fit()
