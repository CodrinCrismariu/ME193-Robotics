"""Fit a cross-capture facial-coordinate readout with strict source-clip holdout."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from character.stylized.sculpt import OUT,ROOT

def aligned_segments(files,source):
    # Rows are fixed windows of one recording, not whole independent subjects or sessions.
    from functools import lru_cache
    @lru_cache(maxsize=5)
    def motion(name):
        with np.load(source/(name+".npz")) as data:
            return np.column_stack((data["expressions"],data["poses"][:,66:69])).astype("f4")
    result=[]
    for path in files:
        pf=pq.ParquetFile(path)
        for tab in pf.iter_batches(batch_size=12,columns=["source_clip","start_frame","face"]):
            for i in range(tab.num_rows):
                name=tab[0][i].as_py()
                if not (source/(name+".npz")).exists():
                    continue
                array=tab[2][i].values.to_numpy(zero_copy_only=False).reshape(-1,51).astype("f4")
                result.append((name,tab[1][i].as_py(),motion(name),array))
    return result

def lag_check(segments,jaw):
    sums=np.zeros(25)
    for _,start,motion,array in segments:
        n=min(len(array),len(motion)-start)-26
        if n<200:
            continue
        arkit=array[13:13+n,jaw]
        if arkit.std()<.015:
            continue
        flex=np.linalg.norm(motion[:,-3:],axis=1)
        for k,lag in enumerate(range(-12,13)):
            t=start+13+lag
            sums[k]+=np.corrcoef(flex[t:t+n],arkit)[0,1]*n
    return int(np.argmax(sums)-12)

def paired(segments,lag):
    src=[];dst=[];clips=[];species=set()
    for name,start,motion,array in segments:
        begin=max(0,-start-lag)
        offset=start+lag+begin
        n=min(len(array)-begin,len(motion)-offset)
        if n<90:
            continue
        # A few pairs of neighboring release shards overlap. Deduplicate at source/window level.
        key=(name,offset,n)
        if key in species:
            continue
        species.add(key)
        src.append(motion[offset:offset+n]);dst.append(array[begin:begin+n]);clips.append(name)
    return np.vstack(src).astype("f8"),np.vstack(dst).astype("f8"),set(clips)

def stats(actual,est):
    err=np.mean(abs(actual-est),axis=0)
    corr=np.sum((actual-actual.mean(0))*(est-est.mean(0)),axis=0)/np.maximum(1.e-8,np.linalg.norm(actual-actual.mean(0),axis=0)*np.linalg.norm(est-est.mean(0),axis=0))
    return corr,err

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,default=OUT/"training-cache")
    ap.add_argument("--motion",type=Path,default=ROOT/"assets/beat2/pose")
    a=ap.parse_args()
    names=json.loads((a.cache/"face_names.json").read_text())
    train=aligned_segments(sorted(a.cache.glob("train-*.parquet")),a.motion)
    hold=aligned_segments(sorted(a.cache.glob("validation-*.parquet")),a.motion)
    if not train or not hold:
        raise ValueError("Supply overlapping BEAT/BEAT2 clips in both train and validation splits.")
    lag=lag_check(train,names.index("jawOpen"))
    x,y,tr=paired(train,lag);xt,yt,ts=paired(hold,lag)
    if tr & ts:
        raise RuntimeError("Encountered source clip overlap between official splits.")
    mu=x.mean(0);sd=np.maximum(x.std(0),.0075);avg=y.mean(0);z=(x-mu)/sd
    # Train only on the training clips. The ridge penalty scales with the sample count.
    coef=np.linalg.solve(z.T@z+.00045*len(z)*np.eye(z.shape[1]),z.T@(y-avg))
    pred=np.clip((xt-mu)/sd@coef+avg,0,1)
    corr,mae=stats(yt,pred)
    baseline=np.mean(np.abs(yt-avg),axis=0)
    (ROOT/"checkpoints").mkdir(parents=True,exist_ok=True)
    np.savez_compressed(ROOT/"checkpoints/facial-readout.npz",centre=mu.astype("f4"),scale=sd.astype("f4"),
                        weights=coef.astype("f4"),average=avg.astype("f4"),names=np.array(names))
    report=dict(train_clips=sorted(tr),validation_clips=sorted(ts),train_frames=len(x),
                validation_frames=len(xt),frame_rate=30,training_motion_minus_capture_frames=lag,
                check_lag_on_validation=lag_check(hold,names.index("jawOpen")),
                recordings_source="https://pantomatrix.github.io/EMAGE/",release_source="https://huggingface.co/datasets/prateek-0-gupta/beat-audio2blendshape",
                release_revision="427aa8f5458f2da780f3e6c614d5e76d1305a874",
                statistics={name:dict(correlation=round(float(c),4),mae=round(float(m),4),mean_only_mae=round(float(b),4))
                            for name,c,m,b in zip(names,corr,mae,baseline)})
    (OUT/"facial-validation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("clip counts",len(tr),len(ts),"frame counts",len(x),len(xt),"offset",lag,report["check_lag_on_validation"])
    for i in ("eyeBlinkLeft","eyeBlinkRight","eyeLookUpLeft","eyeLookInLeft","jawOpen","browInnerUp"):
        print(i,report["statistics"][i])

if __name__=="__main__":
    main()

