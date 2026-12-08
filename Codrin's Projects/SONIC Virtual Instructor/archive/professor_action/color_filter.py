"""Fit and test a causal Pocket output filter against Qwen on paired training utterances."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import firwin2,freqz,lfilter,minimum_phase,stft

def envelope(path):
    y,sr=sf.read(path,dtype="float32");f,t,z=stft(y,fs=sr,nperseg=1024,noverlap=784)
    power=np.abs(z)**2;energy=power.sum(0)
    speech=power[:,energy>energy.max()*.006]
    shape=10*np.log10(speech.mean(1)+1.e-12)
    return f,shape-np.median(shape[(f>300)&(f<2500)])
def fit(a):
    rows=list(map(json.loads,a.lines.read_text().splitlines()))
    if any(r["split"]!="train" for r in rows):raise ValueError("Fit the output filter on training utterances only")
    residual=[]
    for r in rows:
        f,s=envelope(a.student/(r["id"]+".wav"));g,t=envelope(a.teacher/(r["id"]+".wav"))
        if not np.array_equal(f,g):raise ValueError("Mismatched sample rates")
        residual.append(t-s)
    # The median rejects occasional pronunciation differences. A smooth bounded response
    # adjusts voice colour without emphasizing individual harmonics or background noise.
    bins=np.geomspace(65,11000,37);raw=np.median(residual,axis=0);smoothed=[]
    for center in bins:
        mask=(f>center/1.23)&(f<center*1.23)
        smoothed.append(float(np.mean(raw[mask])) if mask.any() else float(np.interp(center,f,raw)))
    gain=np.clip(gaussian_filter1d(smoothed,1.2)*.9,-6,6)
    freq=np.r_[0,bins,f[-1]];db=np.r_[gain[0],gain,gain[-1]]
    symmetric=firwin2(257,freq,10**(db/20),fs=2*f[-1])
    # Minimum phase is causal and preserves the intended magnitude response.
    taps=minimum_phase(symmetric,method="homomorphic",half=False).astype("f4")
    a.out.parent.mkdir(parents=True,exist_ok=True);np.savez(a.out,taps=taps,sample_rate=int(2*f[-1]))
    a.out.with_suffix(".json").write_text(json.dumps(dict(ids=[r["id"] for r in rows],freq_hz=freq.tolist(),gain_db=db.tolist()),indent=2))
def render(a):
    with np.load(a.filter) as d:taps=d["taps"];rate=int(d["sample_rate"])
    a.out.mkdir(parents=True,exist_ok=True)
    for path in a.student.glob("*.wav"):
        y,sr=sf.read(path,dtype="float32")
        if sr!=rate:raise ValueError("Unexpected sample rate")
        result=lfilter(taps,[1.],y)
        sf.write(a.out/path.name,np.clip(result,-1,1),sr,subtype="PCM_16")
        meta=json.loads(path.with_suffix(".json").read_text());meta["color_filter"]=a.filter.name
        (a.out/path.name).with_suffix(".json").write_text(json.dumps(meta))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd",required=True)
    fitp=sub.add_parser("fit");rend=sub.add_parser("render")
    for command in (fitp,rend):
        command.add_argument("--student",type=Path,required=True);command.add_argument("--out",type=Path,required=True)
    fitp.add_argument("--teacher",type=Path,required=True);fitp.add_argument("--lines",required=True,type=Path)
    rend.add_argument("--filter",required=True,type=Path);a=p.parse_args()
    fit(a) if a.cmd=="fit" else render(a)

