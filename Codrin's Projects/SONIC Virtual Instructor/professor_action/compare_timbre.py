"""Compare prosody and spectral shape with the matched Qwen take of each held-out text."""
import argparse
import json
from pathlib import Path
import numpy as np
import parselmouth
from scipy.signal import stft
import soundfile as sf

def acoustic(path):
    y,rate=sf.read(path,dtype="float64")
    sound=parselmouth.Sound(y,sampling_frequency=rate)
    track=sound.to_pitch(time_step=.01,pitch_floor=65,pitch_ceiling=420)
    f0=track.selected_array["frequency"]
    voiced=f0[f0>0]
    if len(voiced)<5:raise ValueError("No trackable voiced speech in "+str(path))
    lo,mid,hi=np.quantile(voiced,[.10,.50,.90])
    f,t,z=stft(y,fs=rate,nperseg=720,noverlap=480)
    power=np.abs(z)**2;eng=power.sum(0)
    active=eng>eng.max()*.006
    bounds=np.geomspace(120,min(rate/2,8200),17)
    bands=np.array([power[(f>=l)&(f<h)][:,active].sum(0).mean() for l,h in zip(bounds,bounds[1:])])
    shape=10*np.log10((bands+1.e-12)/(bands.sum()+1.e-12))
    return dict(median_f0_hz=float(mid),pitch_span_st=float(12*np.log2(hi/lo)),voiced_fraction=float(np.mean(f0>0)),
                active_s=float(active.sum()*.01),spectrum_db=shape.tolist(),duration_s=len(y)/rate)

def compare(s,t):
    return dict(pitch_semitone_error=abs(12*np.log2(s["median_f0_hz"]/t["median_f0_hz"])),
              pitch_range_error_st=abs(s["pitch_span_st"]-t["pitch_span_st"]),
              spectral_shape_error_db=float(np.mean(np.abs(np.array(s["spectrum_db"])-t["spectrum_db"]))),
              duration_relative_error=abs(s["duration_s"]/t["duration_s"]-1))
def run(a):
    rows=list(map(json.loads,a.lines.read_text().splitlines()))[:a.limit]
    ref={r["id"]:acoustic(a.teacher/(r["id"]+".wav")) for r in rows}
    out={"target":"same words spoken by Qwen3-TTS","teacher_median_f0_hz":float(np.median([s["median_f0_hz"] for s in ref.values()])),"models":{}}
    for spec in a.take:
        label,folder=spec.split("=",1);scores=[];pitches=[]
        for r in rows:
            val=acoustic(Path(folder)/(r["id"]+".wav"));pitches.append(val["median_f0_hz"])
            scores.append(dict(id=r["id"],**compare(val,ref[r["id"]])))
        metrics={k:float(np.median([s[k] for s in scores])) for k in scores[0] if k!="id"}
        metrics["median_f0_hz"]=float(np.median(pitches))
        out["models"][label]=dict(metrics=metrics,lines=scores)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2))
    print(out["teacher_median_f0_hz"],{k:v["metrics"] for k,v in out["models"].items()},flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--lines",type=Path,required=True);p.add_argument("--teacher",type=Path,required=True)
    p.add_argument("--take",action="append",required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--limit",type=int,default=30);run(p.parse_args())

