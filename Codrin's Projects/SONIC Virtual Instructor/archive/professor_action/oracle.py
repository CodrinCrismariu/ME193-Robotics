"""Compare original continuous gestures with the actual 50 Hz SONIC physics controller."""
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
import soundfile as sf

from action_head.captures import SOURCE, capture
from action_head.review import encode_panel, human_points
from professor_action.cmu import read_capture
from reference_track import track_reference, to_control_rate
from sonic import ASSETS, ROOT, body_metrics, session
from whole_body import WholeBodyRetarget

OUT = ROOT/"runs/professor-action"
def bow(model):
    paths=sorted((ASSETS/"kimodo/data/chunk-000").glob("file-*.parquet"))
    for path in paths:
        table=pq.read_table(path,columns=["episode_index","frame_index","task_index","observation.state"],filters=[("task_index","=",1)])
        ids=table["episode_index"].to_numpy()
        if not len(ids):continue
        q=table["observation.state"].combine_chunks().flatten().to_numpy().reshape(-1,65)[:,:36]
        best=None
        for i in np.unique(ids)[:40]:
            take=q[ids==i]
            if len(take)!=199:continue
            pitch=body_metrics(model,take)["pitch"]
            score=pitch.max()-max(pitch[0],pitch[-1])
            if best is None or score>best[0]:best=(score,i,take.copy())
        if best and best[0]>.22:return best[2],f"Kimodo public trajectory {best[1]}"
    raise RuntimeError("No complete bow found in the available source trajectories")

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    retarget=WholeBodyRetarget(model)
    enc,dec=session("model_encoder"),session("model_decoder")
    source,ident=bow(model)
    clips=[("Bow",ident,source,None,50,None)]
    for name,subject,trial in [("Handshake","18","01"),("High five","20","11")]:
        motion=read_capture(ASSETS/"teachers/cmu",subject,trial)
        clips.append((name,f"CMU mocap {subject}_{trial}, performer A",None,motion,30,None))
    take="4_lawrence_0_8_8";start=59.6;duration=8.
    with sf.SoundFile(SOURCE/"audio"/(take+".wav")) as f:
        sr=f.samplerate;f.seek(round(start*sr))
        audio=(f.read(round(duration*sr)),sr)
    clips.append(("Explanation and pause","BEAT2 "+take,None,capture(take,start,duration),30,audio))
    sections=[];report=[]
    for name,ident,src,motion,hz,audio in clips:
        if motion is not None:
            joints,roots,detail,metrics=retarget(motion)
            pane=("Recorded performer","human",human_points(motion))
        else:
            joints,roots=src[:,7:],src[:,3:7]
            pane=("Source G1 trajectory","g1",src)
            metrics={}
        q,rotation=to_control_rate(joints,roots,hz)
        tokens,sim=track_reference(q,rotation,model,enc,dec)
        srcq=np.c_[np.tile([0,0,.8],(len(q),1)),Rotation.from_matrix(rotation).as_quat()[:,[3,0,1,2]],q]
        ref=body_metrics(model,srcq); actual=body_metrics(model,sim[:-1])
        stats={}
        for label,m in [("reference",ref),("sonic",actual)]:
            wrist=m["local"][:,4:6]
            shoulder=m["local"][:,2:4]
            stats[label]=dict(peak_wrist_forward_m=np.round(np.max(wrist[:,:,0]-shoulder[:,:,0],axis=0),3).tolist(),
                peak_wrist_above_shoulder_m=np.round(np.max(wrist[:,:,2]-shoulder[:,:,2],axis=0),3).tolist(),
                trunk_excursion_deg=round(float(np.rad2deg(np.ptp(m["pitch"]))),1))
        report.append(dict(name=name,source=ident,seconds=len(q)/50,minimum_pelvis_m=round(float(sim[:,2].min()),3),**stats,**metrics))
        np.savez_compressed(OUT/(name.split()[0].lower()+"-oracle.npz"),tokens=tokens,qpos=sim,reference=srcq)
        if audio is None: audio=(np.zeros(round(len(tokens)/50*24000)),24000)
        sections.append(dict(name=name+"  /  "+ident,audio=audio[0],sr=audio[1],panels=[pane,("SONIC  /  simulated G1","g1",sim)]))
    (OUT/"oracle.json").write_text(json.dumps(report,indent=2))
    encode_panel(OUT/"source-and-sonic.mp4",sections,azimuth=142.)

if __name__=="__main__":run()

