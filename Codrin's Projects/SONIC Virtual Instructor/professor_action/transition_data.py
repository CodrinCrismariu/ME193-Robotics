"""Collect causal physical observations preceding real BEAT2 and Kimodo SONIC targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from head_display.proprioception import state
from sonic import ASSETS,ROOT,G1Simulation

objects=None
def model():
    global objects
    if objects is None:
        import onnxruntime as ort
        opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
        opt.add_session_config_entry("session.intra_op.allow_spinning","0")
        objects=(mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml")),
                 ort.InferenceSession(str(ASSETS/"model_decoder.onnx"),opt,providers=["CPUExecutionProvider"]))
    return objects


def collect(item):
    file,out,index=item
    result=out/(file.parent.name+"-"+file.name)
    if result.exists():
        return str(result)
    with np.load(file,allow_pickle=False) as d:
        blocks=d["fsq"];split=str(d["split"]);N=len(blocks)
        features=d["features"]
        quiet=(features[:,392]<.5)&(features[:,384]<.02)
        if file.parent.name=="kimodo-validated":
            poses=d["pose"].astype("f4")
            joints=poses[:,7:]
            velocities=np.diff(joints,axis=0,prepend=joints[:1])*50
            rot=Rotation.from_quat(poses[:,[4,5,6,3]])
            omega=np.vstack((np.zeros((1,3)),(rot[:-1].inv()*rot[1:]).as_rotvec()*50))
            measured=state(joints,velocities,poses[:,3:7],omega)[::4]
            segments=np.zeros(N,dtype="i2")
            quiet=np.zeros(N,dtype=bool)
        else:
            # Keep a pre-roll so a new simulation reaches the source movement before collecting targets.
            if N<32:raise ValueError(file)
            rng=np.random.default_rng(8129+index)
            width=min(N-1,48)
            changes=np.flatnonzero(np.diff(quiet.astype(int))!=0)+1
            centers=list(rng.choice(changes,min(3,len(changes)),replace=False))
            centers+=list(rng.integers(0,N,2))
            starts=np.unique(np.clip(np.array(centers,dtype=int)-width//2,0,N-width))
            measured=[];targets=[];flags=[];sections=[]
            bot,dec=model()
            for j,start in enumerate(starts):
                sim=G1Simulation(bot,dec)
                first=max(0,start-22)
                for t in range(first,start+width):
                    if t>=start:
                        measured.append(state(sim.data.qpos[7:],sim.data.qvel[6:],sim.data.qpos[3:7],sim.data.qvel[3:6]))
                        targets.append(blocks[t]);flags.append(quiet[t]);sections.append(j)
                    for tok in blocks[t]:
                        sim.step(tok.astype("f4")/16)
            blocks=np.asarray(targets);measured=np.asarray(measured);quiet=np.asarray(flags);segments=np.asarray(sections,"i2")
    tmp=result.with_suffix(".partial.npz")
    np.savez_compressed(tmp,fsq=blocks,body=measured.astype("f2"),quiet=quiet,segment=segments,split=split)
    os.replace(tmp,result)
    return str(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=ROOT/"data/professor-action")
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    files=sorted((a.root/"beat50").glob("*.npz"))+sorted((a.root/"kimodo-validated").glob("*.npz"))
    with ProcessPoolExecutor(a.workers) as pool:
        for i,res in enumerate(pool.map(collect,[(f,a.out,k) for k,f in enumerate(files)]),1):
            if i%40==0 or i==len(files):print(i,len(files),flush=True)

