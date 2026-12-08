"""Curate pilot action supervision from recorded motions, keeping trajectories intact."""
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from prepare_motion import BatchEncoder, reflected
from sonic import ASSETS,ROOT,g1_observations,body_metrics
from speech_features import Meaning

DIR=ROOT/"data/professor-action/actions"
def prompt_vector(meaning,text):
    words=[(0.,0.,s) for s in text.split()]
    vector=meaning.encode(words).mean(axis=0)
    return vector/max(np.linalg.norm(vector),1.e-8)

def write(name,prompt,q,encoder,meaning,source,features=None,tokens=None,split="train"):
    n=len(q)//4
    if n<3 or not np.isfinite(q).all():raise ValueError("Invalid recorded motion "+name)
    if tokens is None:
        obs=g1_observations(q[:,7:],q[:,3:7],np.arange(4*n))
        tokens=encoder(obs)
    z=np.rint(16*tokens[:4*n]).astype("i1").reshape(n,4,64)
    if features is None:features=np.zeros((n,394),"f2")
    out=DIR/(name+".npz")
    np.savez_compressed(out,fsq=z,features=features[:n].astype("f2"),prompt=prompt_vector(meaning,prompt),
                        text=prompt,source=source,split=split)
def main():
    import torch
    torch.set_num_threads(2)
    DIR.mkdir(parents=True,exist_ok=True)
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    encoder,meaning=BatchEncoder(),Meaning(threads=1)
    titles=pq.read_table(ASSETS/"kimodo/meta/tasks.parquet").to_pandas().index.tolist()
    # Choose legible movements in this preliminary published set. Broader
    # commanded sequences are supplied directly by Kimodo's prompted diffusion teacher.
    keep={0,1,3,4,5,10,14,15,16,17,18,20,21,22,23,24}
    seen=set();counts={i:0 for i in keep}
    for file in sorted((ASSETS/"kimodo/data/chunk-000").glob("file-*.parquet")):
        t=pq.read_table(file,columns=["episode_index","frame_index","task_index","observation.state"])
        ids=t["episode_index"].to_numpy();tasks=t["task_index"].to_numpy()
        rows=t["observation.state"].combine_chunks().flatten().to_numpy().reshape(-1,65)[:,:36]
        edges=np.r_[0,np.flatnonzero(np.diff(ids))+1,len(rows)]
        for a,b in zip(edges[:-1],edges[1:]):
            k=int(tasks[a]);ident=int(ids[a])
            if k not in keep or counts[k]>=10 or b-a!=199:continue
            q=rows[a:b].copy();digest=hashlib.sha256(q.round(3).tobytes()).hexdigest()
            if digest in seen:continue
            seen.add(digest)
            if q[:,2].min()<.44 or np.max(np.std(q[:,7:],axis=0))<.04:continue
            if k==1:
                pitch=body_metrics(model,q)["pitch"]
                if np.max(pitch)-max(pitch[0],pitch[-1])<.22:continue
            text=titles[k].split("a person ",1)[-1].rstrip(".")
            write(f"public-{ident}",text,q,encoder,meaning,f"cagataydev/kimodo-g1-motion-v1:{ident}")
            counts[k]+=1
        if all(x>=10 for x in counts.values()):break
    for name,op in [("handshake","offer a right-handed handshake and return to listening"),
                    ("high","offer a right-handed high five and lower the arm")]:
        with np.load(ROOT/"runs/professor-action"/(name+"-oracle.npz")) as d:
            q,tokens=d["reference"],d["tokens"]
        for hand,ref,code in [("right",q,tokens),("left",reflected(q),None)]:
            write("cmu-"+name+"-"+hand,op.replace("right",hand),ref,encoder,meaning,"CMU 18_01" if name=="handshake" else "CMU 20_11",tokens=code)
    print(json.dumps(counts))
if __name__=="__main__":main()

