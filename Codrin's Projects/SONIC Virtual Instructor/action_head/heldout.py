"""Evaluate autoregressive motion on unseen speakers with the frozen SONIC simulator."""
from pathlib import Path
import json
import mujoco
import numpy as np
from head_display.block_runtime import BlockPolicy
from head_display.native_action import NativeActionPolicy
from sonic import ASSETS,session,rollout,body_metrics

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/action-head'
def checks():
    data=np.load(ROOT/'data/action-head-fullbody/training.npz')
    models={'previous':BlockPolicy(OUT/'deployed-original'),'gru':NativeActionPolicy(OUT),'fullbody':BlockPolicy(OUT/'fullbody-export')}
    sim=mujoco.MjModel.from_xml_path(str(ASSETS/'robot/scene.xml'))
    dec=session('model_decoder')
    features=data['features'].astype('f4');targets=data['target']
    stats=[]
    for i in np.flatnonzero(~data['train']):
        a=int(np.r_[0,data['ends'][:-1]][i]);b=int(data['ends'][i]);x=features[a:b]
        quiet=(x[:,392]<.5)&(x[:,384]<.02)
        pauses=np.flatnonzero(np.convolve(quiet,np.ones(7),mode='same')>=7)
        center=next((t for t in pauses if 40<t<len(x)-52),len(x)//2)
        start=center-34;x=x[start:start+92]
        target=targets[a+start:a+start+len(x)].astype('f4')
        for name,model in models.items():
            state=model.start(np.random.default_rng(193+i))
            z=np.concatenate([state.predict(x[k:k+4]) for k in range(0,len(x),4)])
            tail=state.settle(); poses=rollout(np.vstack((z,tail)),sim,dec)
            points=body_metrics(sim,poses)['points']
            speed=np.linalg.norm(np.diff(points[:,4:6]-points[:,:1],axis=0),axis=-1)*50
            stats.append(dict(id=str(data['ids'][i]),head=name,frames=len(z),min_pelvis_m=float(poses[:,2].min()),
                 max_base_drift_m=float(np.linalg.norm(poses[:,:2]-poses[0,:2],axis=1).max()),median_knee_deg=float(np.median(np.rad2deg(poses[:,[10,16]]))),
                 native_l1_levels=float(np.mean(np.abs(z[3::4]-target))*16),wrist_speed_m_s=float(speed[:len(z)].mean()),final_wrist_speed_m_s=float(speed[-25:].mean())))
    (OUT/'heldout-motion.json').write_text(json.dumps(stats,indent=2))
    for name in models:
        rows=[r for r in stats if r['head']==name]
        print(name,{k:round(float(np.median([r[k] for r in rows])),3) for k in list(rows[0])[3:]},flush=True)

if __name__=='__main__':checks()

