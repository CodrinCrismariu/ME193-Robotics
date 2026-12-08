"""Measure the three motion heads against measured speaker speed on their ten evaluation windows."""
import json
from pathlib import Path
import mujoco
import numpy as np
from action_head.captures import capture,OUT
from reference_track import to_control_rate,track_reference
from sonic import ASSETS,session,body_metrics
from whole_body import WholeBodyRetarget

def evaluate():
    z=np.load(OUT/'training.npz');features=z['features']
    model=mujoco.MjModel.from_xml_path(str(ASSETS/'robot/scene.xml'))
    retarget=WholeBodyRetarget(model);enc=session('model_encoder');dec=session('model_decoder')
    rows=[]
    for i in np.flatnonzero(~z['train']):
        a=np.r_[0,z['ends'][:-1]][i];b=z['ends'][i];x=features[a:b]
        quiet=(x[:,392]<.5)&(x[:,384]<.02)
        pauses=np.flatnonzero(np.convolve(quiet,np.ones(7),mode='same')>=7)
        center=next((t for t in pauses if 40<t<len(x)-52),len(x)//2)
        start=(center-34)/12.5
        ident=str(z['ids'][i])
        source=capture(ident,start,92/12.5)
        joints,root,_,_=retarget(source)
        q,rot=to_control_rate(joints,root,30)
        _,poses=track_reference(q,rot,model,enc,dec)
        points=body_metrics(model,poses)['points']
        speed=np.linalg.norm(np.diff(points[:,4:6]-points[:,:1],axis=0),axis=-1)*50
        rows.append(dict(id=ident,clip_start_s=start,wrist_speed_m_s=float(speed.mean()),left_wrist_m_s=float(speed[:,0].mean()),
                     right_wrist_m_s=float(speed[:,1].mean()),median_knee_deg=float(np.median(np.rad2deg(poses[:,[10,16]])))))
    dest=Path('runs/action-head/heldout-capture.json')
    dest.write_text(json.dumps(rows,indent=2))
    print('capture',np.median([r['wrist_speed_m_s'] for r in rows]),np.median([r['median_knee_deg'] for r in rows]))
if __name__=='__main__':evaluate()

