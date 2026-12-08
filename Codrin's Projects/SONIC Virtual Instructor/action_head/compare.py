"""Replay the same Qwen professor audio through the deployed, GRU and full-body diffusion heads."""
from concurrent.futures import Future
import json
from pathlib import Path
from threading import Event
import mujoco
import numpy as np
import soundfile as sf
from scipy.spatial.transform import Rotation
from action_head.review import encode_panel
from head_display.block_runtime import BlockPolicy
from head_display.native_action import NativeActionPolicy
from sonic import ASSETS, session, rollout, summarize, body_metrics
from speech_features import Meaning

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/action-head"

def compare():
    source=ROOT/"runs/mouth-speech-review/stereo"
    ref=json.loads((source/"voice.json").read_text())
    y,sr=sf.read(source/"voice.wav",dtype="float32")
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    decoder=session("model_decoder")
    meaning=Meaning(threads=2)
    ready=Future();ready.set_result(True)
    poses={};stats={}
    for label,policy in (("Earlier head",BlockPolicy(OUT/"deployed-original")),("GRU",NativeActionPolicy(OUT)),("Full-body diffusion",BlockPolicy(OUT/"fullbody-export"))):
        generator=policy.start(np.random.default_rng(193))
        tokens=generator.phrase(ref["spoken_text"],meaning,source,ready,lambda:None,Event())
        tail=generator.settle()
        trajectory=rollout(np.vstack((tokens,tail)),model,decoder)
        poses[label]=trajectory
        q=trajectory
        points=body_metrics(model,q)['points']
        rot=Rotation.from_quat(q[:,[4,5,6,3]]).as_matrix()
        wrists=np.einsum('tji,tkj->tki',rot,points[:,4:6]-points[:,:1])
        speed=np.linalg.norm(np.diff(wrists,axis=0),axis=-1)*50
        legs=np.rad2deg(q[:,[10,16]])
        stats[label]=dict(**summarize(model,q),speech_wrist_speed_m_s=np.mean(speed[:len(tokens)],0).round(3).tolist(),
                final_wrist_speed_m_s=np.mean(speed[-25:],0).round(3).tolist(),
                median_knee_deg=np.median(legs,0).round(1).tolist(),max_base_drift_m=round(float(np.linalg.norm(q[:,:2]-q[0,:2],axis=1).max()),3),
                torso_pitch_range_deg=round(float(np.ptp(np.rad2deg(body_metrics(model,q)['pitch']))),2))
        np.savez_compressed(OUT/(label.replace(' ','-').lower()+'-replay.npz'),pose=q,tokens=tokens,tail=tail)
        print(label,stats[label],flush=True)
    (OUT/'matched-motion.json').write_text(json.dumps(stats,indent=2))
    audio=np.append(y,np.zeros(round(len(tail)*sr/50)))
    sections=[dict(name="Same professor recording  /  learned speech and return to listening",audio=audio,sr=sr,
            panels=[("Earlier head","g1",poses['Earlier head']),("Full-body diffusion","g1",poses['Full-body diffusion'])])]
    encode_panel(OUT/'matched-professor-motion.mp4',sections)

if __name__=='__main__':compare()

