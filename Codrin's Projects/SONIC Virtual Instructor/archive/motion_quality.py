"""Compare generated and held-out recorded movement in the same robot and frame of reference."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import mujoco
from sonic import ASSETS,ROOT,FPS,REST,body_metrics,session,rollout
from reference_track import to_control_rate,track_reference


def measure(model,qpos):
    track=body_metrics(model,qpos)
    end=max(2,len(qpos)-round(.35*FPS))
    cut=slice(round(.35*FPS),end)
    body=track["local"][cut]
    wrists=gaussian_filter1d(body[:,4:6,:],2.0,axis=0)
    speeds=np.linalg.norm(np.diff(wrists,axis=0)*FPS,axis=2)
    jerk=np.linalg.norm(np.diff(wrists,n=3,axis=0)*FPS**3,axis=2)
    independent=np.abs(speeds[:,0]-speeds[:,1])/(speeds.sum(axis=1)+.04)
    independent_stroke=((speeds[:,0]>.15)&(speeds[:,1]<.08))|((speeds[:,1]>.15)&(speeds[:,0]<.08))
    q=qpos[cut]
    pelvis=Rotation.from_quat(q[:,[4,5,6,3]]).as_euler("xyz",degrees=True)
    lower=q[:,7:19]
    data=mujoco.MjData(model)
    head=[]
    foot=[]
    for row in q:
        data.qpos[:]=row
        mujoco.mj_kinematics(model,data)
        head.append(data.xmat[model.body("torso_link").id].reshape(3,3).copy())
        foot.append(data.xpos[[model.body("left_ankle_roll_link").id,model.body("right_ankle_roll_link").id]].copy())
    torso=Rotation.from_matrix(head).as_euler("xyz",degrees=True)
    feet=np.asarray(foot)
    delta=q[:,:3]-feet.mean(axis=1)
    spread=np.linalg.norm(np.quantile(wrists,.95,axis=0)-np.quantile(wrists,.05,axis=0),axis=1)
    return dict(single_hand_stroke_fraction=round(float(independent_stroke.mean()),3),wrist_span_cm=(spread*100).round(2).tolist(),wrist_pause_fraction=(speeds<.08).mean(axis=0).round(3).tolist(),
             wrist_speed_cm_s=round(float(np.median(speeds)*100),2),wrist_jerk_m_s3=round(float(np.median(jerk)),2),
             arm_speed_asymmetry=round(float(np.median(independent)),3),
             torso_roll_pitch_yaw_deg=np.ptp(torso,axis=0).round(2).tolist(),pelvis_roll_pitch_yaw_deg=np.ptp(pelvis,axis=0).round(2).tolist(),
             support_lateral_range_cm=round(float(np.ptp(delta[:,1])*100),2),
             max_leg_excursion_deg=round(float(np.max(np.ptp(np.rad2deg(lower),axis=0))),2),
             min_pelvis_m=round(float(qpos[:,2].min()),3))


def main():
    root=ROOT/"runs/naturalness"
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    summary={"previous":{},"revised":{},"held_out_retarget":{}}
    for label,loc in (("previous",root/"before"),("revised",root/"revised")):
        for name in ("feedback","imu","attention","bow-speaking","still-speaking"):
            f=loc/name/"trajectory.npz"
            if f.exists():
                summary[label][name]=measure(model,np.load(f)["qpos"])
    summary["matching_narration"]={}
    for name in summary["revised"]:
        old=(root/"before"/name/"voice.wav").read_bytes()
        new=(root/"revised"/name/"voice.wav").read_bytes()
        if old!=new:
            raise AssertionError(f"Audio differs for {name}")
        summary["matching_narration"][name]=hashlib.sha256(new).hexdigest()
    feedback=root/"revised/feedback/trajectory.npz"
    if feedback.is_file():
        with np.load(feedback,allow_pickle=False) as recording:
            if "warmup_tokens" in recording:
                lead=recording["warmup_tokens"]
                full=np.vstack((lead,recording["sonic_tokens"]))
                replay=rollout(full,model,session("model_decoder"))[len(lead):]
                err=float(np.max(abs(replay-recording["qpos"])))
                if err>1e-7:
                    raise AssertionError(f"Native token playback differs by {err:g}")
                summary["native_token_replay_max_abs_qpos_error"]=err
    data=ROOT/"data/cospeech_summary.json"
    if data.exists() and (ROOT/"data/cospeech_clips").is_dir():
        enc,dec=session("model_encoder"),session("model_decoder")
        validation=[e for e in json.loads(data.read_text())["clips"] if e["split"]=="val"]
        speakers=sorted({e["speaker"] for e in validation})
        ids=[e["id"] for speaker in speakers for e in [r for r in validation if r["speaker"]==speaker][:2]]
        for ident in ids:
            clip=np.load(ROOT/"data/cospeech_clips"/(ident+".npz"))["target"]
            # A fixed window from each recording, chosen before scoring.
            upper=clip[100:164,64:]
            joints=np.tile(REST,(len(upper),1))
            joints[:,12:]=upper
            target,rot=to_control_rate(joints,np.tile([1,0,0,0],(len(upper),1)),12.5)
            _,roll=track_reference(target,rot,model,enc,dec)
            source=np.c_[np.tile([0,0,.77,1,0,0,0],(len(target),1)),target]
            summary["held_out_retarget"][ident]={"reference":measure(model,source),"tracked":measure(model,roll)}
    out=root/"movement.json"
    out.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()

