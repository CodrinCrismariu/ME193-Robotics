"""Retarget SemTalk's generated facial performance into the animated character's joints."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import mujoco
from character.stylized.character import ROOT,eyes

@lru_cache(maxsize=1)
def _readout():
    with np.load(ROOT/"checkpoints/facial-readout.npz",allow_pickle=False) as src:
        return {k:src[k] for k in src.files}

def read_performance(archive):
    """Return time-continuous blendshape samples from a normal trajectory.npz or dict."""
    if archive is None or "smplx_expression_30hz" not in archive or "smplx_pose_30hz" not in archive:
        return None
    params=_readout()
    expr=np.asarray(archive["smplx_expression_30hz"],dtype="f4")
    pose=np.asarray(archive["smplx_pose_30hz"],dtype="f4")
    if expr.ndim!=2 or expr.shape[1]!=100 or pose.shape!=(len(expr),55,3) or not len(expr):
        raise ValueError("Expected matching 30 Hz facial expression and SMPL-X pose sequences.")
    x=np.column_stack((expr,pose[:,22]))
    channels=np.clip((x-params["centre"])/params["scale"]@params["weights"]+params["average"],0,1)
    names={str(v):i for i,v in enumerate(params["names"])}
    def column(name):return channels[:,names[name]]
    return np.column_stack((
        column("eyeBlinkLeft"),column("eyeBlinkRight"),
        .29*(column("eyeLookOutLeft")+column("eyeLookInRight")-column("eyeLookInLeft")-column("eyeLookOutRight"))*.5,
        .23*(column("eyeLookDownLeft")+column("eyeLookDownRight")-column("eyeLookUpLeft")-column("eyeLookUpRight"))*.5,
        # Each output below is a geometric actuator, decoded from recorded facial expression channels.
        column("jawOpen")*(1-.6*column("mouthClose")),
        .0032*column("browInnerUp")+.0064*column("browOuterUpLeft")-.0058*column("browDownLeft"),
        .0032*column("browInnerUp")+.0064*column("browOuterUpRight")-.0058*column("browDownRight"),
        .0050*column("mouthSmileLeft")-.004*column("mouthFrownLeft"),
        .0050*column("mouthSmileRight")-.004*column("mouthFrownRight"),
        .0030*column("mouthStretchLeft")+.0022*column("mouthSmileLeft")-.0032*column("mouthPucker"),
        -.0030*column("mouthStretchRight")-.0022*column("mouthSmileRight")+.0032*column("mouthPucker"),
        channels,
    )).astype("f4")

def apply_performance(model,data,performance,seconds):
    """Apply interpolated capture-derived controls after ordinary speech and before mj_forward."""
    if performance is None or mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"stylized_facial_rig")<0:
        return
    t=np.clip(float(seconds)*30,0,len(performance)-1);k=int(t)
    v=performance[k]+(performance[min(k+1,len(performance)-1)]-performance[k])*(t-k)
    eyes(model,data,blink=v[:2],gaze=v[2:4])
    joints=("instructor_speech_jaw","sculpt_brow_left_height","sculpt_brow_right_height",
            "sculpt_corner_left_height","sculpt_corner_right_height","sculpt_corner_left_span","sculpt_corner_right_span")
    movement=(.32*v[4],*v[5:11])
    for name,amount in zip(joints,movement):
        idx=model.joint(name).id
        data.qpos[model.jnt_qposadr[idx]]=np.clip(amount,*model.jnt_range[idx])
    if mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_NUMERIC,"multipart_clay_portrait")>=0:
        from character.clay_portrait.bind_speech import drive
        drive(model,data,v[11:])

