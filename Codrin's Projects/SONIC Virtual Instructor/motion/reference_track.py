"""Track a continuous full-body G1 reference with the live SONIC encoder and decoder."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from motion.sonic import FPS, REST, g1_observations, _integrate


def to_control_rate(joints, quat_wxyz, source_hz):
    if len(joints)<2 or len(joints)!=len(quat_wxyz):
        raise ValueError("Expected matching full-body joints and orientations for at least two frames.")
    source=np.arange(len(joints))/source_hz
    t=np.minimum(np.arange(round(len(joints)*FPS/source_hz))/FPS,source[-1])
    target=np.stack([np.interp(t,source,column) for column in joints.T],axis=1)
    rotations=Rotation.from_quat(np.asarray(quat_wxyz)[:,[1,2,3,0]])
    mats=Slerp(source,rotations)(t).as_matrix()
    first_heading=np.arctan2(mats[0,1,0],mats[0,0,0])
    # Anchor the recorded world heading in the simulator's starting frame.
    return target,Rotation.from_euler("z",-first_heading).as_matrix() @ mats


def track_reference(joints,rotations,model,encoder,decoder,warmup=55,archive=None):
    """Warm the actual controller into the first reference pose before speech starts.

    During the visible part, orientation features use the measured simulated base
    for every encoder tick. Only SONIC's decoded torques drive the returned poses.
    """
    limits=model.jnt_range[1:,:]
    bounded=np.clip(np.asarray(joints),limits[:,0]+.005,limits[:,1]-.005)
    if warmup:
        t=np.clip(np.arange(warmup)/(warmup*.76),0,1)
        ease=t**3*(10+t*(-15+6*t))
        lead=REST+(bounded[0]-REST)*ease[:,None]
        relative=Rotation.from_matrix(rotations[0]).as_rotvec()
        lead_rot=Rotation.from_rotvec(ease[:,None]*relative).as_matrix()
        bounded=np.concatenate([lead,bounded])
        rotations=np.concatenate([lead_rot,rotations])
    count=len(bounded)
    quat=Rotation.from_matrix(rotations).as_quat()[:,[3,0,1,2]]
    frames=np.arange(count)
    rows=g1_observations(bounded,quat,frames)
    horizon=np.minimum(frames[:,None]+5*np.arange(10),count-1)
    tokens=np.empty((count,64),np.float32)
    def encode(index,base):
        obs=rows[index:index+1]
        obs[0,601:661]=(base.T @ rotations[horizon[index],:,:2]).reshape(60)
        tokens[index]=encoder.run(["encoded_tokens"],{"obs_dict":obs})[0][0]
        return tokens[index]
    poses=_integrate(count,encode,model,decoder)
    if archive is not None:
        archive["warmup_tokens"]=tokens[:warmup].copy()
    return tokens[warmup:],poses[warmup:]

