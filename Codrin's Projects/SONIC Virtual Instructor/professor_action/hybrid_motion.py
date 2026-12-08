"""Learned co-speech poses and measured-state joins for a single SONIC stream."""
from dataclasses import dataclass
import hashlib
from math import gcd
from io import BytesIO

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly
from scipy.spatial.transform import Rotation
import soundfile as sf

from head_display.block_runtime import BLOCK, RATE, BlockPolicy
from head_display.speech_activity import samples_mask
from motion.sonic import REST
from motion.sonic_reference import JOINT_ORDER
from motion.speech_features import Meaning, acoustic, estimate_words

FPS=50
JOIN_TICKS=27


@dataclass(frozen=True)
class SpeechTrack:
    joints: np.ndarray
    rotations: np.ndarray
    audible: np.ndarray
    seconds: float


def read_speech(wav):
    with sf.SoundFile(BytesIO(wav)) as source:
        if source.channels!=1 or not 8000<=source.samplerate<=48000 or not 0<source.frames<=90*source.samplerate:
            raise ValueError("Expected up to 90 seconds of mono instructor speech")
        rate=source.samplerate
        pcm=source.read(dtype="float32")
    if not np.isfinite(pcm).all():
        raise ValueError("Invalid speech samples")
    return pcm,rate


def stance_reference(path):
    anchor=np.load(path,allow_pickle=False)
    if (not isinstance(anchor,np.ndarray) or anchor.shape!=(36,) or not np.isfinite(anchor).all() or
            not .6<anchor[2]<.86 or not .98<=np.linalg.norm(anchor[3:7])<=1.02):
        raise ValueError("Expected a 36-value G1 stance captured during speech")
    root=Rotation.from_quat(anchor[[4,5,6,3]]).as_matrix()
    yaw=np.arctan2(root[1,0],root[0,0])
    basis=Rotation.from_euler("z",-yaw)
    anchor[:3]=[0,0,anchor[2]]
    anchor[3:7]=(basis*Rotation.from_matrix(root)).as_quat()[[3,0,1,2]]
    return anchor


class CoSpeech:
    """Restore the learned asymmetric 29-joint diffusion output on the motion host."""
    def __init__(self, bundle):
        self.policy=BlockPolicy(bundle)
        if len(self.policy.mean)!=93:
            raise ValueError("Expected the 93-channel full-body co-speech export")
        self.meaning=Meaning(threads=1)

    def prepare(self, wav, words, limits, model=None, reply=None):
        pcm,rate=read_speech(wav)
        duration=len(pcm)/rate
        if not words and reply:
            words=[(min(a,duration),min(b,duration),word)
                   for a,b,word in estimate_words(reply,duration)]
        words=checked_words(words,duration)
        audible=samples_mask(pcm,rate)
        d=gcd(rate,16000)
        signal=resample_poly(pcm,16000//d,rate//d).astype("f4")
        signal/=max(.035,np.quantile(np.abs(signal),.985))
        t=np.arange(max(2,int(np.ceil(duration*RATE))))/RATE
        features=np.column_stack((self.meaning.frames(words,t),acoustic(signal,t,words)))
        left=np.minimum((t*FPS).astype(int),len(audible)-1)
        voiced=np.logical_or.reduce([audible[np.minimum(left+j,len(audible)-1)] for j in range(4)])
        features[~voiced]=0
        state=self.policy.start(np.random.default_rng(int.from_bytes(hashlib.sha256(wav).digest()[:8],"little")))
        samples=np.concatenate([state.predict_joints(features[lo:lo+BLOCK])
                                for lo in range(0,len(features),BLOCK)])
        if not np.isfinite(samples).all():
            raise ValueError("Invalid co-speech G1 poses")
        # Filter predictions in joint space and keep all learned left-right differences.
        samples=gaussian_filter1d(samples,.72,axis=0,mode="nearest")
        if model is not None:
            samples=stabilize_support(model,samples,limits)
        playback=np.minimum(np.arange(len(audible))/FPS,t[-1])
        poses=np.clip(PchipInterpolator(t,samples,axis=0)(playback),*limits.T)
        return SpeechTrack(poses,np.repeat(np.eye(3)[None],len(poses),axis=0),audible,duration)


def stabilize_support(model,poses,limits,anchor=None,rotations=None):
    """Preserve flat, separated feet while allowing shared pelvis shifts."""
    data=mujoco.MjData(model)
    feet=[model.body(side+"_ankle_roll_link").id for side in ("left","right")]
    neutral=np.r_[[0,0,.789,1,0,0,0],REST] if anchor is None else anchor
    data.qpos[:]=neutral
    mujoco.mj_kinematics(model,data)
    neutral_positions=data.xpos[feet].copy()
    neutral_rotations=data.xmat[feet].reshape(2,3,3).copy()
    jac_pos,jac_rot=np.zeros((3,model.nv)),np.zeros((3,model.nv))
    out=np.clip(poses,*limits.T)
    previous=neutral[7:19].copy()
    quaternions=None if rotations is None else Rotation.from_matrix(rotations).as_quat()[:,[3,0,1,2]]
    for i,target in enumerate(out):
        data.qpos[7:]=target
        if quaternions is not None:
            data.qpos[3:7]=quaternions[i]
        mujoco.mj_kinematics(model,data)
        shift=(data.xpos[feet]-neutral_positions).mean(axis=0)
        positions=neutral_positions+np.clip(shift,[-.017,-.023,-.012],[.017,.023,.012])
        # Start from the previous planted configuration so the solver stays on
        # one continuous knee solution as the generated body shifts its weight.
        data.qpos[7:19]=previous
        for _ in range(4):
            mujoco.mj_kinematics(model,data)
            mujoco.mj_comPos(model,data)
            errors,rows=[],[]
            for i,body in enumerate(feet):
                attitude=data.xmat[body].reshape(3,3)
                rotation=Rotation.from_matrix(neutral_rotations[i]@attitude.T).as_rotvec()
                errors.extend((positions[i]-data.xpos[body],.16*rotation))
                mujoco.mj_jacBody(model,data,jac_pos,jac_rot,body)
                rows.extend((jac_pos[:,6:18].copy(),.16*jac_rot[:,6:18]))
            jac=np.vstack(rows)
            delta=np.linalg.solve(jac.T@jac+.035**2*np.eye(12),jac.T@np.concatenate(errors))
            data.qpos[7:19]=np.clip(data.qpos[7:19]+np.clip(delta,-.22,.22),*limits[:12].T)
        target[:12]=data.qpos[7:19]
        previous=target[:12].copy()
    return out


def checked_words(words,duration):
    if not isinstance(words,list) or len(words)>700:
        raise ValueError("Invalid timed words")
    clean=[]
    for word in words:
        if (not isinstance(word,(list,tuple)) or len(word)!=3 or
                not isinstance(word[2],str) or not 1<=len(word[2])<=64 or
                any(type(v) not in (int,float) or not np.isfinite(v) for v in word[:2]) or
                not 0<=word[0]<=word[1]<=duration+.08 or (clean and word[0]<clean[-1][0])):
            raise ValueError("Invalid word timing in speech packet")
        clean.append(tuple(word))
    return clean


def free_speech_arm(joints):
    """Keep a deliberate arm stroke intact and identify a quiet opposite arm."""
    arms = np.array([[15,16,17,18],[22,23,24,25]])
    offsets = np.abs(joints[:,arms]-joints[0,arms])
    per_joint = np.quantile(offsets,.9,axis=0)
    excursion = np.max(per_joint,axis=1)
    active, quiet = np.argmax(excursion), np.argmin(excursion)
    weights = np.zeros(29)
    if excursion[active] >= .32 and excursion[quiet] < .5*excursion[active]:
        # Shoulder, elbow, and support joints with appreciable action motion
        # keep the deliberate reference. A quiet shoulder can still gesture.
        weights[arms[quiet]] = np.clip(1. - per_joint[quiet]/.38,0.,1.)
    return weights


class SpeechArmTracking:
    """Restore learned arm excursions using the controller's measured joint feedback."""
    def __init__(self):
        self.bias = np.zeros(29)
        self.maximum = .22

    def update(self, target, measured):
        # A single offset is carried across the native reference horizon; its
        # future trajectory keeps all of the source model's relative timing.
        error = target[15:] - measured[15:]
        desired = np.clip(.72 * error, -self.maximum, self.maximum)
        self.bias[15:] += .18 * (desired - self.bias[15:])
        return self.bias

    def reset(self):
        self.bias.fill(0.)


@dataclass(frozen=True)
class Entry:
    """Match measured joint position and velocity to the new reference's 50 Hz horizon."""
    tick: int
    delta: np.ndarray
    velocity: np.ndarray
    rotation: np.ndarray

    @classmethod
    def from_measurement(cls, ref, frame, tick, qpos, qvel, orientation):
        next_frame=min(frame+1,len(ref.joints)-1)
        return cls(tick,qpos[7:]-ref.joints[frame],
                   qvel[6:]-(ref.joints[next_frame]-ref.joints[frame])*FPS,
                   Rotation.from_matrix(orientation@ref.rotations[frame].T).as_rotvec())

    def correction(self,ticks):
        t=np.clip((np.asarray(ticks)-self.tick)/JOIN_TICKS,0,1)
        weight=(1-t)**3*(1+3*t+6*t*t)
        velocity_weight=t*(1-t)**3*(JOIN_TICKS/FPS)
        return (weight[:,None]*self.delta+velocity_weight[:,None]*self.velocity,
                Rotation.from_rotvec(weight[:,None]*self.rotation).as_matrix())

    def apply(self,row,pose,base,targets,tick,limits):
        future_ticks=tick+5*np.arange(len(targets))
        additions,rotations=self.correction(future_ticks)
        following,_=self.correction(future_ticks+1)
        future=np.minimum(targets+1,len(pose.joints)-1)
        positions=np.clip(pose.joints[targets]+additions,*limits.T)
        future_pos=np.clip(pose.joints[future]+following,*limits.T)
        row[0,4:294]=positions[:,JOINT_ORDER].reshape(-1)
        row[0,294:584]=((future_pos-positions)*FPS)[:,JOINT_ORDER].reshape(-1)
        return base.T@rotations@pose.rotations[targets,:,:2]
