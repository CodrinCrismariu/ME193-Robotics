"""Use a speech-trained human motion model through the hybrid G1 controller."""
import hashlib
import json
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp
from scipy.signal import resample_poly

from head_display.speech_activity import samples_mask
from professor_action.hybrid_motion import FPS, SpeechTrack, checked_words, read_speech, stabilize_support, stance_reference


def body_reference(qpos, hz, wav, limits, model, anchor):
    pcm,rate=read_speech(wav)
    duration=len(pcm)/rate
    if (qpos.ndim!=2 or qpos.shape[1]!=36 or len(qpos)<2 or not np.isfinite(qpos).all() or
            not 10<=hz<=120 or abs(len(qpos)/hz-duration)>.3):
        raise ValueError("Teacher motion must be a finite G1 trajectory aligned to its WAV")
    audible=samples_mask(pcm,rate)
    source=np.arange(len(qpos))/hz
    play=np.minimum(np.arange(len(audible))/FPS,source[-1])
    joints=gaussian_filter1d(qpos[:,7:],.75,axis=0,mode="nearest")
    root=Rotation.from_quat(qpos[:,[4,5,6,3]]).as_euler("ZYX")
    # Preserve the human timing and torso inclination. Remove only the global
    # heading of the source recording so it faces the current audience.
    root[:,0]=np.unwrap(root[:,0])
    root[:,0]-=np.median(root[:,0])
    angles=gaussian_filter1d(root,.75,axis=0,mode="nearest")
    rotations=Rotation.from_euler("ZYX",angles).as_matrix()
    if model is not None:
        joints=stabilize_support(model,joints,limits,anchor,rotations)
    joints=np.clip(PchipInterpolator(source,joints,axis=0)(play),*limits.T)
    orientations=Slerp(source,Rotation.from_matrix(rotations))(play).as_matrix()
    return SpeechTrack(joints,orientations,audible,duration)


class ArmPhrasing:
    """Condition the learned paired-arm decoder on the playing words and audio."""
    def __init__(self, path):
        from motion.hand_participation import Participation
        from motion.speech_features import Meaning

        self.policy = Participation(path)
        self.meaning = Meaning(threads=1)

    def apply(self, track, wav, words, limits):
        from motion.speech_features import RATE, acoustic

        pcm, rate = read_speech(wav)
        words = checked_words(words, track.seconds)
        divisor = gcd(rate, 16000)
        pcm = resample_poly(pcm,16000//divisor,rate//divisor)
        pcm /= max(.035,np.quantile(np.abs(pcm),.985))
        times = np.arange(max(2,int(np.ceil(track.seconds*RATE)))) / RATE
        features = np.c_[self.meaning.frames(words,times),acoustic(pcm,times,words)]
        seed = int.from_bytes(hashlib.sha256(wav).digest()[:8],"little")
        proposed = self.policy.apply(track.joints.copy(),features,seed,pose_fps=FPS,variation=False)
        if not np.isfinite(proposed).all():
            raise ValueError("Invalid learned arm motion")
        # Use the capture-trained decoder for how strongly each arm takes
        # part. Keep the source stroke directions and the slow posture changes.
        columns = np.array([[15,16,17,18],[22,23,24,25]])
        velocity = np.diff(proposed[:,columns],axis=0,prepend=proposed[:1,columns])*FPS
        activity = gaussian_filter1d(np.linalg.norm(velocity,axis=-1),.18*FPS,axis=0)
        contrast = (activity[:,0]-activity[:,1])/(.2+activity.sum(axis=1))
        weight = np.clip(1.5*contrast,-.60,.60)
        weights = np.column_stack((weight,-weight))
        joints = track.joints.copy()
        arms = joints[:,columns]
        neutral = gaussian_filter1d(arms,.45*FPS,axis=0,mode="nearest")
        joints[:,columns] = arms + weights[:,:,None]*(arms-neutral)
        return SpeechTrack(np.clip(joints,*limits.T),track.rotations,track.audible,track.seconds)


class HumanCoSpeech:
    """Archived exact-PCM references or local SemTalk with the same retargeter."""
    def __init__(self, anchor, tracks=None, arm_style=None):
        self.stance=stance_reference(anchor)
        self.tracks=None if tracks is None else {}
        self.performance=None
        self.arm_style=None if arm_style is None else ArmPhrasing(arm_style)
        if tracks is not None:
            for path in sorted(Path(tracks).glob("*/receipt.json")):
                receipt=json.loads(path.read_text(encoding="utf8"))
                if receipt.get("status")!="ok":
                    continue
                key=receipt["voice_sha256"]
                if key in self.tracks:
                    raise ValueError("Duplicate voice waveform in the reference set")
                self.tracks[key]=(path.with_name("sample-000.npz"),receipt["qpos_sha256"])
            if not self.tracks:
                raise ValueError("No validated SemTalk trajectory receipts")

    def source(self,wav,words,reply,model):
        if self.tracks is not None:
            identity=hashlib.sha256(wav).hexdigest()
            match=self.tracks.get(identity)
            if match is None:
                raise ValueError("The speech waveform has no exact matching human-motion reference")
            path,sha=match
            if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
                raise ValueError("The SemTalk reference checksum changed")
            with np.load(path,allow_pickle=False) as data:
                return data["qpos"],float(data["fps"])
        from motion.semtalk_motion import Performance
        from motion.whole_body import WholeBodyRetarget

        if self.performance is None:
            self.performance=Performance()
        text=reply or " ".join(item[2] for item in words)
        if not text.strip():
            raise ValueError("SemTalk needs the spoken reply")
        with TemporaryDirectory(prefix="semtalk-speech-") as scratch:
            path=Path(scratch)/"voice.wav"
            path.write_bytes(wav)
            motion,_=self.performance.generate(text,path)
        joints,rotation,_,_=WholeBodyRetarget(model)(motion)
        pose=np.c_[np.repeat([[0.,0.,self.stance[2]]],len(joints),axis=0),rotation,joints]
        return pose,30.

    def prepare(self,wav,words,limits,model=None,reply=None):
        if model is None:
            raise ValueError("The human-motion retargeter requires the G1 kinematic model")
        qpos,hz=self.source(wav,words,reply,model)
        track=body_reference(qpos,hz,wav,limits,model,self.stance)
        return self.arm_style.apply(track,wav,words,limits) if self.arm_style is not None else track
