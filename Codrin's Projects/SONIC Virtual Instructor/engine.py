"""Run the local reply model, generative references and 50 Hz SONIC controller."""
import tempfile
import wave
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tokenizers import Tokenizer
import mujoco
from action_diffusion import ActionDiffusion,control_tokens
from course_intent import CourseIntent
from echo_motion import GesturePrior
from expressive_motion import EXPLAIN
from gesture_phrasing import Phrasing
from language import LanguageModel
from reference_track import to_control_rate,track_reference
from sonic import ASSETS,ROOT,FPS,REST,body_metrics,rollout,session,summarize
from speech import synthesize
from whole_body import WholeBodyRetarget,control_detail


def combine_reference(command,speech,orientation):
    """Protect command-bearing joints, then release them at the end of the phrase."""
    n=max(len(command),len(speech))
    ci=np.minimum(np.arange(n),len(command)-1)
    si=np.minimum(np.arange(n),len(speech)-1)
    target=command[ci,7:].copy()
    action_rot=Rotation.from_quat(command[ci][:,[4,5,6,3]]).as_matrix()
    excursion=np.quantile(abs(command[:,7:]-REST),.85,axis=0)
    weights=np.zeros(29)
    weights[12:15]=.35/(1+(excursion[12:15]/.18)**4)
    for group in (slice(15,22),slice(22,29)):
        engagement=np.linalg.norm(excursion[group][:4])
        weights[group]=.85/(1+(engagement/.80)**6)
    # Leave time to complete a turn or bow before giving the body back to speech.
    release=np.clip((np.arange(n)-len(command)+1)/(FPS*.55),0,1)
    release=release*release*(3-2*release)
    blend=weights+(1-weights)*release[:,None]
    target=(1-blend)*target+blend*speech[si]
    heading=np.arctan2(action_rot[-1,1,0],action_rot[-1,0,0])
    at=min(len(command)-1,len(orientation)-1)
    speech_heading=np.arctan2(orientation[at,1,0],orientation[at,0,0])
    oriented=Rotation.from_euler("z",heading-speech_heading).as_matrix()@orientation[si]
    delta=Rotation.from_matrix(np.swapaxes(action_rot,1,2)@oriented).as_rotvec()
    return target,action_rot@Rotation.from_rotvec(delta*release[:,None]).as_matrix()


class MotionSimulator:
    def __init__(self):
        torch.set_num_threads(4)
        self.tokenizer=Tokenizer.from_file(str(ROOT/"data/tokenizer.json"))
        self.motion=ActionDiffusion.load(ROOT/"checkpoints/motion.pt")
        self.robot=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
        self.encoder=session("model_encoder")
        self.decoder=session("model_decoder")
        self._prior=None
        self._phrasing=None
        self._performance=None
        self._retarget=None

    @property
    def performance(self):
        if self._performance is None:
            from semtalk_motion import Performance
            self._performance=Performance()
        return self._performance

    @property
    def prior(self):
        if self._prior is None:
            self._prior=GesturePrior()
        return self._prior

    @property
    def phrasing(self):
        if self._phrasing is None:
            self._phrasing=Phrasing()
        return self._phrasing

    def command(self,caption,seed):
        return self.motion.sample(self.tokenizer,caption,seed=seed)

    def act(self,plan,seed,voice=None,prepared=False,archive=None):
        if not prepared:
            with tempfile.TemporaryDirectory() as scratch:
                spoken=synthesize(plan["reply"],Path(scratch))
                return self.act(plan,seed,spoken,prepared=True,archive=archive)
        if voice is None:
            with tempfile.TemporaryDirectory() as scratch:
                silent=Path(scratch)/"silent.wav"
                seconds=max(1.2,len(plan["reply"].split())/2.65)
                with wave.open(str(silent),"wb") as out:
                    out.setparams((1,2,16000,0,"NONE","not compressed"))
                    out.writeframes(bytes(2*round(16000*seconds)))
                z,poses,metrics=self.act(plan,seed,silent,prepared=True,archive=archive)
                metrics.update(word_timing="estimated without a voice synthesizer",audio_condition="silence")
                return z,poses,metrics
        caption=plan["motion"]
        reply=plan["reply"]
        with wave.open(str(voice),"rb") as wav:
            seconds=wav.getnframes()/wav.getframerate()
        details=dict(speech_seconds=round(seconds,3),spoken_words=len(reply.split()))
        if caption=="stand quietly":
            command=control_tokens(self.command(caption,seed))
            n=max(len(command),round(seconds*FPS))
            tokens=command[np.minimum(np.arange(n),len(command)-1)]
            poses=rollout(tokens,self.robot,self.decoder)
            mode="explicit stillness"
        elif caption!=EXPLAIN and reply.startswith("I will "):
            tokens=control_tokens(self.command(caption,seed))
            poses=rollout(tokens,self.robot,self.decoder)
            mode="explicit instruction"
        else:
            motion,condition=self.performance.generate(reply,voice)
            details.update(condition)
            if self._retarget is None:
                self._retarget=WholeBodyRetarget(self.robot)
            joints,root,detail,errors=self._retarget(motion)
            details.update(errors)
            target,rotation=to_control_rate(joints,root,30)
            mode="reply-conditioned co-speech"
            if caption!=EXPLAIN:
                command=control_tokens(self.command(caption,seed))
                reference=rollout(command,self.robot,self.decoder)[:-1]
                target,rotation=combine_reference(reference,target,rotation)
                mode="explicit instruction with co-speech"
            tokens,poses=track_reference(target,rotation,self.robot,self.encoder,self.decoder,archive=archive)
            if archive is not None:
                archive["avatar_detail"]=control_detail(detail,len(poses),FPS)
                archive["reference_joints"]=target.astype(np.float32)
                archive["reference_root"]=Rotation.from_matrix(rotation).as_quat()[:,[3,0,1,2]].astype(np.float32)
                archive["smplx_pose_30hz"]=motion["poses"].astype(np.float32)
                archive["smplx_translation_30hz"]=motion["translation"].astype(np.float32)
                archive["smplx_expression_30hz"]=motion["expressions"].astype(np.float32)
                if "contact" in motion:
                    archive["foot_contact_30hz"]=motion["contact"].astype(np.float32)
                if "gate" in motion:
                    archive["semantic_gate"]=np.asarray(motion["gate"])
            details["controller_preroll_seconds"]=1.1
            details["gesture_model"]="SemTalk whole-body rhythm and semantic gesture models"
            details["pelvis_lateral_span_cm"]=round(float(100*np.ptp(poses[:,1])),2)
            details["waist_rotation_span_deg"]=np.round(np.rad2deg(np.ptp(poses[:,19:22],axis=0)),1).tolist()
            details["knee_span_deg"]=np.round(np.rad2deg(np.ptp(poses[:,[10,16]],axis=0)),1).tolist()
            details["knee_median_deg"]=np.rad2deg(np.median(poses[:,[10,16]],axis=0)).round(1).tolist()
            details["reference_knee_median_deg"]=np.rad2deg(np.median(target[:,[3,9]],axis=0)).round(1).tolist()
            details["avatar_neck_span_deg"]=np.round(np.rad2deg(np.ptp(detail[:,:3],axis=0)),1).tolist()
        wrists=body_metrics(self.robot,poses)["local"][:,4:6]
        travel=np.linalg.norm(np.diff(wrists,axis=0),axis=2).sum(axis=0)
        metrics=summarize(self.robot,poses)
        metrics.update(details,motion_mode=mode,left_wrist_path_m=round(float(travel[0]),3),
                       right_wrist_path_m=round(float(travel[1]),3))
        return tokens,poses,metrics


class Instructor(MotionSimulator):
    def __init__(self):
        super().__init__()
        self.language=LanguageModel.load(ROOT/"checkpoints/sft.pt")
        self.teacher=LanguageModel.load(ROOT/"checkpoints/teaching.pt")
        self.intent=CourseIntent()

    def plan(self,prompt):
        if not prompt.strip():
            raise ValueError("Enter an instruction.")
        generate=lambda question: self.language.answer(self.tokenizer,question)
        result=self.intent.coach(prompt,generate(prompt),generate)
        if not result["reply"] or not result["motion"]:
            raise ValueError("The language model could not produce both a reply and a movement description.")
        from teaching import choose_explanation,should_expand,teaching_prompt
        reply=result["reply"]
        if should_expand(reply) or "teaching_question" in result:
            spoken=self.teacher.answer(self.tokenizer,teaching_prompt(result.get("teaching_question",prompt),reply))["reply"]
            reply=choose_explanation(reply,spoken)
        return {"prompt":prompt,"reply":reply,"motion":result["motion"]}
