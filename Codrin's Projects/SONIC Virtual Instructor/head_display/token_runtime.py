"""Causal motion-token inference for committed words and the original instruction."""
from pathlib import Path
import hashlib
import json
import numpy as np
import onnxruntime as ort

from head_display.block_runtime import BlockState
from head_display.listening_control import listening_bundle, standing_reference

class TokenPolicy:
    takes_instruction=True
    opening_blocks=2
    feature_count=394
    def __init__(self,folder):
        folder = Path(folder)
        self.standing = standing_reference(folder)
        weights = folder/"action-tokens.onnx"
        model_hash = hashlib.sha256(weights.read_bytes()).digest()
        config = folder/"action-config.npz"
        with np.load(config) as d:
            self.context=int(d["context"]);self.vocab=int(d["vocab"])
            self.temperature=float(d["temperature"]) if "temperature" in d else .6
        self.standing_ids = None
        self.pcm_history = False
        encoding = listening_bundle(folder)/"listening-history.npz"
        if encoding.is_file():
            with np.load(encoding, allow_pickle=False) as data:
                if str(data["model_sha256"]) != model_hash.hex():
                    raise ValueError("Standing token vocabulary differs from the loaded action model")
                self.standing_ids = data["ids"].astype(np.int64)
                self.pcm_history = bool(data["pcm_blocks"]) if "pcm_blocks" in data else False
                if self.standing_ids.shape != (2,) or np.any(self.standing_ids<0) or np.any(self.standing_ids>=self.vocab):
                    raise ValueError("Invalid standing token IDs")
        signature = hashlib.sha256(model_hash + config.read_bytes())
        if self.pcm_history:
            signature.update(self.standing.astype("<f4").tobytes())
            signature.update(self.standing_ids.astype("<i8").tobytes())
        self.motion_key = signature.hexdigest()
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        opts.add_session_config_entry("session.intra_op.allow_spinning","0")
        self.net=ort.InferenceSession(str(weights),opts,providers=["CPUExecutionProvider"])
        names={i.name for i in self.net.get_inputs()}
        self.plan_model=None
        self.cue=None
        if "plan" in names:
            from head_display.action_plan import ActionPlan
            self.plan_model=ActionPlan(folder)
            if (Path(folder)/"speech-cue.npz").is_file():
                from head_display.speech_cue import SpeechCue
                self.cue=SpeechCue(Path(folder)/"speech-cue.npz")
        self.sampled=any(v.name=="noise" for v in self.net.get_inputs())
        self.clock=self.net.get_inputs()[0].shape[-1]==395
    def start(self,rng):
        return TokenState(self,rng)

class TokenState(BlockState):
    def __init__(self,policy,rng):
        self.policy=policy;self.rng=rng
        self.features=np.zeros((policy.context,395 if policy.clock else 394),"f4")
        self.tick=0
        self.history=np.full((policy.context,2),policy.vocab,np.int64)
        self.valid=np.zeros(policy.context,bool)
        self.last=np.full(2,policy.vocab,np.int64)
        self.instruction=np.zeros(384,"f4")
        self.remaining=0.
        self.demonstrating=False
        self.plan=None
        self.plan_index=0
        self.stages=[]
        self.phase=0
        self.cues=[]
        self.onsets=[]
        self.word_seconds=.32
    def condition(self, text, meaning, *, word_vectors=None):
        self.tick=0
        words=[(0.,0.,w) for w in text.split()]
        if words:
            if word_vectors is None:
                word_vectors = meaning.encode(words)
            v = word_vectors.mean(axis=0)
            self.instruction=v/max(np.linalg.norm(v),1.e-8)
            if self.policy.plan_model is not None:
                self.plan=self.policy.plan_model.sample(text,self.instruction,self.rng)
                self.demonstrating=self.plan is not None
                if self.demonstrating and self.policy.cue is not None:
                    self.stages=self.policy.cue.stages(text,self.instruction)

    def needs_cue(self):
        return len(self.cues)<len(self.stages)

    def observe_words(self,words,vectors,folder):
        if not self.needs_cue():return
        cursor=0
        evidence={"text":" ".join(w for _,_,w in words),"phrase_start_block":self.tick,"cues":[]}
        while self.needs_cue() and cursor<len(words):
            stage=len(self.cues)
            family,_=self.stages[stage]
            result=self.policy.cue.locate(family,words[cursor:],vectors[cursor:])
            if result is None:break
            index,score=result
            index+=cursor
            start,end,word=words[index]
            at=self.tick+int(np.ceil(start/.08-1.e-7))
            self.cues.append(at)
            evidence["cues"].append(dict(stage=stage,word=word,family=str(self.policy.cue.weights["families"][family]),
                                          word_index=index,word_start_s=start,word_end_s=end,score=score,earliest_block=at))
            cursor=index+1
        (Path(folder)/"gesture-cue.json").write_text(json.dumps(evidence,indent=2))

    def predict(self,features,quiet_reference=False):
        if quiet_reference:
            count = len(features)
            kept = min(count, len(self.valid))
            if kept:
                ids = self.policy.standing_ids
                self.features[:] = np.roll(self.features, -kept, axis=0)
                self.history[:] = np.roll(self.history, -kept, axis=0)
                self.valid[:] = np.roll(self.valid, -kept)
                self.features[-kept:] = 0.
                self.history[-kept:] = self.policy.vocab if ids is None else ids
                self.valid[-kept:] = ids is not None
                self.last[:] = self.policy.vocab if ids is None else ids
            self.tick += count
            return np.repeat(self.policy.standing[None], count*4, axis=0)
        chunks=[]
        for row in np.asarray(features,dtype="f4"):
            self.features[:-1]=self.features[1:];self.features[-1,:394]=row[:394]
            if self.policy.clock:self.features[-1,394]=min(3.,self.tick*.08/4)
            self.tick+=1
            self.valid[:-1]=self.valid[1:];self.valid[-1]=True
            self.history[:-1]=self.history[1:];self.history[-1]=self.last
            if self.stages and self.phase+1<len(self.stages) and self.plan_index>=round(self.stages[self.phase][1]*len(self.plan)):
                self.phase+=1
            waiting=bool(self.stages and (self.phase>=len(self.cues) or self.tick-1<self.cues[self.phase]))
            prompt=np.zeros_like(self.instruction) if waiting else self.instruction
            inputs=dict(features=self.features[None],prompt=prompt[None],history=self.history[None],valid=self.valid[None])
            if self.policy.sampled:
                noise=self.rng.gumbel(size=(1,2,self.policy.vocab)).astype("f4")
                inputs["noise"]=noise*self.policy.temperature
            if self.policy.plan_model is not None:
                i=self.plan_index
                guided=self.plan is not None and not waiting and i<len(self.plan)
                inputs["plan"]=self.plan[i:i+1] if guided else np.zeros((1,48),"f4")
                inputs["guide"]=np.array([[float(guided)]],"f4")
                if guided and self.stages and len(self.onsets)<=self.phase:
                    family=self.stages[self.phase][0]
                    self.onsets.append(dict(stage=self.phase,family=str(self.policy.cue.weights["families"][family]),
                                            block=self.tick-1,plan_frame=i))
                self.plan_index+=int(guided)
            out=self.policy.net.run(None,inputs)
            ids,frames=out[:2]
            if self.policy.plan_model is not None:
                self.remaining=0. if self.plan is None or waiting else max(0,len(self.plan)-self.plan_index)*.08
                if self.plan is not None and self.plan_index==len(self.plan):self.instruction.fill(0)
            elif len(out)==3:
                self.remaining=float(out[2][0])
                self.demonstrating=self.demonstrating or self.remaining>.4
                if self.demonstrating and self.remaining<.10:self.instruction.fill(0)
            self.last=ids[0].copy();chunks.append(frames[0])
        return np.concatenate(chunks).astype("<f4")

    def predict_timed(self, features, mask, start_ticks):
        if not self.policy.pcm_history:
            return self.predict(features)
        active = np.asarray([mask[max(0, i):max(0, i+4)].any() for i in start_ticks], dtype=bool)
        return self.predict_voiced(features,active)

    def predict_voiced(self,features,active):
        boundaries = np.r_[0, np.flatnonzero(active[1:] != active[:-1])+1, len(active)]
        return np.concatenate([self.predict(features[a:b],quiet_reference=not active[a])
                               for a,b in zip(boundaries,boundaries[1:])])
    def settle(self,blocks=6,ending=True):
        if ending:
            self.instruction.fill(0)
            self.plan = None
            self.stages = []
            self.remaining = 0.
            self.demonstrating = False
        return super().settle(blocks,ending)
    def snapshot(self):
        return (self.history.copy(),self.features.copy(),self.valid.copy(),self.last.copy(),self.word_seconds)
    def resume(self,state):
        self.history,self.features,self.valid,self.last,self.word_seconds=state

