"""Bounded-lookahead co-speech inference at 12.5 Hz with 50 Hz SONIC output."""
from pathlib import Path
import numpy as np
import onnxruntime as ort
import soundfile as sf
from head_display.speech_activity import samples_mask
from motion.speech_features import acoustic, estimate_words, interpolate_semantics,word_timing

BLOCK,PAST,CHANNELS=4,8,81
RATE=12.5


def audio_window(rate,tick,n):
    return max(0,round((tick/RATE-.64)*rate)),round(((tick+n)/RATE+.02)*rate)


def block_acoustics(samples,rate,base,tick,n,activity=True):
    seconds=np.arange(tick,tick+n)/RATE
    left,_=audio_window(rate,tick,n)
    right=round((seconds[-1]+1/RATE+.02)*rate)
    left=max(base,left)
    local=np.asarray(samples[left-base:right-base],dtype="f4")
    if samples.dtype.kind=="i":
        local/=32768.
    if len(local)==0:
        local=np.zeros(1,"f4")
    origin=left/rate
    times=seconds-origin
    length=max(1,round(len(local)*16000/rate))
    y=np.interp(np.arange(length)*rate/16000,np.arange(len(local)),local).astype("f4")
    y/=max(.035,np.quantile(abs(y),.985))
    prosody=acoustic(y,times,[])[:,:7]
    speaking=None
    if activity:
        mask=samples_mask(local,rate)
        starts=np.rint(times*50).astype(int)
        speaking=np.array([mask[max(0,i):max(0,i+4)].any() for i in starts],dtype=bool)
    return prosody,speaking,origin


def voice_motion_features(samples,rate):
    # Describe the same completed-clip windows as the native PCM frontend.
    count=max(1,int(np.ceil(len(samples)/rate*RATE-1e-8)))
    windows=[]
    for tick in range(0,count,BLOCK):
        n=min(BLOCK,count-tick)
        left,right=audio_window(rate,tick,n)
        windows.append(block_acoustics(samples[left:right],rate,left,tick,n))
    return dict(rate=rate,samples=len(samples),
                acoustics=np.concatenate([window[0] for window in windows]).tolist(),
                speaking=np.concatenate([window[1] for window in windows]).tolist())


class BlockPolicy:
    def __init__(self,folder):
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        opts.add_session_config_entry("session.intra_op.allow_spinning","0")
        self.models=[ort.InferenceSession(str(Path(folder)/name),opts,providers=["CPUExecutionProvider"])
                     for name in ("block-cond.onnx","block-velocity.onnx")]
        self.feature_count=self.models[0].get_inputs()[0].shape[-1]
        path=Path(folder)/"block-pose.onnx"
        self.quiet_encoder=ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"]) if path.is_file() else None
        with np.load(Path(folder)/"block-scales.npz") as scales:
            self.mean,self.scale=scales["mean"],scales["scale"]

    def start(self,rng):
        return BlockState(self,rng)


class BlockState:
    def __init__(self,policy,rng):
        self.policy,self.rng=policy,rng
        self.history=np.zeros((PAST,len(policy.mean)),"f4")
        self.features=np.zeros((PAST,policy.feature_count),"f4")
        self.previous=None
        self.word_seconds=.32

    def snapshot(self):
        return self.history.copy(),self.features.copy(),self.previous.copy(),self.word_seconds

    def resume(self,state):
        self.history,self.features,self.previous,self.word_seconds=state

    def _sample(self,features,quiet_reference=False):
        n=len(features)
        if not 0<n<=BLOCK:raise ValueError("A motion block must contain 1 to 4 feature frames")
        features=np.asarray(features,dtype="f4")
        if features.shape[1]==394 and self.policy.feature_count==395:
            features=np.pad(features,((0,0),(0,1)))
        inputs=np.zeros((1,PAST+BLOCK,self.policy.feature_count),"f4")
        inputs[0,:PAST]=self.features
        inputs[0,PAST:PAST+n]=features
        cond,denoise=self.policy.models
        conditioning,continuation,activity=cond.run(None,dict(features=inputs,history=self.history[None]))
        x=self.rng.standard_normal((1,BLOCK,len(self.policy.mean)),dtype="f4")
        schedule=np.linspace(.995,.002,6)
        for t,u in zip(schedule[:-1],schedule[1:]):
            a,b=(np.array([t,u])+.008)/1.008*np.pi/2
            v=denoise.run(None,dict(noisy=x,time=np.array([t],"f4"),condition=conditioning))[0]
            x=np.cos(b-a).astype("f4")*x+np.sin(b-a).astype("f4")*v
        normalized=activity*x+(1-activity)*continuation
        raw=normalized[0,:n]*self.policy.scale+self.policy.mean
        raw[:,:64]=np.clip(raw[:,:64],-1,15/16)
        if self.policy.quiet_encoder is not None and (quiet_reference or raw.shape[1]==93):
            # Full-body models predict every joint. Re-encode that learned pose with
            # the pretrained SONIC codec so the 64 coordinates describe one body.
            raw[:,:64]=self.policy.quiet_encoder.run(None,{"pose":np.ascontiguousarray(raw[:,64:])})[0]
        normalized=(raw-self.policy.mean)/self.policy.scale
        self.history=np.concatenate((self.history,normalized))[-PAST:]
        self.features=np.concatenate((self.features,features))[-PAST:]
        return raw

    def predict_joints(self,features):
        if len(self.policy.mean)!=93:
            raise ValueError("Co-speech handoffs require a full-body G1 checkpoint")
        return self._sample(features)[:,64:]

    def predict(self,features,quiet_reference=False):
        knots=self._sample(features,quiet_reference)[:,:64]
        prev=np.vstack((knots[0] if self.previous is None else self.previous,knots[:-1]))
        self.previous=knots[-1].copy()
        f=np.arange(1,5,dtype="f4")[None,:,None]/4
        return (np.rint((prev[:,None,:]+f*(knots-prev)[:,None,:])*16)/16).reshape(-1,64).astype("<f4")

    def settle(self,blocks=6,ending=True):
        quiet=np.zeros((BLOCK,self.policy.feature_count),"f4")
        if self.policy.feature_count==395:quiet[:,-1]=float(ending)
        return np.concatenate([self.predict(quiet,quiet_reference=True) for _ in range(blocks)])

    def phrase(self,text,meaning,folder,finished,mark,cancel,on_block=None,*,use_display_words=False,
               predict_hosted=None):
        # Word embeddings use only committed text. The duration estimate comes from previous
        # phrases. The acoustic window never reads beyond the current 320 ms block + 20 ms.
        folder=Path(folder)
        first_tick=getattr(self,"tick",0)
        first_event=len(getattr(self,"onsets",()))
        words=estimate_words(text,max(.32,len(text.split())*self.word_seconds))
        vectors = None
        if use_display_words:
            while not finished.done():
                if cancel.wait(.012):
                    raise RuntimeError("Motion cancelled")
            vectors = (finished.result() or {}).get("word_vectors")
        if vectors is None:
            vectors = meaning.encode(words)
        if hasattr(self,"needs_cue") and self.needs_cue():
            # Predict relevance immediately from committed text. An unrelated phrase can
            # stream co-speech before synthesis finishes; a hit needs the true acoustic clock.
            import re
            family=self.stages[len(self.cues)][0]
            normalized=" ".join(re.findall("[a-z]+(?:'[a-z]+)*",text.lower()))
            if normalized!=" ".join(w for _,_,w in words):
                words=estimate_words(normalized,max(.32,len(normalized.split())*self.word_seconds))
                vectors=meaning.encode(words)
            if self.policy.cue.locate(family,words,vectors) is not None:
                native_clock=folder/"voice-words.json"
                while not finished.done() and not native_clock.is_file():
                    if cancel.wait(.012):raise RuntimeError("Motion cancelled")
                if native_clock.is_file():
                    import json
                    words=json.loads(native_clock.read_text())
                else:
                    finished.result()
                    from head_display.articulation import aligned_spoken_words
                    words=aligned_spoken_words(folder/"voice.wav")
                vectors=meaning.encode(words)
        if hasattr(self,"observe_words"):self.observe_words(words,vectors,folder)
        centers=np.array([.5*(a+b) for a,b,_ in words])
        parts=[]
        def describe_block(prosody,origin,tick,n):
            if cancel.is_set():
                raise RuntimeError("Motion cancelled")
            seconds=np.arange(tick,tick+n)/RATE
            relative=[(a-origin,b-origin,w) for a,b,w in words]
            word_features=word_timing(seconds-origin,relative)
            semantic = (interpolate_semantics(seconds, centers, vectors) if len(vectors)
                        else np.zeros((n,384), "f4"))
            quiet=prosody[:,0]<.006
            semantic[quiet]=0
            word_features[quiet]=0
            return np.column_stack((semantic,prosody,word_features))

        def predict_block(prosody,speaking,origin,tick,n,sr):
            features=describe_block(prosody,origin,tick,n)
            if getattr(self.policy,"pcm_history",False):
                parts.append(self.predict_voiced(features,speaking))
            else:
                parts.append(self.predict(features))
            if len(parts)==1:mark()
            if on_block is not None:on_block(tick,parts[-1],sr)

        def generate(samples,sr,base,tick,n):
            prosody,speaking,origin=block_acoustics(samples,sr,base,tick,n,
                                                   activity=getattr(self.policy,"pcm_history",False))
            predict_block(prosody,speaking,origin,tick,n,sr)

        tick=0
        spool=folder/"voice-stream.raw"
        info=folder/"voice-stream.rate"
        raw=np.empty(0,"<i2")
        base=received=0
        sr=None
        # Bytes enter the spool directly from the loopback TTS response, before voice.wav exists.
        while not finished.done():
            if cancel.is_set():raise RuntimeError("Motion cancelled")
            if info.is_file() and spool.is_file():
                if sr is None:sr=int(info.read_text())
                available=spool.stat().st_size//2
                if available>received:
                    with spool.open("rb") as f:
                        f.seek(2*received);new=np.frombuffer(f.read(2*min(available-received,sr//2)),dtype="<i2")
                    raw=np.concatenate((raw,new))
                    received+=len(new)
                opening=getattr(self.policy,"opening_blocks",BLOCK) if on_block is not None and tick==0 else BLOCK
                while received>=round(((tick+opening)/RATE+.02)*sr):
                    generate(raw,sr,base,tick,opening);tick+=opening
                    opening=BLOCK
                    keep=max(base,round((tick/RATE-.64)*sr))
                    raw=raw[keep-base:];base=keep
            if not finished.done():cancel.wait(.018)
        hosted=(finished.result() or {}).get("motion_features")
        if hosted is not None:
            sr=hosted["rate"]
            duration=hosted["samples"]/sr
            def windows():
                for start in range(0,len(hosted["acoustics"]),BLOCK):
                    prosody=np.asarray(hosted["acoustics"][start:start+BLOCK],dtype="f4")
                    speaking=np.asarray(hosted["speaking"][start:start+BLOCK],dtype=bool)
                    origin=audio_window(sr,start,len(prosody))[0]/sr
                    yield prosody,speaking,origin,start,len(prosody)

            if predict_hosted is not None and tick == 0 and on_block is None:
                features=np.concatenate([describe_block(prosody,origin,start,n)
                                         for prosody,_,origin,start,n in windows()])
                frames=predict_hosted(features,hosted["speaking"])
                if frames is not None:
                    parts.append(frames)
                    mark()
            if not parts:
                for window in windows():
                    predict_block(*window,sr)
        else:
            with sf.SoundFile(folder/"voice.wav") as completed:
                sr=completed.samplerate
                duration=len(completed)/sr
                total=max(1,int(np.ceil(duration*RATE-1e-8)))
                while tick<total:
                    n=min(BLOCK,total-tick)
                    base,end=audio_window(sr,tick,n)
                    completed.seek(base)
                    generate(completed.read(end-base,dtype="float32"),sr,base,tick,n)
                    tick+=n
        onsets=getattr(self,"onsets",())[first_event:]
        if onsets:
            import json
            report=[dict(event,local_s=(event["block"]-first_tick)/RATE) for event in onsets]
            (folder/"guided-starts.json").write_text(json.dumps(report,indent=2))
        if words:self.word_seconds=.7*self.word_seconds+.3*np.clip(duration/len(words),.18,.55)
        spool.unlink(missing_ok=True);info.unlink(missing_ok=True)
        return np.concatenate(parts)[:max(1,round(duration*50))]

