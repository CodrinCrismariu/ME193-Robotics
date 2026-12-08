"""A bounded text, voice and animation pipeline with ordered, acknowledged playback."""
from base64 import b64decode
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import wave
from queue import Empty, Full, Queue
import shutil
import threading
import time

import numpy as np

from head_display.articulation import timeline
from head_display.phrases import cached_layout, slice_take, speakable, voice_groups
from head_display.speech_activity import browser_window, wav_mask
from head_display.tutor import VOICE_MOTION, sentence_count
from head_display.voice import cached, digest, make_voice


def responsive_buffer_budget(first_phrase_ready):
    """Keep half the normal lookahead and wait for the full opening when possible."""
    return .5 if first_phrase_ready else 1.


class Turn:
    def __init__(self, job, folder, started, publisher):
        self.id = job
        self.folder = Path(folder)
        self.started = started
        self.publisher = publisher
        self.cv = threading.Condition(threading.RLock())
        self.cancel = threading.Event()
        self.user_interrupted = False
        self.parts = []
        self.starts = []
        self.ended = -1
        self.owner = None
        self.heartbeat = time.monotonic()
        self.progress = self.heartbeat
        self.complete = False
        self.legacy = False
        self.segmented = False
        self.buffered = False
        self.text_done=False
        self.hold_until=0.  # monotonic: later parts start no earlier (a body action plays without speech)
        self.phrase_words=[]
        self.audio_seconds={}
        self.display_assets = set()
        self.text_times=[]
        self.voice_starts={}
        self.body_starts={}
        self.speech_cost=[]
        self.body_cost=[]
        self.events = []
        self.refs = []
        self.frames = 0
        self.full = None
        self.full_speech = None
        self.full_seconds = None
        self.speech_revisions = {}
        self.prepared_reply=None
        self.speech_playback = getattr(publisher, "speech_playback", False) is True

    def mark(self, event, **fields):
        with self.cv:
            self.events.append(dict(event=event, t=round(time.monotonic()-self.started,3), **fields))

    def state(self, player=None):
        with self.cv:
            self.check_buffer()
            if self.owner and player == self.owner:
                self.heartbeat = time.monotonic()
            state=dict(id=self.id, ready=len(self.parts), complete=self.complete, ended=self.ended, buffered=self.buffered,
                        segmented=self.segmented,
                        responsive_budget=responsive_buffer_budget(any(part["text"] for part in self.parts)),
                        owned=bool(self.owner and self.owner!=player and time.monotonic()-self.heartbeat<10))
            hosted=[i for i, part in enumerate(self.parts) if part.get("display_voice")]
            if hosted:
                state["display_clips"]=hosted
            if self.display_assets:
                state["display_prepared"] = sorted(self.display_assets)
            return state

    def add(self, index, text, info, tokens, motion_part=None, *, speech=None):
        if self.speech_playback and speech is None:
            speech = wav_mask(self.folder/str(index)/"voice.wav")
        with self.cv:
            assert index == len(self.parts)
            self.display_assets.discard(index)
            self.parts.append(dict(text=text, seconds=float(info["seconds"]), tokens=tokens, offset=self.frames,
                                   speech=speech, display_voice=info.get("display_voice") is True))
            if motion_part is not None:
                self.publisher.set_trajectory(self.id,self.frames,motion_part)
            self.frames += len(tokens)
            self.check_buffer()
            self.cv.notify_all()

    def check_buffer(self):
        if not self.buffered or self.starts or not self.parts:
            return
        now=time.monotonic()
        ready=sum(bool(part.get("text")) for part in self.parts)
        bank=sum(p["seconds"] for p in self.parts)
        if self.text_done and ready==len(self.phrase_words):
            self.buffered=False
            self.mark("lookahead_ready",audio_buffer=round(bank,2),ready=ready)
            return
        if not self.speech_cost or not self.body_cost:
            return
        # Speech synthesis overlaps the preceding phrase's body inference. Charge
        # each playback deadline only for the work still outstanding on each worker.
        spoken=sum(self.audio_seconds.values())
        words=sum(self.phrase_words[i] for i in self.audio_seconds)
        seconds_per_word=spoken/max(1,words)
        voice_rtf=1.15*max(.18,*self.speech_cost[-3:])
        body_rtf=1.15*max(.18,*self.body_cost[-3:])
        voice_free=body_free=now
        deadline=now+bank
        for i in range(ready,len(self.phrase_words)):
            seconds=self.audio_seconds.get(i,max(.8,seconds_per_word*self.phrase_words[i]))
            if i not in self.audio_seconds:
                voice_free=max(now,self.voice_starts.get(i,voice_free)+seconds*voice_rtf+.12)
            body_free=max(now,self.body_starts.get(i,max(voice_free,body_free))+seconds*body_rtf+.15)
            if body_free+.45>deadline:
                return
            deadline+=seconds if i in self.audio_seconds else .85*seconds
        if not self.text_done:
            if len(self.text_times)<2:
                return
            # If the tutor produces words slower than the speaker reads them, a
            # single next clause can fit while later clauses starve. Project several
            # deadlines with the measured text, acoustic, and motion rates.
            intervals=[(b-a)/max(1,n) for a,b,n in zip(self.text_times,self.text_times[1:],self.phrase_words[1:])]
            n=min(12,max(6,round(sum(self.phrase_words[-3:])/len(self.phrase_words[-3:]))))
            seconds=n*seconds_per_word
            text_cursor=self.text_times[-1]
            for _ in range(3):
                text_cursor+=n*max(intervals[-3:])
                voice_free=max(voice_free,text_cursor,now)+seconds*voice_rtf
                body_free=max(body_free,voice_free)+seconds*body_rtf
                if body_free+.45>deadline:return
                deadline+=seconds
        self.buffered=False
        self.mark("lookahead_ready",audio_buffer=round(bank,2),ready=ready)

    def ahead(self, index):
        with self.cv:
            while self.owner and index > self.ended+4 and not self.cancel.is_set():
                if time.monotonic()-self.progress>90:
                    raise TimeoutError("Playback stopped acknowledging speech. Reopen the face and enable audio.")
                self.cv.wait(.4)

    def play(self, index, player, lead=.1, confirm_activity=False, track_clock=False):
        with self.cv:
            if self.cancel.is_set():
                return {"play":False}
            if self.owner and self.owner!=player and time.monotonic()-self.heartbeat<10:
                return {"play":False}
            if self.legacy and index is not None:
                return {"play":False}
            if index is None:
                if self.segmented or not self.complete or (self.starts and not self.legacy):
                    return {"play":False}
                self.legacy = True
                index = 0
            if type(index) is not int or index<0 or index>=len(self.parts) or index>len(self.starts):
                return {"play":False}
            now = time.monotonic()
            if self.speech_playback and self.owner and self.owner != player:
                self.publisher.clear_playback(self.id)
                self.speech_revisions.clear()
            self.owner, self.heartbeat = player, now
            if index == len(self.starts):
                prev_end = self.starts[-1]+self.parts[index-1]["seconds"] if index else now
                start = max(now+min(.6,max(.035,lead)),prev_end,self.hold_until)
                part = self.parts[index]
                if self.publisher:
                    ref = self.full if self.legacy else part["tokens"]
                    audio = {}
                    if self.speech_playback:
                        mask = self.full_speech if self.legacy else part["speech"]
                        seconds = self.full_seconds if self.legacy else part["seconds"]
                        audio = dict(speech_activity=() if confirm_activity else mask, audio_seconds=seconds)
                        if confirm_activity and track_clock:
                            audio["browser_clock"] = True
                    done = self.publisher.start(ref, start, part["offset"], self.cancel, turn=self.id, **audio)
                    self.refs.append(done)
                self.starts.append(start)
                self.progress=start
                self.mark("scheduled", part=index, start=round(start-self.started,4))
            return {"play":True,"start_in":self.starts[index]-time.monotonic(),
                    "activity":self.speech_playback and confirm_activity}

    def playback(self, index, player, update):
        with self.cv:
            if not self.speech_playback or player != self.owner or self.cancel.is_set():
                return False
            if self.legacy:
                if index is not None:
                    return False
                index = 0
            if type(index) is not int or not self.ended < index < len(self.starts):
                return False
            revision = update.get("revision")
            if type(revision) not in (int, float) or not np.isfinite(revision):
                return False
            if revision <= self.speech_revisions.get(index, -1):
                return False
            part = self.parts[index]
            seconds = self.full_seconds if self.legacy else part["seconds"]
            mask = self.full_speech if self.legacy else part["speech"]
            window = browser_window(mask, seconds, update, time.monotonic())
            self.publisher.set_playback(self.id, part["offset"], window)
            self.speech_revisions[index] = revision
            return True

    def end(self, index, player):
        with self.cv:
            if self.cancel.is_set() or player!=self.owner or not self.starts:
                return False
            if self.legacy and index is None:
                if time.monotonic()+.15 < self.starts[0]+sum(p["seconds"] for p in self.parts):
                    return False
                self.ended=len(self.parts)-1
            elif type(index) is int and 0<=index<len(self.starts):
                # End notifications can cross in flight. Only advance a contiguous prefix.
                if time.monotonic()+.15 < self.starts[index]+self.parts[index]["seconds"]:
                    return False
                if index==self.ended+1:
                    self.ended=index
                elif index>self.ended:
                    return False
            else:
                return False
            self.mark("ended",part=self.ended)
            self.heartbeat=time.monotonic()
            self.progress=self.heartbeat
            self.cv.notify_all()
            return True

    def wait_end(self):
        with self.cv:
            deadline=time.monotonic()+max(90,sum(p["seconds"] for p in self.parts)+35)
            while self.ended < len(self.parts)-1 and not self.cancel.is_set():
                left=deadline-time.monotonic()
                if left<=0:
                    raise TimeoutError("The display did not confirm the final spoken phrase.")
                self.cv.wait(left)
            if self.cancel.is_set():
                return False
        if self.refs and not self.refs[-1].wait(8):
            raise TimeoutError("The final SONIC reference did not finish.")

    def attach_settling(self,tail):
        with self.cv:
            if self.user_interrupted:
                return
            part=self.parts[-1]
            offset=self.frames
            prior=len(part["tokens"])
            part["tokens"]=np.concatenate((part["tokens"],tail))
            self.frames+=len(tail)
            if self.publisher and len(self.starts)==len(self.parts):
                audio = {"speech_activity": ()} if self.speech_playback else {}
                done=self.publisher.start(tail,self.starts[-1]+prior/50,offset,self.cancel,turn=self.id,**audio)
                self.refs.append(done)
            np.save(self.folder/str(len(self.parts)-1)/"sonic-tokens.npy",part["tokens"])
            self.mark("learned_settling",frames=len(tail),offset=offset)

    def save(self):
        with self.cv:
            (self.folder/"timings.json").write_text(json.dumps(self.events,indent=2))


@lru_cache(maxsize=1)
def motion_version(root):
    h=hashlib.sha256(b"sonic-co-speech-v1")
    files=["assets/edge-motion/speech-cond.onnx","assets/edge-motion/speech-velocity.onnx",
                 "assets/edge-motion/scales.npz","assets/semantics/model.onnx","motion/speech_features.py",
                 "head_display/motion.py"]
    if (root/"assets/edge-motion/block-cond.onnx").exists():
        files+=["assets/edge-motion/"+x for x in ("block-cond.onnx","block-velocity.onnx","block-scales.npz")]
        if (root/"assets/edge-motion/block-pose.onnx").exists():files.append("assets/edge-motion/block-pose.onnx")
        files.append("head_display/block_runtime.py")
    selection=os.environ.get("INSTRUCTOR_ACTION_HEAD","default")
    h.update(selection.encode())
    full=root/"assets/edge-motion/fullbody"
    if full.is_dir() and selection!="previous":
        files+=[str(q.relative_to(root)) for q in sorted(full.iterdir()) if q.suffix in (".onnx",".npz",".npy")]
    if selection=="gru":files.append("head_display/native_action.py")
    if selection=="tokens":
        folder = root/"assets/edge-motion"/os.environ.get("INSTRUCTOR_TOKEN_BUNDLE","tokens")
        files += ["head_display/token_runtime.py","head_display/block_runtime.py","head_display/speech_activity.py"]
        for name in ("action-tokens.onnx","action-config.npz","action-plan.onnx","action-plan.npz","speech-cue.npz",
                     "listening/listening-rest.npy","listening/listening-history.npz"):
            if (folder/name).is_file():
                files.append(str((folder/name).relative_to(root)))
    for path in files:
        h.update(digest(root/path).encode())
    return h.hexdigest()


def saved_motion(root, cache):
    if cache is None or not (cache/"face.json").is_file():
        return None
    try:
        info=json.loads((cache/"motion.json").read_text())
        if info["model"]!=motion_version(root) or info["voice"]!=digest(cache/"voice.wav"):
            return None
        track=cache/"sonic-tokens.npy"
        if info["sha256"]!=digest(track):
            return None
        z=np.load(track,allow_pickle=False)
        if z.ndim==2 and z.shape[1]==64 and len(z)>0 and np.isfinite(z).all():
            return z
    except (ValueError,OSError,KeyError):
        pass
    return None


def store_motion(root, folder, cache):
    # Only the caller's verified speech-only performance is eligible for exact-audio replay.
    if cache is None or digest(folder/"voice.wav")!=digest(cache/"voice.wav"):
        return
    track=folder/"sonic-tokens.npy"
    tmp=cache/"sonic-tokens.tmp"
    shutil.copyfile(track,tmp)
    tmp.replace(cache/"sonic-tokens.npy")
    info=dict(model=motion_version(root),voice=digest(cache/"voice.wav"),sha256=digest(track))
    tmp=cache/"motion.tmp"
    tmp.write_text(json.dumps(info))
    tmp.replace(cache/"motion.json")


def decode_word_vectors(record, count, encoder):
    from motion.speech_features import SEMANTIC

    if not isinstance(record, dict) or record.get("encoder") != encoder:
        return None
    size = count * SEMANTIC * 4
    packed = record.get("data")
    if not isinstance(packed, str) or len(packed) != 4 * ((size + 2) // 3):
        return None
    try:
        raw = b64decode(packed, validate=True)
    except ValueError:
        return None
    if len(raw) != size:
        return None
    result = np.frombuffer(raw, dtype="<f4").reshape(count, SEMANTIC)
    return result if np.isfinite(result).all() else None


def display_word_vectors(record, text, encoder):
    from motion.speech_features import estimate_words

    return decode_word_vectors(record, len(estimate_words(text, .32)), encoder)


def display_phrase(bridge,turn,index,text,word_encoder=None):
    from head_display.block_runtime import RATE

    options = {"motion_features": True}
    if word_encoder is not None:
        options["word_encoder"] = word_encoder
    info = bridge.synthesize_voice(turn, index, text, index == 0, **options)
    if not isinstance(info,dict) or info.get("spoken_text")!=text:
        raise ValueError("The display voice returned different text")
    features=info["motion_features"]
    samples,rate=features["samples"],features["rate"]
    if type(samples) is not int or samples<=0 or type(rate) is not int or rate<=0 or info["seconds"]!=samples/rate:
        raise ValueError("Invalid display audio length")
    count=max(1,int(np.ceil(samples/rate*RATE-1e-8)))
    acoustics=np.asarray(features["acoustics"],dtype="f4")
    speaking=np.asarray(features["speaking"])
    activity=np.asarray(info["activity"])
    if (acoustics.shape!=(count,7) or not np.isfinite(acoustics).all()
            or speaking.shape!=(count,) or speaking.dtype.kind!="b"
            or activity.shape!=((samples*50+rate-1)//rate,) or activity.dtype.kind!="b"):
        raise ValueError("Invalid display motion conditioning")
    info["display_voice"]=True
    if word_encoder is not None:
        vectors = display_word_vectors(info.pop("motion_words", None), text, word_encoder)
        if vectors is not None:
            info["word_vectors"] = vectors
    return info


def prepare(app,turn,plan,voice,general=False,tutor=None,fresh=False,*,prepared=None):
    root = app.root
    from head_display.voice import fast_voice_info
    dubbed = voice=="piper"
    slow_voice = not dubbed and fast_voice_info(root) is None
    explicit = plan["motion"]!=VOICE_MOTION
    continuous = plan.get("trajectory")
    turn.continuous = bool(continuous)
    turn.prepared_reply=prepared
    if continuous:
        from head_display.listening_control import standing_reference
        from head_display.trajectory_playback import action_embedding, motion_part
        from motion.speech_features import Meaning
        meaning = app.trajectory_meaning
        if meaning is None:
            app.trajectory_meaning = meaning = Meaning(threads=1)
        text_embedding = action_embedding(meaning,continuous["description"])
        standing = standing_reference(app.trajectory_bundle)
    phrases, voiced = Queue(4), Queue(1)
    end = object()
    errors = []
    hit = None if general or fresh else cached(root,plan["reply"],voice)
    replay=saved_motion(root,hit) if not continuous and not explicit and os.environ.get("INSTRUCTOR_ACTION_HEAD")!="tokens" else None
    layout=[(plan["reply"],None)] if replay is not None else cached_layout(hit,plan.get("reply",""))
    turn.buffered = hit is None
    rng = np.random.default_rng()
    action = previous = None
    if not continuous and replay is None and app.motion is None:
        app.motion=app.motion_warmup.result()
    policy=getattr(app.motion,"block_policy",None) if replay is None and not continuous else None
    block_state=policy.start(rng) if policy else None
    display_voice=getattr(app,"native_voice",None) if policy and general and not explicit and not continuous and not dubbed else None
    direct_tokens=bool(getattr(policy,"takes_instruction",False))
    opening_frames=24 if direct_tokens else 16
    action_future=app.models.submit(app.motion.action,plan["motion"],np.random.default_rng()) if explicit and not continuous and not direct_tokens and app.motion is not None else None
    emitted_frames=0
    prefix_sent=threading.Event()
    last_speech=getattr(app,"speech_state",None)
    app.speech_state=None
    if block_state and last_speech is not None:block_state.resume(last_speech)
    word_encoder = None
    if display_voice and (pending_encoder := getattr(app, "native_word_encoder", None)):
        try:
            word_encoder = pending_encoder.result()
        except OSError:
            pass

    def condition_motion():
        prompt = plan.get("prompt", "")
        began = time.monotonic()
        vectors = None
        if word_encoder and getattr(app, "native_instruction_words", False) and prompt.split():
            try:
                reply = display_voice.request("/motion-instruction", dict(text=prompt, word_encoder=word_encoder),
                                              timeout=.65)
                if isinstance(reply, dict) and reply.get("text") == prompt:
                    vectors = decode_word_vectors(reply, len(prompt.split()), word_encoder)
            except (OSError, ValueError, TypeError, RuntimeError):
                pass
        if vectors is None:
            block_state.condition(prompt, app.motion.meaning)
        else:
            block_state.condition(prompt, app.motion.meaning, word_vectors=vectors)
        turn.mark("motion_instruction", location="uno" if vectors is None else "display",
                  seconds=round(time.monotonic()-began, 3))

    # Start understanding the motion while the tutor reads the question.
    condition_future = app.models.submit(condition_motion) if direct_tokens else None
    block_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="speech-blocks") if policy else None

    def send(q, item):
        while not turn.cancel.is_set():
            try:
                q.put(item,timeout=.2)
                return True
            except Full:
                pass
        return False

    def get(q):
        while not turn.cancel.is_set():
            try:
                return q.get(timeout=.2)
            except Empty:
                pass
        if errors:
            raise errors[0]
        raise RuntimeError("Speech generation stopped.")

    def guard(fn):
        def run():
            try:
                fn()
            except Exception as exc:
                errors.append(exc)
                turn.cancel.set()
        return run

    def text_worker():
        if layout:
            source = iter(layout)
        else:
            options = (dict(cue=continuous["cue"],tool_results=continuous["observed"]) if continuous else {})
            if prepared is not None:
                options.update(prepared=prepared,cancel=turn.cancel)
            fragments = tutor.fragments(plan["prompt"],plan.get("recent_motion"),**options) if general else [plan["reply"]]
            sentences=speakable(fragments,lambda:general and tutor.limited,sentence_count(plan["prompt"]) if general else None,incremental_clauses=direct_tokens or bool(continuous))
            groups=voice_groups(sentences,slow_voice) if general else sentences
            source=((phrase,None) for phrase in groups)
        # Only an explicit action needs one phrase of lookahead to preserve its entire final tail.
        pending = None
        count = 0
        for item in source:
            if turn.cancel.is_set():
                return
            if count==0:
                if prepared is not None and prepared.used:
                    turn.mark("tutor_preview_reused",lead_s=round(turn.started-prepared.started,3))
                turn.mark("first_text")
            count+=1
            with turn.cv:
                turn.phrase_words.append(len(item[0].split()))
                turn.text_times.append(time.monotonic())
                turn.check_buffer()
            if explicit and not direct_tokens and not continuous:
                if pending and not send(phrases,(*pending,False)):
                    return
                pending=item
            elif not send(phrases,(*item,False)):
                return
        if pending:
            send(phrases,(*pending,True))
        if not count:
            raise ValueError("The tutor returned no complete spoken sentence.")
        with turn.cv:
            turn.text_done=True
            turn.check_buffer()
        turn.mark("text_complete")
        send(phrases,end)

    def publish_opening(source, rate, chunks):
        nonlocal emitted_frames
        if turn.user_interrupted:
            return
        # The prefix ends on a SONIC tick, a video frame and an exact PCM sample.
        # Only expose it when subsequent samples are already available.
        raw=source/"voice-stream.raw"
        # A playable chunk carries multiple syllables even when the network is busy.
        length=opening_frames if emitted_frames==0 else 48
        stop=emitted_frames+length
        if sum(map(len,chunks))<stop or not raw.is_file() or (source/"voice.wav").exists():return
        lo=round(rate*emitted_frames/50);hi=round(rate*stop/50)
        if raw.stat().st_size<2*(hi+rate//25):return
        count=hi-lo
        public=turn.folder/str(len(turn.parts))
        public.mkdir(exist_ok=True)
        with raw.open("rb") as pcm, wave.open(str(public/"voice.wav"),"wb") as dst:
            pcm.seek(2*lo)
            dst.setparams((1,2,rate,0,"NONE",""))
            dst.writeframes(pcm.read(2*count))
        ref=root/"private/reference.wav"
        meta=dict(**fast_voice_info(root),synthetic=True,spoken_text="",
                  voice_label=json.loads((root/"private/profile.json").read_text())["label"],
                  reference_sha256=digest(ref),output_sha256=digest(public/"voice.wav"),seconds=count/rate)
        (public/"voice.json").write_text(json.dumps(meta))
        face=timeline(public/"voice.wav",root/"calibration.npz")
        (public/"face.json").write_text(json.dumps(face,separators=(",",":")))
        codes=np.concatenate(chunks)[emitted_frames:stop].copy()
        if action_future is not None:
            act=action_future.result()[emitted_frames:stop]
            n=min(len(codes),len(act));codes[:n]=act[:n]
        np.save(public/"sonic-tokens.npy",codes)
        turn.add(len(turn.parts),"",meta,codes)
        emitted_frames=stop
        prefix_sent.set()
        turn.mark("opening_pcm_ready",samples=count,seconds=count/rate,offset=lo)
        app.update("ready for iPad")

    host=display_voice
    motion_host=display_voice if direct_tokens and getattr(app,"native_motion_tokens",False) else None

    def offload_motion(index,features,speaking):
        nonlocal motion_host
        if motion_host is None:
            return None
        from head_display.remote_tokens import predict

        def exchange(payload):
            reply=motion_host.request("/motion-tokens",payload,timeout=.45)
            if turn.cancel.is_set():
                raise RuntimeError("Motion cancelled")
            return reply

        began=time.monotonic()
        try:
            frames=predict(block_state,features,speaking,exchange)
        except (OSError,ValueError,KeyError,TypeError,RuntimeError,OverflowError) as exc:
            if turn.cancel.is_set():
                raise
            motion_host=None
            turn.mark("display_motion_fallback",part=index,error=str(exc))
            return None
        if frames is not None:
            turn.mark("display_motion_tokens",part=index,frames=len(frames),
                      seconds=round(time.monotonic()-began,3))
        return frames

    def render_display(index,text,folder):
        nonlocal host
        try:
            return display_phrase(host, turn.id, index, text, word_encoder)
        except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
            host=None
            turn.mark("display_voice_fallback",part=index,error=str(exc))
            if turn.cancel.is_set():
                raise RuntimeError("Speech generation stopped.")
            return app.voice_worker.submit(make_voice,root,text,folder,voice,True,fresh,index==0).result()

    def audio_worker():
        nonlocal host
        i=0
        while True:
            item=get(phrases)
            if item is end:
                send(voiced,end)
                return
            text,cut,final=item
            turn.ahead(i)
            if turn.cancel.is_set():
                return
            folder=turn.folder/("phrase-"+str(i))
            folder.mkdir(exist_ok=True)
            with turn.cv:
                turn.voice_starts[i]=time.monotonic()
            turn.mark("voice_start",part=i)
            block_future=None
            voice_future=None
            use_display_words = False
            allow_opening=(not display_voice and i==0 and policy and not cut and hit is None and not dubbed and not slow_voice
                           and os.environ.get("INSTRUCTOR_PARTIAL_OPENING")=="1")
            if cut:
                info=slice_take(hit,folder,text,cut)
                voice_future=Future()
                voice_future.set_result(info)
            elif host:
                if condition_future is not None:
                    condition_future.result()
                if hasattr(block_state,"needs_cue") and block_state.needs_cue():
                    host=None
                else:
                    use_display_words = word_encoder is not None
                    voice_future=app.models.submit(render_display,i,text,folder)
            if voice_future is None:
                args=(root,text,folder,voice)
                options = {"first_pcm_seconds": opening_frames/50+.04} if allow_opening else {}
                voice_future=app.voice_worker.submit(make_voice,*args,bool(policy) or bool(continuous),fresh,i==0,**options)
            if policy:
                if condition_future is not None:condition_future.result()
                chunks=[]
                def block(tick,codes,rate,source=folder,label=text,collected=chunks):
                    collected.append(codes)
                    publish_opening(source,rate,collected)
                options=dict(use_display_words=use_display_words)
                if motion_host is not None:
                    options["predict_hosted"]=lambda features,speaking,part=i:offload_motion(part,features,speaking)
                block_future=block_pool.submit(block_state.phrase,text,app.motion.meaning,folder,voice_future,
                        lambda part=i:turn.mark("first_motion_block",part=part),turn.cancel,
                        block if allow_opening else None, **options)
            if not cut:
                info=voice_future.result()
                if layout and hit and (hit/"face.json").is_file():
                    shutil.copyfile(hit/"face.json",folder/"face.json")
            with turn.cv:
                turn.audio_seconds[i]=info["seconds"]
                if info.get("display_voice"):
                    turn.display_assets.add(i)
                turn.speech_cost.append((time.monotonic()-turn.voice_starts[i])/max(.1,info["seconds"]))
                turn.check_buffer()
            if info.get("word_vectors") is not None:
                turn.mark("display_motion_words", part=i)
            turn.mark("voice_ready",part=i,cached=bool(info.get("cached")),seconds=round(info["seconds"],3),
                      location="display" if info.get("display_voice") else "uno",synthesis_s=info.get("wall_s"))
            if not send(voiced,(i,text,folder,info,final,block_future)):
                return
            i+=1

    threads=[threading.Thread(target=guard(f),daemon=True) for f in (text_worker,audio_worker)]
    for th in threads:
        th.start()
    def motion():
        nonlocal action,previous
        if replay is not None:
            return replay
        if app.motion is None:
            app.motion=app.motion_warmup.result()
        z=app.motion.speech(text,folder/"voice.wav",rng)
        if previous is not None:
            n=min(6,len(z))
            blend=(np.arange(1,n+1)/(n+1))[:,None]
            z[:n]=np.rint((previous*(1-blend)+z[:n]*blend)*16)/16
        previous=z[-1].copy()
        return z
    try:
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix="learned-motion") as body:
            while True:
                item=get(voiced)
                if item is end:
                    break
                i,text,folder,info,final,block_future=item
                with turn.cv:
                    turn.body_starts[i]=time.monotonic()
                future = None if continuous else (block_future if block_future is not None else body.submit(motion))
                if not info.get("display_voice") and not (folder/"face.json").is_file():
                    face=timeline(folder/"voice.wav",root/"calibration.npz",dubbed=dubbed)
                    (folder/"face.json").write_text(json.dumps(face,separators=(",",":")))
                turn.mark("face_ready",part=i)
                if continuous:
                    track = motion_part(folder,text,meaning,text_embedding,continuous["cue"],i==0)
                    tokens = np.repeat(standing[None],len(track.voiced),axis=0)
                else:
                    track = None
                    tokens=future.result()
                with turn.cv:
                    turn.body_cost.append((time.monotonic()-turn.body_starts[i])/max(.1,info["seconds"]))
                turn.mark("motion_ready",part=i)
                if turn.user_interrupted:
                    return
                first_frame=0 if i==0 else turn.frames
                if explicit and not direct_tokens and not continuous:
                    if action is None:action=action_future.result()
                    left=action[first_frame:]
                    if final and len(left)>len(tokens):
                        tokens=left.copy()
                    else:
                        n=min(len(left),len(tokens))
                        tokens[:n]=left[:n]
                public=turn.folder/str(len(turn.parts))
                if i==0 and prefix_sent.is_set():
                    public.mkdir(exist_ok=True)
                    face=json.loads((folder/"face.json").read_text())
                    info=slice_take(folder,public,text,(emitted_frames/50,info["seconds"],face))
                    info["cached"]=False
                    (public/"voice.json").write_text(json.dumps(info))
                    tokens=tokens[emitted_frames:]
                else:
                    folder.rename(public)
                if not continuous:
                    np.save(public/"sonic-tokens.npy",tokens)
                speech=None
                if info.get("display_voice"):
                    with turn.cv:
                        turn.segmented=True
                    speech=np.asarray(info["activity"],dtype=bool)
                turn.add(len(turn.parts),text,info,tokens,motion_part=track,speech=speech)
                if i==0 and not turn.starts:app.update("ready for iPad")
        if errors:
            raise errors[0]
        if turn.user_interrupted:
            return
        if block_state:
            turn.attach_settling(block_state.settle())
            turn.speech_state=block_state.snapshot()
            if direct_tokens:
                turn.motion_report=dict(plan_generated=block_state.plan is not None,
                    guided_stages=[dict(family=e["family"],speech_block=e["block"])
                                   for e in getattr(block_state,"onsets",())]) if hasattr(block_state,"plan") else {}
        if not any(part["display_voice"] for part in turn.parts):
            combine(turn)
        with turn.cv:
            turn.complete=True
            turn.mark("assets_complete")
            turn.cv.notify_all()
    finally:
        if errors or not turn.complete:
            turn.cancel.set()
        if prepared is not None:
            prepared.close()
        for th in threads:
            th.join(1)
        if block_pool:block_pool.shutdown(wait=True,cancel_futures=True)


def combine(turn):
    """Keep complete-turn assets available to previous displays and offline evaluation."""
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    paths=[turn.folder/str(i) for i in range(len(turn.parts))]
    rate=sf.info(paths[0]/"voice.wav").samplerate
    weights=[]
    cuts=[]
    starts=[]
    elapsed=0.
    with sf.SoundFile(turn.folder/"voice.wav",mode="w",samplerate=rate,channels=1,subtype="PCM_16") as out:
        for path in paths:
            a,sr=sf.read(path/"voice.wav",dtype="float64")
            if sr!=rate:
                g=gcd(sr,rate)
                a=resample_poly(a,rate//g,sr//g)
            out.write(a)
            face=json.loads((path/"face.json").read_text())
            times=elapsed+np.arange(len(face["weights"]))/face["fps"]
            end=elapsed+len(a)/rate
            cuts.append([turn.parts[len(cuts)]["text"],elapsed,end])
            keep=times<end
            starts.extend(times[keep])
            weights.extend(np.asarray(face["weights"])[keep])
            elapsed=end
    t=np.arange(1+int(np.ceil(elapsed*25)))/25
    merged=np.array([np.interp(t,starts,col) for col in np.asarray(weights).T]).T
    (turn.folder/"face.json").write_text(json.dumps(dict(fps=25,seconds=elapsed,weights=np.round(merged,5).tolist(),phrase_cuts=cuts,source_sha256=digest(turn.folder/"voice.wav")),separators=(",",":")))
    info=json.loads((paths[0]/"voice.json").read_text())
    meta={k:info[k] for k in ("reference_sha256","voice_label","synthetic","checkpoint_sha256","config_sha256","color_filter_sha256") if k in info}
    backends=[json.loads((p/"voice.json").read_text())["backend"] for p in paths]
    meta.update(backend="streamed phrases",phrase_backends=backends, spoken_text=" ".join(p["text"] for p in turn.parts if p["text"]),
                seconds=elapsed, output_sha256=digest(turn.folder/"voice.wav"),parts=len(paths))
    (turn.folder/"voice.json").write_text(json.dumps(meta))
    turn.full=np.concatenate([p["tokens"] for p in turn.parts])
    if turn.speech_playback:
        turn.full_speech = wav_mask(turn.folder/"voice.wav")
        turn.full_seconds = elapsed
    if not getattr(turn,"continuous",False):
        np.save(turn.folder/"sonic-tokens.npy",turn.full)

