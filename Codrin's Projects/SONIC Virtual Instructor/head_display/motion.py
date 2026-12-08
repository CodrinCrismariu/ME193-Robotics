"""Generate learned SONIC actions. Only time-indexed FSQ references leave the Uno Q."""
import json
import math
import os
from pathlib import Path
import struct
import threading
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from motion.speech_features import Meaning, RATE, acoustic, estimate_words, waveform


def control_rate(sample):
    coarse = np.arange(len(sample)) * 4
    ticks = np.arange(len(sample) * 4)
    z = np.stack([np.interp(ticks, coarse, channel) for channel in sample.T], axis=-1)
    return (np.clip(np.rint(16*z), -16, 15) / 16).astype("<f4")


def noise_level(t):
    a = np.float32((t + .008) / 1.008 * math.pi / 2)
    return np.cos(a), np.sin(a)


class Motion:
    def __init__(self, root, steps=8):
        self.steps=steps
        root = Path(root)
        folder = root / "assets/edge-motion"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning","0")
        opts.inter_op_num_threads = 1
        self.sessions = {k:ort.InferenceSession(str(folder/(k+".onnx")), opts, providers=["CPUExecutionProvider"])
                         for k in ("speech-cond","speech-velocity","action-cond","action-denoise")}
        with np.load(folder/"scales.npz") as f:
            self.sm, self.ss, self.am, self.ac, self.knots = (f[k] for k in ("sm","ss","am","ac","knots"))
        self.meaning = Meaning(threads=1)
        self.tokens = Tokenizer.from_file(str(root / "data/tokenizer.json"))
        self.block_policy=None
        selection=os.environ.get("INSTRUCTOR_ACTION_HEAD","default")
        if selection in ("default","diffusion"):
            chosen=folder/"fullbody" if (folder/"fullbody"/"block-cond.onnx").is_file() else folder
            if selection=="diffusion" and chosen==folder:
                raise FileNotFoundError("The full-body diffusion export is missing")
            if (chosen/"block-cond.onnx").is_file():
                from head_display.block_runtime import BlockPolicy
                self.block_policy=BlockPolicy(chosen)
        elif selection=="tokens":
            from head_display.token_runtime import TokenPolicy
            self.block_policy=TokenPolicy(folder/os.environ.get("INSTRUCTOR_TOKEN_BUNDLE","tokens"))
        elif selection=="previous":
            from head_display.block_runtime import BlockPolicy
            self.block_policy=BlockPolicy(folder)
        elif selection=="gru":
            from head_display.native_action import NativeActionPolicy
            self.block_policy=NativeActionPolicy(folder/"fullbody")
        else:
            raise ValueError("Unknown speech action head "+selection)

    def run(self, stage, **feed):
        return self.sessions[stage].run(None, feed)[0]

    def speech(self, text, wav, rng):
        x = waveform(wav)
        seconds = len(x) / 16000
        clock = np.arange(max(2,math.ceil(seconds*RATE))) / RATE
        words = estimate_words(text, seconds)
        features = np.column_stack((self.meaning.frames(words,clock),acoustic(x,clock,words))).astype("f4")
        cond = self.run("speech-cond",features=features[None])
        cond = np.concatenate([cond,np.zeros_like(cond)])
        white = rng.standard_normal((1,len(clock)+4,81), dtype=np.float32)
        kernel = (.15,.40,.69,.50,.24)
        seq = sum(k*white[:,i:i+len(clock)] for i,k in enumerate(kernel)) / np.float32(np.linalg.norm(kernel))
        schedule = np.linspace(.998,.002,self.steps+1,dtype=np.float32)
        for t,u in zip(schedule[:-1],schedule[1:]):
            c,s = noise_level(t)
            cn,sn = noise_level(u)
            v,null = self.run("speech-velocity",x=np.concatenate([seq,seq]),t=np.full(2,t,"f4"),condition=cond)
            v = null + 1.7*(v-null)
            seq = cn*(c*seq-s*v) + sn*(s*seq+c*v)
        return control_rate(np.clip((seq*self.ss+self.sm)[0,:,:64],-1,15/16))[:max(1, round(seconds*50))]

    def action(self, caption, rng):
        ids = self.tokens.encode(caption.strip().casefold()).ids
        cond = self.run("action-cond",ids=np.asarray([ids],"i8"))
        x = rng.standard_normal((1,int(self.knots),64),dtype=np.float32)
        ts = np.linspace(.998,.006,19,dtype=np.float32)
        for i,t in enumerate(ts):
            clean = self.run("action-denoise",x=x,t=np.array([t],"f4"),condition=cond)
            if i+1 < len(ts):
                c,s=noise_level(t)
                cn,sn=noise_level(ts[i+1])
                x=cn*clean + sn*(x-c*clean)/max(s,.001)
        return control_rate(np.clip((clean*self.ac+self.am)[0],-1,15/16))

    def generate(self, plan, wave, seed=None):
        rng = np.random.default_rng(seed)
        if plan["motion"] == "gesture along with the spoken explanation":
            return self.speech(plan["reply"],wave,rng)
        action = self.action(plan["motion"],rng)
        # Keep the complete intentional movement; continue with the speech model for a longer reply.
        speech = self.speech(plan["reply"],wave,rng)
        if len(speech) <= len(action):
            return action
        return np.concatenate((action,speech[len(action):]))


def v4_packet(token, frame, telemetry=None):
    a = np.ascontiguousarray(token, dtype="<f4")
    if a.shape != (64,) or not np.isfinite(a).all() or np.any(a < -1) or np.any(a > 15/16):
        raise ValueError("Invalid 64-dimensional SONIC token")
    fields = [{"name":"token_state","dtype":"f32","shape":[64]},
              {"name":"frame_index","dtype":"i32","shape":[1]}]
    header = json.dumps({"v":4,"endian":"le","count":1,"fields":fields,**(telemetry or {})},separators=(",",":")).encode()
    return b"pose" + header.ljust(1280,b"\0") + a.tobytes() + struct.pack("<i",frame)


class Publisher:
    """Publish a continuous wire clock, with per-turn source indices in telemetry."""

    speech_playback = True

    def __init__(self, endpoint, bundle=None):
        from queue import Queue, SimpleQueue
        from head_display.listening_control import ListeningControl

        self.jobs = Queue(4)
        self.playback_updates = SimpleQueue()
        self.available = threading.Event()
        self.closed = threading.Event()
        self.error = None
        self.listening = ListeningControl(bundle if bundle is not None else Path(__file__).parent)
        self.worker = threading.Thread(target=self._serve, args=(endpoint,), daemon=True)
        self.worker.start()
        if not self.available.wait(5) or self.error:
            self.close()
            raise RuntimeError("Could not bind the local SONIC publisher") from self.error

    def start(self, data, start=None, offset=0, cancelled=None, turn=None, *,
              speech_activity=None, audio_seconds=None, browser_clock=False):
        from head_display.speech_activity import PlaybackWindow

        if self.closed.is_set():
            raise RuntimeError("The SONIC publisher is closed")
        at = time.monotonic()+.06 if start is None else start
        window = None
        if speech_activity is not None and len(speech_activity):
            seconds = len(speech_activity)/50 if audio_seconds is None else audio_seconds
            window = PlaybackWindow(speech_activity, at, seconds)
        finished = threading.Event()
        self.jobs.put_nowait((data, at, offset, finished, cancelled or threading.Event(),
                             turn, speech_activity is None, window, browser_clock))
        return finished

    def set_playback(self, turn, part, window):
        self.playback_updates.put((turn, part, window))

    def clear_playback(self, turn):
        self.set_playback(turn, None, None)

    def close(self):
        self.closed.set()
        self.worker.join(2)

    def _serve(self, endpoint):
        from collections import deque
        from queue import Empty
        import zlib
        import zmq
        from head_display.speech_activity import PlaybackActivity

        with zmq.Context() as ctx, ctx.socket(zmq.PUB) as pub:
            pub.setsockopt(zmq.SNDHWM, 1)
            try:
                pub.bind(endpoint)
            except zmq.ZMQError as exc:
                self.error = exc
                self.available.set()
                return
            self.available.set()
            activity = PlaybackActivity()
            backlog = deque()
            previous_job = None
            last_index = -1
            clock_turn,clock_frame = None,-1
            tick = 0
            deadline = time.monotonic()
            while not self.closed.wait(max(0, deadline-time.monotonic())):
                now = time.monotonic()
                deadline += .02
                if deadline <= now:
                    deadline = now + .02
                while True:
                    try:
                        job = self.jobs.get_nowait()
                    except Empty:
                        break
                    backlog.append(job)
                    if job[7] is not None:
                        activity.update(job[5], job[2], job[7])
                    if job[8]:
                        activity.remember(job[5],job[2],job[0],job[4])
                while True:
                    try:
                        turn, part, window = self.playback_updates.get_nowait()
                    except Empty:
                        break
                    if part is None:
                        activity.clear(turn)
                    else:
                        activity.update(turn, part, window)
                for _ in range(len(backlog)):
                    job = backlog.popleft()
                    data, at, offset, finished, cancelled, turn, _, _, _ = job
                    if cancelled.is_set():
                        if turn is None:
                            activity.update(turn, offset, None)
                        else:
                            activity.clear(turn)
                        finished.set()
                    elif now >= at+len(data)/50:
                        finished.set()
                    else:
                        backlog.append(job)
                speaking = activity.speaking(now)
                turn, frame, candidate = None, -1, self.listening.rest
                independent = False
                job = backlog[0] if backlog and now >= backlog[0][1] else None
                heard = activity.playhead(now)
                if heard is not None:
                    turn,offset,data,index = heard
                    candidate = data[index]
                    if turn != clock_turn:
                        clock_turn,clock_frame = turn,-1
                    if offset+index>clock_frame:
                        clock_frame = frame = offset+index
                elif job is not None and not job[8]:
                    data, at, offset, _, _, turn, independent, _, _ = job
                    index = min(len(data)-1, int((now-at)*50))
                    if job is not previous_job:
                        last_index = -1
                        if independent:
                            # Independent motions are exempt from the speech re-entry ramp.
                            self.listening.reset()
                    candidate = data[index]
                    if index > last_index:
                        frame = offset + index
                        last_index = index
                    else:
                        turn = None
                previous_job = job
                output = self.listening.apply(candidate, speaking or independent)
                pub.send(v4_packet(output, tick, dict(instructor_turn=turn,instructor_frame=frame,
                    speaking=speaking,state_seq=-1,source_clock="browser" if heard is not None else "publisher",
                    source_crc=zlib.crc32(candidate.astype("<f4").tobytes()))))
                tick += 1
            for job in backlog:
                job[3].set()
            while True:
                try:
                    self.jobs.get_nowait()[3].set()
                except Empty:
                    break
