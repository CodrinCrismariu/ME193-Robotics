"""Decode motion on the Uno using the latest G1 joint and IMU measurement at playback."""
from collections import deque
import json
from pathlib import Path
from queue import Empty, Queue, SimpleQueue
import socket
import struct
import threading
import time
import zlib

import numpy as np
import onnxruntime as ort

from head_display.motion import v4_packet
from head_display.speech_activity import PlaybackActivity, PlaybackWindow

REPORT=struct.Struct("<4s8sI64f")


class FeedbackPublisher:
    speech_playback = True

    def __init__(self, endpoint, bundle, feedback_port, trajectory=None):
        from head_display.listening_control import ListeningControl

        self.queue=Queue(8)
        self.playback_updates = SimpleQueue()
        self.trajectory_updates = SimpleQueue()
        self.available=threading.Event()
        self.error=None
        folder=Path(bundle)
        opt=ort.SessionOptions();opt.intra_op_num_threads=opt.inter_op_num_threads=1
        opt.add_session_config_entry("session.intra_op.allow_spinning","0")
        self.listening = ListeningControl(folder)
        self.trajectory = None
        if trajectory is not None:
            from head_display.trajectory import TrajectoryPolicy
            path,encoder = trajectory
            opt.intra_op_num_threads = 2
            native = ort.InferenceSession(str(encoder),opt,providers=["CPUExecutionProvider"])
            self.trajectory = TrajectoryPolicy(path).start(native)
            self.quiet = self.listening.proposal[0]
        else:
            self.net=ort.InferenceSession(str(folder/"state-decoder.onnx"),opt,providers=["CPUExecutionProvider"])
            self.quiet=np.load(folder/"listening.npy",allow_pickle=False).astype("f4")
        threading.Thread(target=self._serve,args=(endpoint,feedback_port),daemon=True).start()
        if not self.available.wait(5) or self.error:raise RuntimeError("Could not open the feedback publisher") from self.error

    def start(self,data,start=None,offset=0,cancelled=None,turn=None,*,speech_activity=None,audio_seconds=None,browser_clock=False):
        finished=threading.Event()
        at = start if start is not None else time.monotonic()+.06
        self.queue.put_nowait((data,at,offset,finished,cancelled or threading.Event(),turn,speech_activity is None,browser_clock))
        if speech_activity is not None and len(speech_activity):
            duration = len(speech_activity)/50 if audio_seconds is None else audio_seconds
            self.set_playback(turn, offset, PlaybackWindow(speech_activity, at, duration))
        return finished

    def set_playback(self, turn, part, window):
        self.playback_updates.put((turn, part, window))

    def clear_playback(self, turn):
        self.set_playback(turn, None, None)

    def set_trajectory(self, turn, part, track):
        self.trajectory_updates.put((turn,part,track))

    def _serve(self,endpoint,port):
        import zmq
        if self.trajectory:
            from head_display.trajectory_playback import TrajectoryPlayback
        with zmq.Context() as ctx,ctx.socket(zmq.PUB) as pub,socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as feedback:
            try:
                pub.setsockopt(zmq.SNDHWM,2);pub.bind(endpoint)
                feedback.bind(("",port));feedback.setblocking(False)
            except OSError as exc:
                self.error=exc;self.available.set();return
            except zmq.ZMQError as exc:
                self.error=exc;self.available.set();return
            self.available.set()
            body=None;stamp=-float("inf");source=None;sequence=-1
            previous=np.zeros(64,"f4");velocity=previous.copy();available=False
            backlog=deque();cached=[];expected=None;last_frame=None;last_slot=None;tick=0
            activity = PlaybackActivity()
            continuous = TrajectoryPlayback() if self.trajectory else None
            clock_turn, clock_frame = None,-1
            cached_speaking = None
            had_fresh_body = False
            deadline=time.monotonic()
            while True:
                delay=deadline-time.monotonic()
                if delay>0:time.sleep(delay)
                now=time.monotonic()
                deadline+=.02
                if deadline<=now:deadline=now+.02
                while True:
                    try:buf,_=feedback.recvfrom(512)
                    except BlockingIOError:break
                    if len(buf)!=REPORT.size:continue
                    magic,session,index,*values=REPORT.unpack(buf)
                    if magic!=b"SG1P" or (session==source and index<=sequence):continue
                    observed=np.asarray(values,"f4")
                    if not np.isfinite(observed).all():continue
                    if session!=source:
                        # New controller connection starts from its measured state.
                        cached=[];expected=None;available=False;velocity.fill(0)
                        self.listening.reset()
                        if self.trajectory:
                            self.trajectory = self.trajectory.policy.start(self.trajectory.encoder)
                    body,stamp,source,sequence=observed,now,session,index
                while True:
                    try:job=self.queue.get_nowait()
                    except Empty:break
                    backlog.append(job)
                    if job[7]:activity.remember(job[5],job[2],job[0],job[4])
                while True:
                    try:play_turn,part,window=self.playback_updates.get_nowait()
                    except Empty:break
                    if part is None:activity.clear(play_turn)
                    else:activity.update(play_turn,part,window)
                if continuous:
                    while True:
                        try:action_turn,part,track=self.trajectory_updates.get_nowait()
                        except Empty:break
                        if part is None:continuous.finish(action_turn,tick)
                        else:continuous.add(action_turn,part,track)
                while backlog:
                    data,at,offset,done,cancelled,turn,_,_=backlog[0]
                    if not cancelled.is_set() and now<at+len(data)/50:break
                    if cancelled.is_set():activity.clear(turn)
                    done.set();backlog.popleft()
                booked=bool(backlog and now>=backlog[0][1] and not backlog[0][7])
                fresh=body is not None and now-stamp<.25
                speaking = activity.speaking(now)
                heard = activity.playhead(now)
                active = heard is not None or booked
                moving = speaking or (booked and backlog[0][6])
                if active:
                    if heard is not None:
                        turn,offset,data,i = heard
                    else:
                        data,at,offset,done,cancelled,turn,_,_=backlog[0]
                        i=min(len(data)-1,max(0,int((now-at)*50)))
                    slot=(turn,offset)
                    # Keep frame order through scheduler jitter. Catch up against the audio
                    # clock if an actual deadline was missed by more than one control tick.
                    if heard is None and slot==last_slot and last_frame is not None:
                        following=last_frame[1]-offset+1
                        if abs(i-following)<=1:i=following
                    if i>=len(data):continue
                    frame=offset+i
                    if heard is None and last_frame==(turn,frame):continue
                    last_slot=slot
                    goal=data[i:min(len(data),i+4)]
                    if len(goal)<4:goal=np.concatenate((goal,np.repeat(goal[-1:],4-len(goal),axis=0)))
                    original=data[i]
                    index=(turn,frame)
                else:
                    turn=None;frame=-1;goal=self.quiet;original=self.quiet[0];index=(None,tick)
                if continuous:
                    if fresh and not had_fresh_body and self.trajectory.pending is not None:
                        self.trajectory = self.trajectory.policy.start(self.trajectory.encoder)
                    had_fresh_body = fresh
                    args = continuous.inputs(turn,frame,tick)
                    output = (self.trajectory.step(body,*args,progress=continuous.progress) if args is not None and fresh
                              else self.listening.rest)
                    cached=[];expected=None
                elif fresh and moving:
                    if expected!=index or not len(cached) or cached_speaking != moving:
                        result=self.net.run(["frames"],dict(body=body[None],previous=previous[None],velocity=velocity[None],
                            proposal=goal[None].astype("f4"),quiet=np.zeros((1,1),"f4"),
                            available=np.array([[available]],"f4")))[0][0]
                        cached=list(np.clip(np.rint(result*16),-16,15).astype("f4")/16)
                        cached_speaking = moving
                    output=cached.pop(0);expected=(turn,frame+1) if active else (None,tick+1)
                else:
                    output=original;cached=[];expected=None
                if not continuous:
                    output = self.listening.apply(output, moving, body if fresh else None)
                source_frame = frame
                if heard is not None:
                    if turn != clock_turn:clock_turn,clock_frame = turn,-1
                    if frame>clock_frame:clock_frame=frame
                    else:source_frame=-1
                extra=dict(instructor_turn=turn,instructor_frame=source_frame,speaking=speaking,
                           source_clock="browser" if heard is not None else "publisher",
                           source_crc=zlib.crc32(original.astype("<f4").tobytes()),state_seq=sequence if fresh else -1)
                if fresh:extra["state_age_ms"]=round(1000*(now-stamp),1)
                pub.send(v4_packet(output,tick,extra))
                velocity=output-previous if available else np.zeros(64,"f4");previous=output.copy();available=True
                last_frame=(turn,frame) if active else None
                tick+=1


def _feedback_worker(link,endpoint,bundle,port,trajectory=None):
    """Isolate the 50 Hz deadline from the web server and Python speech alignment."""
    active={}
    try:
        publisher=FeedbackPublisher(endpoint,bundle,port,trajectory)
        link.send(("ready",None))
        while True:
            if link.poll(.005):
                kind,payload=link.recv()
                if kind=="close":break
                if kind=="start":
                    ident,data,when,offset,turn,speech_activity,audio_seconds,browser_clock=payload
                    cancelled=threading.Event()
                    active[ident]=(publisher.start(data,when,offset,cancelled,turn,speech_activity=speech_activity,
                                                    audio_seconds=audio_seconds,browser_clock=browser_clock),cancelled)
                elif kind=="playback":publisher.set_playback(*payload)
                elif kind=="trajectory":publisher.set_trajectory(*payload)
                elif kind=="cancel" and payload in active:active[payload][1].set()
            for ident,(done,cancelled) in list(active.items()):
                if done.is_set():
                    link.send(("done",ident));del active[ident]
    except (EOFError,BrokenPipeError):
        pass
    except Exception as exc:
        link.send(("error",repr(exc)))
    finally:
        link.close()


class IsolatedFeedbackPublisher:
    speech_playback = True

    def __init__(self,endpoint,bundle,port,trajectory=None):
        import atexit
        import multiprocessing
        ctx=multiprocessing.get_context("spawn")
        self.link,child=ctx.Pipe()
        self.process=ctx.Process(target=_feedback_worker,args=(child,endpoint,bundle,port,trajectory),daemon=True)
        self.process.start();child.close()
        if not self.link.poll(15):
            self.process.terminate();self.process.join(3)
            raise RuntimeError("Timed out starting the SONIC feedback worker")
        status,message=self.link.recv()
        if status!="ready":raise RuntimeError(message)
        self.lock=threading.Lock();self.pending={};self.next_id=0
        self.closed=threading.Event();self.error=None
        threading.Thread(target=self._receive,daemon=True).start()
        atexit.register(self.close)

    def start(self,data,start=None,offset=0,cancelled=None,turn=None,*,speech_activity=None,audio_seconds=None,browser_clock=False):
        finished=threading.Event()
        with self.lock:
            if self.error or self.closed.is_set():raise RuntimeError(self.error or "The SONIC publisher is closed")
            self.next_id+=1;ident=self.next_id
            self.pending[ident]=(finished,cancelled,False)
            try:self.link.send(("start",(ident,data,start,offset,turn,speech_activity,audio_seconds,browser_clock)))
            except (BrokenPipeError,OSError):
                del self.pending[ident];raise
        return finished

    def set_playback(self, turn, part, window):
        self._send_update("playback",(turn,part,window))

    def set_trajectory(self, turn, part, track):
        self._send_update("trajectory",(turn,part,track))

    def _send_update(self, kind, payload):
        with self.lock:
            if not self.error and not self.closed.is_set():
                try:self.link.send((kind,payload))
                except (BrokenPipeError,OSError) as exc:self.error=str(exc)

    def clear_playback(self, turn):
        self.set_playback(turn, None, None)

    def _receive(self):
        try:
            while not self.closed.is_set():
                if self.link.poll(.015):
                    status,value=self.link.recv()
                    if status=="error":raise RuntimeError(value)
                    with self.lock:
                        item=self.pending.pop(value,None)
                        if item:item[0].set()
                with self.lock:
                    for ident,(done,cancelled,sent) in list(self.pending.items()):
                        if not sent and cancelled is not None and cancelled.is_set():
                            self.link.send(("cancel",ident));self.pending[ident]=(done,cancelled,True)
        except (EOFError,OSError,RuntimeError) as exc:
            self.error=str(exc) or "The SONIC feedback worker exited"

    def close(self):
        if self.closed.is_set():return
        self.closed.set()
        with self.lock:
            try:self.link.send(("close",None))
            except (BrokenPipeError,OSError):pass
        self.process.join(2)
        if self.process.is_alive():
            self.process.terminate();self.process.join(2)
        self.link.close()
