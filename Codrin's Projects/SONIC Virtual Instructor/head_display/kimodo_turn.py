"""Buffered baseline for the existing instructor voice and a remote Kimodo generator."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from queue import Empty,Full,Queue
import re
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
import soundfile as sf

from head_display.articulation import timeline
from head_display.speech_activity import cue_time
from head_display.streaming import Turn
from head_display.tutor_tools import spoken_request
from head_display.voice import make_voice,synthesize_with_words
from head_display.mqtt_service import envelope,matrix_text


class Bridge:
    speech_playback = True

    def __init__(self,url,*,segments=False):
        self.url = url.rstrip("/")
        self.turn = None
        self.offset = 0.
        self.duration = 0.
        self.armed = False
        self.error = None
        self.speech = False
        self.cospeech_available = None
        self.segments = segments
        self.streaming = False
        self.speech_worker = ThreadPoolExecutor(max_workers=1,thread_name_prefix="echo-motion") if segments else None

    def request(self,path,body=None,timeout=6):
        data=None if body is None else json.dumps(body).encode()
        req=Request(self.url+path,data=data,headers={"Content-Type":"application/json"})
        try:
            with urlopen(req,timeout=timeout) as reply:
                return json.load(reply)
        except HTTPError as exc:
            report=json.loads(exc.read())
            raise ValueError(report.get("error","Motion bridge rejected the request")) from exc

    def prepare(self,turn,command):
        description=visible_movement(command["description"])
        segments=[visible_movement(part) for part in command.get("segments",()) if not NARRATION_CAPTION.search(part)]
        if not segments:
            ordered=re.split(r"\s*,?\s*\b(?:(?:and\s+)?then|and finally)\b\s+",description,flags=re.I)
            if 1<len(ordered)<=4 and all(ordered):
                segments=ordered
        return self.request("/prepare",dict(turn=turn,description=description,segments=segments),timeout=190)

    def synthesize_voice(self,turn,index,text,opening,*,motion_features=False,word_encoder=None):
        payload=dict(turn=turn,index=index,text=text,opening=opening)
        if motion_features:
            payload["motion_features"]=True
        if word_encoder is not None:
            payload["word_encoder"]=word_encoder
        return self.request("/voice",payload,timeout=3)

    def fetch_narration(self,turn,text,folder,cue):
        info=self.request("/voice",dict(turn=turn,index=0,text=text,opening=True,word_times=bool(cue)),timeout=45)
        if info.get("spoken_text")!=text:
            raise ValueError("Display narration does not match the reply")
        prefix=f"{self.url}/turn/{turn}/0"
        with urlopen(prefix+"/voice.wav",timeout=5) as source:
            audio=source.read(16_000_001)
        if len(audio)>16_000_000 or hashlib.sha256(audio).hexdigest()!=info.get("output_sha256"):
            raise ValueError("Display narration audio does not match its receipt")
        with urlopen(prefix+"/face.json",timeout=5) as source:
            face=json.load(source)
        if face.get("source_sha256")!=info["output_sha256"]:
            raise ValueError("Display narration face does not match its audio")
        words=info.pop("word_times",[])
        info.pop("activity",None)
        info.update(backend=info["engine"],location="display")
        (folder/"voice.wav").write_bytes(audio)
        (folder/"voice.json").write_text(json.dumps(info),encoding="utf-8")
        (folder/"face.json").write_text(json.dumps(face),encoding="utf-8")
        return info,words

    def supports_cospeech(self):
        if self.cospeech_available is None:
            self.cospeech_available=self.request("/health").get("cospeech",False)
        return self.cospeech_available

    def prepare_speech(self,turn,pcm,words,reply=None,part=None,*,voice_clip=None):
        if not self.supports_cospeech():
            return dict(ready=False)
        body=dict(turn=turn,words=words,reply=reply)
        if voice_clip is None:
            body["pcm"]=base64.b64encode(pcm.read_bytes()).decode("ascii")
        else:
            body["voice_clip"]=voice_clip
        if part is not None:
            body["part"]=part
        return self.request("/speech",body,timeout=75)

    def configure(self,turn,offset,duration,speech=False,streaming=False):
        self.turn,self.offset,self.duration=turn,offset,duration
        self.speech=bool(speech)
        self.streaming=bool(streaming)
        self.armed=False
        self.error=None

    def start(self,data,start=None,offset=0.,cancelled=None,turn=None,*,speech_activity=None,audio_seconds=None,browser_clock=False):
        ready=threading.Event()
        if turn is not None and self.turn==turn and not self.armed:
            start=time.monotonic() if start is None else start
            try:
                args=dict(turn=turn,start_offset=self.offset,delay=max(0.,start-time.monotonic()))
                if self.speech:
                    args["speech"]=True
                if self.streaming:
                    args["streaming"]=True
                self.armed=self.request("/arm",args,timeout=.35 if self.streaming else 6)["armed"]
            except (ValueError,OSError) as exc:
                self.error=str(exc)
        if turn==self.turn and self.armed and not browser_clock:
            try:
                delay=max(0.,(start or time.monotonic())-time.monotonic())
                audio=dict(turn=turn,playing=True,delay=delay,offset=0.,seconds=audio_seconds or self.duration)
                if self.streaming:
                    audio["part"]=offset
                self.request("/audio",audio,timeout=.35 if self.streaming else 6)

            except (ValueError,OSError) as exc:
                self.error=str(exc)
        ready.set()
        return ready

    def set_playback(self,turn,part,window):
        if not self.armed or turn!=self.turn:
            return
        data=dict(turn=turn,playing=window is not None)
        if self.speech:
            data["heartbeat"]=True
        if self.streaming:
            data["part"]=part
        if window is not None:
            now=time.monotonic()
            data.update(offset=window.offset+max(0.,now-window.start),
                        delay=max(0.,window.start-now))
            if self.duration:
                data["seconds"]=self.duration
        try:
            self.request("/audio",data,timeout=.35 if self.streaming else 2)
        except (ValueError,OSError) as exc:
            self.error=str(exc)

    def clear_playback(self,turn):
        try:
            self.finish(turn)
        except (ValueError,OSError) as exc:
            self.error=str(exc)

    def finish(self,turn):
        if turn==self.turn and (self.armed or self.streaming):
            self.request("/finish",dict(turn=turn),timeout=.5 if self.streaming else 6)

    def cancel(self,turn):
        if turn==self.turn and (self.armed or self.streaming):
            self.request("/cancel",dict(turn=turn),timeout=.5 if self.streaming else 6)

    def move_without_speech(self,turn):
        if not self.request("/arm",dict(turn=turn,silent=True))["armed"]:
            raise RuntimeError("Generated motion was not armed")

    def wait(self,turn,timeout=25):
        limit=time.monotonic()+timeout
        while time.monotonic()<limit:
            status=self.request("/status/"+turn)
            if status["complete"]:
                return status["actual"]
            time.sleep(.15)
        raise TimeoutError("SONIC simulation did not confirm motion completion")


NARRATED_REQUEST=re.compile(
    r"\b(?:while|as)\s+(?:you\s+)?(?:explain\w*|describ\w*|teach\w*|say\w*)\b",re.I)
NARRATION_CAPTION=re.compile(r"^\s*(?:explain|describe|teach|say|discuss)\b",re.I)
SPOKEN_REQUEST=re.compile(r"\b(?:explain\w*|describ\w*|teach\w*|discuss\w*|narrat\w*|talk\w*|"
                         r"say\w*|speak\w*|tell (?:me|us|the class)|read aloud)\b",re.I)

STATIONARY_REQUEST=re.compile(
    r"\b(?:without (?:moving|gesturing|demonstrating)|(?:don't|do not|never) "
    r"(?:move|gesture|bow|wave|demonstrate)|(?:keep|stay) still|remain stationary"
    r"|keep (?:the robot|your body) still)\b",re.I)
HOLD_STILL=re.compile(
    r"^\s*(?:hold (?:your )?position(?: without moving)?|(?:stay|stand|keep|remain) still|remain stationary)[.!]?\s*$",re.I)


def combine_cue_modifier(calls,prompt):
    """Attach a narration-only modifier to its single physical move."""
    from head_display.tutor_tools import ToolCall

    if len(calls)!=2 or not NARRATED_REQUEST.search(prompt) or any(c.name!="move" for c in calls):
        return calls
    body,modifier=(c.arguments for c in calls)
    if (body.get("cue") or not modifier.get("cue") or modifier.get("segments") or
            not NARRATION_CAPTION.search(modifier["description"])):
        return calls
    return (ToolCall("move",dict(body,cue=modifier["cue"],speak=True)),)


def separate_spoken_step(calls,prompt):
    """Preserve a literal final line as a step after the movement."""
    from head_display.tutor_tools import ToolCall

    if len(calls)!=1 or calls[0].name!="move" or NARRATED_REQUEST.search(prompt):
        return calls
    requested=re.search(r"\bthen\s+(?:say|speak)\b([\s,:]+)(.+)$",prompt,re.I)
    if not requested:
        return calls
    args=calls[0].arguments
    steps=args.get("segments",())
    proposed=re.fullmatch(r"\s*(?:say|speak)\b[\s,:]*(.+)",steps[-1],re.I) if len(steps)>1 else None
    if proposed:
        if re.findall(r"\w+",requested[2].casefold())!=re.findall(r"\w+",proposed[1].casefold()):
            return calls
        rich_motion=dict(description=steps[0])
        if len(steps)>2:
            rich_motion["segments"]=steps[:-1]
        spoken=proposed[1]
    elif any(mark in requested[1] for mark in ",:"):
        rich_motion={key:args[key] for key in ("description","segments") if key in args}
        spoken=requested[2]
    else:
        return calls
    text=spoken.strip().strip("'\"\u2018\u2019\u201c\u201d")
    if not 1<=len(text)<=200 or not text.isprintable():
        return calls
    return ToolCall("move",rich_motion),ToolCall("speak",dict(text=text))


def dictated_narration(prompt):
    """Extract a line the user explicitly asks the professor to say verbatim."""
    quoted=re.search(
        r"\b(?:say|speak)\s+(?:only|exactly)\s+(?:the (?:words|phrase)\s+)?"
        r"""\s*(?:"([^"]+)"|'([^']+)'|\u201c([^\u201d]+)\u201d)""",prompt,re.I)
    if quoted:
        phrase=next(value.strip() for value in quoted.groups() if value)
        if 0<len(phrase)<=200:
            return phrase
    return None


def requested_spoken_cue(prompt):
    cue=re.search(
        r"\bwhen (?:you|I) say (?:the )?(?:words|phrase)\s+"
        r"""(?:"([^"]+)"|'([^']+)'|([^.!?;,]{1,90}))""",prompt,re.I)
    if cue:
        phrase=next(value.strip() for value in cue.groups() if value)
        if 1<=len(phrase.split())<=12:
            return phrase
    return None


def preserve_spoken_cue(calls,prompt):
    """Carry an explicitly dictated cue through the tutor's physical move."""
    from head_display.tutor_tools import ToolCall

    if not NARRATED_REQUEST.search(prompt) or sum(call.name=="move" for call in calls)!=1:
        return calls
    phrase=requested_spoken_cue(prompt)
    if not phrase:
        return calls
    return tuple(ToolCall(call.name,dict(call.arguments,cue=phrase,speak=True)) if call.name=="move" else call
                 for call in calls)


def validate_calls(calls,prompt,job,name,broker_base=None):
    """Preflight all side effects against the request and transport envelope."""
    from head_display.service import asks_for_yaw

    if STATIONARY_REQUEST.search(prompt):
        if any(c.name=="move" for c in calls):
            raise ValueError("This request asks for a stationary explanation")
    names=[call.name for call in calls]
    display=matrix_text(prompt)
    if (display is not None and "display" not in names) or (asks_for_yaw(prompt) and "read_yaw" not in names):
        raise ValueError("The tutor omitted a requested device operation")
    explicit_reply=bool(re.search(r"\b(?:send|publish|reply|report|acknowledge|tell me)\b[^.!?]{0,120}\bMQTT\b"
                                  r"|\bMQTT\b[^.!?]{0,50}\b(?:reply|acknowledg\w*)\b",prompt,re.I))
    if (explicit_reply or job.get("ack") is not None) and "mqtt_ack" not in names:
        raise ValueError("The tutor omitted the requested MQTT acknowledgement")
    for call in calls:
        args=call.arguments
        if call.name=="display":
            expected=matrix_text(prompt)
            # Exact explicit display literals stay under application control.
            if expected is None or args["text"]!=expected:
                raise ValueError("LED matrix text did not match the explicit request")
        elif call.name=="read_yaw":
            if not asks_for_yaw(prompt):
                raise ValueError("The user did not request a measured yaw")
        elif call.name=="mqtt_ack":
            _,parsed_topic,parsed_text=envelope(prompt,name)
            topic=job.get("dest") or parsed_topic
            message=job.get("ack") or parsed_text
            if not job.get("dest") and not re.search(r"\bMQTT\b",prompt,re.I):
                raise ValueError("The request did not authorize an MQTT acknowledgement")
            if args.get("topic",topic)!=topic or (message is not None and args.get("message",message)!=message):
                raise ValueError("MQTT acknowledgement disagrees with the user's destination or text")
            if broker_base and topic in {broker_base+"/"+p for p in ("cmd","status","plan","phase","execution")}:
                raise ValueError("The MQTT acknowledgement must use a reply topic")
    return calls


def visible_movement(description):
    """Keep narration out of Kimodo's physical caption."""
    visible=re.split(r"(?:\s+\b(?:while|as|then|and(?:\s+then)?)\s+(?:you\s+)?|,\s*)"
                     r"(?:explain|describ|teach|discuss|talk|say)\w*\b",
                     description,1,flags=re.I)[0].strip(" ,;")
    if not visible:
        raise ValueError("The tutor did not describe a visible movement")
    return visible


def finalize_audio(root,folder,info,pad):
    pcm=folder/"voice.wav"
    if pad>0:
        audio,rate=sf.read(pcm,dtype="int16")
        sf.write(pcm,np.r_[np.zeros(round(pad*rate),dtype="int16"),audio],rate,subtype="PCM_16")
        info.update(seconds=sf.info(pcm).duration,output_sha256=hashlib.sha256(pcm.read_bytes()).hexdigest())
        (folder/"voice.json").write_text(json.dumps(info,indent=2))
    face=timeline(pcm,root/"calibration.npz")
    face["source_sha256"]=info["output_sha256"]
    (folder/"face.json").write_text(json.dumps(face,separators=(",",":")))


def segmented_speech(app,job,started,source,turn,stationary,*,incremental=False,on_stream=None,before_finish=None):
    """Synthesize committed text while publishing audio and its motion clock."""
    from head_display.phrases import speakable, voice_groups
    from head_display.streaming import combine

    bridge=app.kimodo
    folder=app.root/"turns"/turn
    folder.mkdir(parents=True)
    stream=Turn(turn,folder,started,bridge)
    stream.segmented=True
    stream.continuous=True
    stream.word_offsets=[]
    if on_stream is not None:
        on_stream(stream)
    early=incremental and os.environ.get("INSTRUCTOR_FAST_PHRASES")=="1"
    display_voice=False
    # The laptop demo has only the display voice; never fall back to the Uno voice files there.
    display_only=os.environ.get("INSTRUCTOR_DISPLAY_VOICE_ONLY")=="1"
    if job["voice"]=="professor" and os.environ.get("INSTRUCTOR_DISPLAY_VOICE")=="1":
        for timeout in ((.5,2.,4.) if display_only else (.5,)):
            try:
                display_voice=bridge.request("/health",timeout=timeout).get("display_voice") is True
                break
            except (OSError,ValueError):
                pass
        if display_only and not display_voice:
            raise RuntimeError("The laptop voice did not answer its health check.")
    stream.mark("planning_complete",asr_s=job.get("asr_seconds"))
    if "preview_lead_s" in job:
        stream.mark("tutor_preview_reused",lead_s=job["preview_lead_s"])
    if not stationary:
        bridge.configure(turn,0.,0.,speech=True,streaming=True)
    with app.lock:
        app.stream=stream
        app.turn=None
    futures=[]

    def motion_result(future,part):
        if future.cancelled() or stream.cancel.is_set():
            return
        try:
            result=future.result()
            if result["ready"]:
                stream.mark("cospeech_ready",part=part,generation_s=result["generation_s"])
        except (OSError,ValueError,RuntimeError) as error:
            stream.mark("cospeech_error",part=part,error=str(error))

    continuation_mode=os.environ.get("INSTRUCTOR_SENTENCE_CONTINUATIONS") if incremental else None
    voiced=Queue(maxsize=2)

    def produce():
        use_display=display_voice
        ready_seconds=[]
        voice_preparation=[]

        def wait_for_sentence():
            if continuation_mode!="adaptive" or not use_display:
                return continuation_mode=="1"
            with stream.cv:
                if not stream.starts:
                    return True
                playing=len(stream.starts)-1
                buffered_until=stream.starts[-1]+sum(ready_seconds[playing:])
            # Reserve synthesis and browser fetch time before the queued audio runs out.
            margin=max(.65,max(voice_preparation[-3:],default=0.)+.2)
            return buffered_until-time.monotonic()>margin

        def starving(words):
            # True when queued audio ends before a chunk of `words` words could be synthesized and fetched.
            if not (early and use_display):
                return False
            with stream.cv:
                if not stream.starts:
                    return False
                playing=len(stream.starts)-1
                buffered_until=stream.starts[-1]+sum(ready_seconds[playing:])
            return buffered_until-time.monotonic() < .3+.2*words

        phrases=voice_groups(speakable(source,lambda:incremental and app.tutor.limited,
                                        incremental_clauses=incremental,
                                        sentence_chunks=incremental and app.tutor.sentence_speech,
                                        keep_short_tails=early,
                                        early_adjuncts=early,
                                        wait_for_sentence=wait_for_sentence,starving=starving),slow=not incremental,
                           keep_opener=on_stream is not None)
        spoken_words=0
        for i,phrase in enumerate(phrases):
            stream.ahead(i)
            if stream.cancel.is_set():
                return
            with stream.cv:
                # Live actions anchor to a word position in the reply; record where each phrase begins.
                stream.word_offsets.append(spoken_words)
                stream.cv.notify_all()
            spoken_words+=len(phrase.split())
            if i==0:
                stream.mark("first_text",words=len(phrase.split()),
                            text_sha256=hashlib.sha256(phrase.encode()).hexdigest())
            stream.mark("voice_start",part=i)
            path=None
            if use_display:
                for attempt in range(2 if display_only else 1):
                    try:
                        requested=time.monotonic()
                        info=bridge.synthesize_voice(turn,i,phrase,early and i==0)
                        voice_preparation.append(time.monotonic()-requested)
                        break
                    except (OSError,ValueError,RuntimeError) as error:
                        stream.mark("display_voice_retry" if display_only and attempt==0 else "display_voice_fallback",
                                    part=i,error=str(error))
                        if not display_only:
                            use_display=False
                        elif attempt==1:
                            raise
            if stream.cancel.is_set():
                return
            if not use_display:
                path=folder/str(i)
                path.mkdir()
                info=app.voice_worker.submit(make_voice,app.root,phrase,path,job["voice"],fresh=True,
                                             opening=early and i==0).result()
            info["display_voice"]=use_display
            ready_seconds.append(info["seconds"])
            stream.mark("voice_ready",part=i,seconds=info["seconds"],synthesis_s=info.get("wall_s"),
                        location="display" if use_display else "uno",face_s=info.get("face_s"),
                        engine=info.get("engine"),padding_trim_s=info.get("padding_trim_s"),
                        sentence_end=bool(re.search(r'''[.!?]["'\u201d\u2019)]*$''',phrase)))
            while not stream.cancel.is_set():
                try:
                    voiced.put((i,phrase,path,info),timeout=.2)
                    break
                except Full:
                    pass
        if not stream.cancel.is_set():
            with stream.cv:
                stream.text_done=True
            stream.mark("all_audio_synthesized")

    done=False
    audio=app.models.submit(produce)
    try:
        while not stream.cancel.is_set():
            try:
                i,phrase,path,info=voiced.get(timeout=.2)
            except Empty:
                if not audio.done() or not voiced.empty():
                    continue
                audio.result()
                break
            if not stationary:
                part=stream.frames
                if path is None:
                    proposal=bridge.speech_worker.submit(bridge.prepare_speech,turn,None,[],phrase,part,voice_clip=i)
                else:
                    proposal=bridge.speech_worker.submit(bridge.prepare_speech,turn,path/"voice.wav",[],phrase,part)
                proposal.add_done_callback(lambda future,part=part:motion_result(future,part))
                futures.append(proposal)
            activity=None
            frames=max(1,int(np.ceil(info["seconds"]*50)))
            if path is None:
                activity=np.asarray(info["activity"],dtype=bool)
                if activity.ndim!=1 or abs(len(activity)-frames)>1 or not len(activity):
                    raise ValueError("Invalid display voice playback clock")
                frames=len(activity)
            else:
                finalize_audio(app.root,path,info,0.)
            stream.mark("face_ready",part=i)
            refs=np.zeros((frames,64),"f4")
            stream.add(i,phrase,info,refs,speech=activity)
            stream.mark("part_available",part=i)
        reply=" ".join(part["text"] for part in stream.parts)
        if stream.cancel.is_set():
            return False,len(stream.parts),reply
        if not stream.parts:
            raise ValueError("The tutor returned no speakable text")
        if not any(part["display_voice"] for part in stream.parts):
            combine(stream)
        with stream.cv:
            stream.complete=True
            stream.cv.notify_all()
        done=stream.wait_end() is not False
        if before_finish is not None:
            before_finish(stream,done)
        return done,len(stream.parts),reply
    finally:
        with stream.cv:
            stream.cancel.set()
            stream.cv.notify_all()
            for future in futures:
                future.cancel()
        audio.cancel()
        try:
            if not stationary:
                (bridge.finish if done else bridge.cancel)(turn)
        except (OSError,ValueError):
            pass
        stream.save()


def run(app,job,started):
    if os.environ.get("INSTRUCTOR_LIVE_TOOLS")=="1" and getattr(app.kimodo,"segments",False):
        from head_display.live_turn import run_live
        return run_live(app,job,started)
    if getattr(app.kimodo,"segments",False) and os.environ.get("INSTRUCTOR_STREAM_TUTOR","1")=="1":
        app.update("planning")
        warmup=app.tutor_warmup
        if warmup:
            if getattr(app,"require_tutor_connection",False) and not warmup.done():
                raise RuntimeError("The connection to the Uno Q tutor was interrupted.")
            warmup.result()
        prepared=job.get("prepared")
        options={"prepared":prepared} if prepared is not None else {}
        with app.tutor.ordered_stream(job["prompt"],**options) as (raw,fragments):
            if prepared is not None and prepared.used:
                job["preview_lead_s"]=round(started-prepared.started,3)
            return execute_plan(app,job,started,raw,fragments)
    app.update("planning")
    return execute_plan(app,job,started,app.tutor.ordered_plan(job["prompt"]))


def execute_plan(app,job,started,raw,fragments=None):
    from head_display.service import asks_for_yaw
    from head_display.telemetry import measured_yaw

    prompt=job["prompt"]
    bridge=app.kimodo
    result=dict(state="done",backend="full Kimodo and native SONIC",raw_tools=[
        dict(name=c.name,arguments=c.arguments) for c in raw.calls],tools=[])
    show_decision = getattr(app, "show_tutor_decisions", False)
    if show_decision:
        app.report_decision(route="tools" if raw.calls else "speech", proposed=result["raw_tools"])
    if "preview_lead_s" in job:
        result["preview_lead_s"]=job["preview_lead_s"]
    try:
        calls=separate_spoken_step(raw.calls,prompt)
        calls=preserve_spoken_cue(combine_cue_modifier(calls,prompt),prompt)
        if STATIONARY_REQUEST.search(prompt):
            # The tutor can express staying still as a move. The listening pose already fulfills it.
            calls=tuple(call for call in calls if call.name!="move" or
                        not HOLD_STILL.fullmatch(call.arguments["description"]))
        calls=validate_calls(calls,prompt,job,app.name,app.broker.base if app.broker else None)
    except ValueError as exc:
        if show_decision:
            app.report_decision(validation="rejected")
        return dict(result,state="error",error=str(exc))
    if show_decision:
        app.report_decision(validation="accepted", approved=[
            dict(name=call.name, arguments=call.arguments) for call in calls
        ])

    def record_motion(actual):
        if not actual:
            raise ValueError("SONIC did not report a measured motion outcome")
        result["actual_motion"]=actual
        errors=list(actual["unconfirmed"])
        if "spoken_cue" in result and "event_from_playback_s" in actual:
            cue=result["spoken_cue"]
            cue["observed_motion_event_s"]=actual["event_from_playback_s"]
            cue["alignment_error_ms"]=1000*(cue["observed_motion_event_s"]-cue["seconds"])
            if abs(cue["alignment_error_ms"])>350:
                errors.append("spoken-cue alignment outside 350 ms")
        if errors:
            result.update(state="error",motion_error=", ".join(errors),error=", ".join(errors))

    def speech(text=None,*,turn=None,command=None,observations=(),source=None):
        turn=turn or uuid4().hex
        requested_cue=requested_spoken_cue(prompt) if command else None
        dictated=dictated_narration(prompt) if command else None
        cue=(requested_cue or dictated or command.get("cue","")) if command else ""
        motion=app.models.submit(bridge.prepare,turn,command) if command else None
        if bridge.segments and not command:
            incremental=source is not None
            if source is None:
                if not text:
                    text="".join(app.tutor.fragments(prompt,tool_results=observations)).strip()
                source=(text,)
            app.update("synthesizing")
            played,parts,spoken=segmented_speech(app,job,started,source,turn,bool(STATIONARY_REQUEST.search(prompt)),
                                                  incremental=incremental)
            result.update(reply=text or spoken,playback="confirmed" if played else "cancelled",speech_turn=turn,parts=parts)
            if not played:
                result.update(state="cancelled",error="Playback was cancelled")
            return
        folder=app.root/"turns"/turn
        path=folder/"0"
        path.mkdir(parents=True)
        stream=Turn(turn,folder,started,bridge)
        stream.mark("planning_complete",asr_s=job.get("asr_seconds"))
        if not text:
            text=dictated
        if not text:
            narration=spoken_request(prompt) if command else prompt
            source=app.tutor.fragments(narration,cue=cue or None,tool_results=observations,
                                       narration=command is not None)
            text="".join(source).strip()
        if not text:
            raise ValueError("The tutor returned no speech")
        app.update("synthesizing")
        info=None
        if job["voice"]=="professor" and os.environ.get("INSTRUCTOR_DISPLAY_VOICE")=="1":
            try:
                if bridge.request("/health",timeout=.5).get("display_voice"):
                    info,words=bridge.fetch_narration(turn,text,path,cue)
            except (ValueError,OSError,RuntimeError,KeyError) as error:
                stream.mark("display_voice_fallback",error=str(error))
        if info is None:
            info,words=app.voice_worker.submit(synthesize_with_words,app.root,text,path,job["voice"]).result()
        stream.mark("voice_ready",seconds=info["seconds"],location=info.get("location","uno"),
                    synthesis_s=info.get("wall_s"))
        offset=0.
        pad=0.
        valid_motion=False
        if motion:
            try:
                record=motion.result()
                result["motion"]=record
                if record.get("unconfirmed"):
                    raise ValueError("SONIC could not confirm "+", ".join(record["unconfirmed"]))
                audible=None
                if cue:
                    try:
                        # An automatic cue can appear in an introduction and the actual explanation.
                        audible=cue_time(words,cue,last_match=requested_cue is None)
                    except ValueError:
                        if requested_cue is not None:
                            raise
                if audible is None:
                    result["motion_timing"]="speech start"
                else:
                    offset=audible-record["event_s"]
                    pad=max(0.,-offset)
                    offset+=pad
                    result["spoken_cue"]=dict(phrase=cue,seconds=audible+pad,planned_motion_event_s=record["event_s"]+offset)
                valid_motion=True
                stream.mark("motion_ready")
            except (ValueError,RuntimeError,OSError) as exc:
                result.update(state="error",motion_error=str(exc),error=str(exc))
        if pad>0 or not (path/"face.json").is_file():
            finalize_audio(app.root,path,info,pad)
        speech_ready=False
        if not bridge.segments and not STATIONARY_REQUEST.search(prompt):
            try:
                speech_result=bridge.prepare_speech(turn,path/"voice.wav",[(a+pad,b+pad,w) for a,b,w in words],reply=text)
                speech_ready=speech_result["ready"]
                if speech_ready:
                    stream.mark("cospeech_ready",seconds=speech_result["generation_s"])
                    result["cospeech"]=speech_result
            except (ValueError,OSError,RuntimeError) as exc:
                result["cospeech_error"]=str(exc)
        deferred=None
        if not STATIONARY_REQUEST.search(prompt) and bridge.segments and valid_motion:
            try:
                if bridge.supports_cospeech():
                    deferred=bridge.speech_worker.submit(bridge.prepare_speech,turn,path/"voice.wav",
                        [(a+pad,b+pad,w) for a,b,w in words],text,0)
            except (ValueError,OSError) as exc:
                result["cospeech_error"]=str(exc)
        if valid_motion or speech_ready:
            bridge.configure(turn,offset,info["seconds"],speech=speech_ready or deferred is not None,
                             streaming=deferred is not None)
        refs=np.zeros((max(1,int(np.ceil(info["seconds"]*50))),64),"f4")
        stream.add(0,text,info,refs)
        stream.full=refs
        stream.full_seconds=info["seconds"]
        stream.full_speech=stream.parts[0]["speech"]
        stream.complete=True
        # Full-turn URLs support the existing browser's continuous playback mode.
        for name in ("voice.wav","face.json","voice.json"):
            (folder/name).hardlink_to(path/name)
        with app.lock:
            app.stream=stream
            app.turn=None
        app.update("ready for iPad")
        audio_ended=False
        try:
            audio_ended=stream.wait_end() is not False
            if not audio_ended:
                result.update(state="cancelled",error="Playback was cancelled",speech_turn=turn)
                return
            if valid_motion or speech_ready:
                bridge.finish(turn)
            if valid_motion:
                if not bridge.armed:
                    raise RuntimeError(bridge.error or "Browser did not arm the motion")
                record_motion(bridge.wait(turn))
            result.update(reply=text,playback="confirmed",speech_turn=turn)
        finally:
            if not audio_ended and bridge.turn==turn:
                try:
                    bridge.cancel(turn)
                except (ValueError,OSError):
                    pass
            stream.cancel.set()
            if deferred:
                deferred.cancel()
            stream.save()

    if not calls:
        speech(raw.reply or None,turn=job["id"],source=fragments)
        return result
    for call in calls:
        args=call.arguments
        if show_decision:
            app.report_decision(executing=call.name)
        try:
            if call.name=="move":
                turn=uuid4().hex
                narrated=bool(NARRATED_REQUEST.search(prompt) or requested_spoken_cue(prompt) or
                              (args.get("speak",bool(args.get("cue"))) and SPOKEN_REQUEST.search(prompt)))
                if narrated:
                    app.update("preparing narrated movement")
                    speech(turn=turn,command=args)
                else:
                    app.update("generating Kimodo motion")
                    result["motion"]=bridge.prepare(turn,args)
                    if result["motion"].get("unconfirmed"):
                        raise ValueError("SONIC could not confirm "+", ".join(result["motion"]["unconfirmed"]))
                    bridge.move_without_speech(turn)
                    app.update("moving")
                    record_motion(bridge.wait(turn))
                result["motion_turn"]=turn
            elif call.name=="display":
                app.update("displaying")
                app.matrix(args["text"])
                result["displayed"]=args["text"]
            elif call.name=="read_yaw":
                yaw=measured_yaw(app.telemetry)
                result["yaw_deg"]=round(yaw,2)
                if args.get("speak"):
                    reading=round(yaw,1)
                    value=dict(tool="read_yaw",yaw_deg=reading,source="live G1 IMU")
                    text="".join(app.tutor.fragments(f"Report the given measured yaw of {reading:.1f} degrees in one sentence.",
                                                    tool_results=(value,))).strip()
                    numbers=re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?",text)
                    if len(numbers)!=1 or float(numbers[0])!=reading or not re.search(r"\b(?:yaw|heading)\b",text,re.I):
                        text=f"My measured yaw is {reading:.1f} degrees."
                    speech(text)
            elif call.name=="speak":
                speech(args["text"],observations=result["tools"])
            elif call.name=="mqtt_ack":
                topic=job.get("dest") or envelope(prompt,app.name)[1]
                message=job.get("ack") or args.get("message") or "I am done"
                if getattr(app,"board_io",None):
                    app.board_io.publish(topic,message)
                else:
                    if not app.broker or not app.mqtt_connected:
                        raise RuntimeError("MQTT is disconnected")
                    acknowledgement=app.broker.client.publish(topic,message,qos=1)
                    acknowledgement.wait_for_publish(timeout=5)
                    if not acknowledgement.is_published():
                        raise TimeoutError("MQTT acknowledgement was not confirmed")
                result["mqtt_acknowledgement"]=dict(topic=topic,message=message)
        except (OSError,ValueError,RuntimeError) as exc:
            result.update(state="error",error=str(exc))
        result["tools"].append(dict(name=call.name,completed=result["state"]=="done"))
        if show_decision:
            app.report_decision(executing=None, outcomes=list(result["tools"]))
        if result["state"]!="done":
            break
    return result
