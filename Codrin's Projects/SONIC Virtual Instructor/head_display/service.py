"""Serve the mounted professor from the Uno Q. The G1 owns policy inference and motors."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from io import BytesIO
import multiprocessing
import json
import os
from pathlib import Path
from queue import Full, Queue
import re
import secrets
import signal
import subprocess
import threading
import time
from uuid import uuid4
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
import wave

from head_display.mqtt_service import DEFAULT_BROKER, Service, envelope, matrix_text
from head_display.playback_cancel import cancel_owned, cancelled_reply
from head_display.telemetry import asks_for_yaw


class Instructor:
    require_tutor_connection = False
    show_tutor_decisions = False

    def __init__(self, args, *, tutor_connection=None, show_tutor_decisions=False):
        self.show_tutor_decisions = show_tutor_decisions
        self.decision = None
        self.require_tutor_connection = tutor_connection is not None
        self.root = Path(args.home).resolve()
        self.name = args.name
        self.telemetry = args.telemetry
        self.mic_device = args.mic_device
        self.matrix_dir = Path(args.matrix_dir)
        self.jobs = Queue(8)
        self.lock = threading.RLock()
        self.turn = "welcome"
        self.phase = "idle"
        self.last = None
        self.active = None
        self.heard = None
        self.recorder = None
        self.microphone_token = None
        from head_display.tutor import GeneralTutor, FAST_MODEL
        kimodo_url=os.environ.get("INSTRUCTOR_KIMODO_BRIDGE")
        self.kimodo=None
        if kimodo_url:
            from head_display.kimodo_turn import Bridge
            self.kimodo=Bridge(kimodo_url,segments=os.environ.get("INSTRUCTOR_MOTION_SEGMENTS")=="1")
        self.native_voice=None
        if native_voice_port:=os.environ.get("INSTRUCTOR_NATIVE_VOICE_PORT"):
            from head_display.kimodo_turn import Bridge
            if self.kimodo or not 0<int(native_voice_port)<65536:
                raise ValueError("Native display speech requires its own local bridge port")
            self.native_voice=Bridge(f"http://127.0.0.1:{int(native_voice_port)}")
        self.tutor = GeneralTutor(self.root,local_server=os.environ.get("INSTRUCTOR_TUTOR_LOCAL_SERVER"),
                                  sentence_speech=bool(self.kimodo and os.environ.get("INSTRUCTOR_SENTENCE_SPEECH")=="1"))
        self.fast_tutor=GeneralTutor(self.root,FAST_MODEL)
        self.stream = None
        self.welcome_audio = None
        self.welcome_player = None
        self.welcome_revision = -1
        self.voice_worker = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'))
        from head_display.voice import recognizer_ready
        client_transcribes=os.getenv("INSTRUCTOR_DISPLAY_ASR")=="1"
        self.voice_warmup = self.voice_worker.submit(recognizer_ready,self.root,not client_transcribes)
        if client_transcribes:
            warming=time.monotonic()
            def report_warmup(future):
                error=future.exception()
                if error:
                    print(f"Voice warmup failed {error}",flush=True)
                else:
                    print(f"Voice ready after {time.monotonic()-warming:.2f} s",flush=True)
            self.voice_warmup.add_done_callback(report_warmup)
        from language.edge_language import EdgeLanguage
        from head_display.motion import Motion
        self.models = ThreadPoolExecutor(max_workers=1,thread_name_prefix='instructor-models')
        selected = os.environ.get("INSTRUCTOR_TRAJECTORY_BUNDLE")
        self.trajectory_bundle = self.root/"assets/edge-motion"/selected if selected else None
        self.trajectory_meaning = None
        self.planner_warmup = self.models.submit(EdgeLanguage) if not self.kimodo else None
        self.motion_warmup = self.models.submit(Motion,self.root) if not selected and not self.kimodo else None
        self.native_word_encoder = None
        self.native_instruction_words = os.environ.get("INSTRUCTOR_DISPLAY_INSTRUCTION_WORDS") == "1"
        self.native_motion_tokens = os.environ.get("INSTRUCTOR_DISPLAY_MOTION_TOKENS") == "1"
        if self.native_voice and os.environ.get("INSTRUCTOR_DISPLAY_MOTION_WORDS") == "1":
            from motion.speech_features import semantic_encoder_key
            self.native_word_encoder = self.models.submit(semantic_encoder_key)
        self.tutor_warmup = self.models.submit(self.tutor.prime) if not self.kimodo else None
        streaming_tutor=bool(self.kimodo and self.kimodo.segments and os.environ.get("INSTRUCTOR_STREAM_TUTOR","1")=="1")
        self.tutor_preview=None
        if streaming_tutor:
            self.tutor_warmup=(tutor_connection if self.require_tutor_connection
                               else self.models.submit(self.tutor.prime_ordered))
        if os.environ.get("INSTRUCTOR_TUTOR_PREVIEW")=="1":
            if streaming_tutor or (not self.kimodo and not selected):
                from head_display.tutor_preview import TutorPreview
                begin=self.tutor.prepare_ordered if streaming_tutor else self.tutor.prepare_chat
                self.tutor_preview=TutorPreview(begin)
        if not self.kimodo or streaming_tutor:
            from character.clay_portrait.bind_acoustics import AcousticTake
            self.models.submit(AcousticTake,self.root/"turns/welcome/voice.wav")
        self.planner = None
        self.motion = None
        self.broker = None
        self.board_io = None
        self.publisher = self.kimodo
        self.mqtt_connected = False
        if selected and (not args.sonic_bind or not os.environ.get("INSTRUCTOR_STATE_DECODER")):
            raise ValueError("Continuous trajectories require the SONIC feedback publisher")
        if args.sonic_bind and not self.kimodo:
            if bundle:=os.environ.get("INSTRUCTOR_STATE_DECODER"):
                from head_display.feedback_publisher import IsolatedFeedbackPublisher
                native = self.root/"assets/model_encoder.onnx"
                trajectory = (self.trajectory_bundle,native) if selected else None
                self.publisher=IsolatedFeedbackPublisher(args.sonic_bind,self.root/"assets/edge-motion"/bundle,
                    int(os.environ.get("INSTRUCTOR_STATE_PORT","5557")),trajectory)
            else:
                from head_display.motion import Publisher
                token_bundle = os.environ.get("INSTRUCTOR_TOKEN_BUNDLE", "tokens-native")
                self.publisher = Publisher(args.sonic_bind, bundle=self.root/"assets/edge-motion"/token_bundle)
        if args.mqtt:
            self.connect_mqtt(args.broker)
        threading.Thread(target=self.worker, daemon=True).start()
        self.browser_seen = 0.
        threading.Thread(target=self.headless_player, daemon=True).start()

    HEADLESS = "server-headless"

    def headless_player(self):
        """Play turns on the server clock while no face page is polling (an MQTT command with the browser closed).

        The page normally schedules each phrase and confirms its end; without one a turn would wait 90 s and fail.
        Here phrases are scheduled back to back (the robot's motion still runs) and ended when their time is up.
        A page that starts polling takes over from the next turn."""
        me = self.HEADLESS
        while True:
            time.sleep(.1)
            try:
                with self.lock:
                    stream = self.stream
                if stream is None or time.monotonic() - self.browser_seen < 4:
                    continue
                with stream.cv:
                    if stream.owner not in (None, me) and time.monotonic() - stream.heartbeat < 10:
                        continue
                    scheduled, ready, ended = len(stream.starts), len(stream.parts), stream.ended
                    segmented = stream.segmented
                if not segmented:
                    if stream.complete and not scheduled:
                        stream.play(None, me)
                    elif scheduled:
                        stream.end(None, me)
                    continue
                if ended + 1 < scheduled:
                    stream.end(ended + 1, me)
                if scheduled < ready and stream.play(scheduled, me).get("play") and self.phase != "speaking":
                    self.update("speaking")
            except Exception as error:  # never let the fallback thread die
                print("Headless playback:", error, flush=True)
                time.sleep(1)

    def state(self, listener=None, player=None):
        if player and player != self.HEADLESS:
            self.browser_seen = time.monotonic()
        with self.lock:
            state = dict(app="sonic-instructor", state=self.phase, turn=self.turn, last=self.last, current=self.active,
                        queued=self.jobs.qsize(), mqtt_connected=self.mqtt_connected,
                        microphone=self.mic_device is not None, sonic_publisher=self.publisher is not None,
                        reply_cancel=True)
            if self.tutor_warmup and (self.kimodo or os.environ.get("INSTRUCTOR_TUTOR_LOCAL_SERVER")):
                state["tutor_ready"]=self.tutor_warmup.done() and self.voice_warmup.done()
            if self.tutor_preview is not None:
                state["tutor_preview"]=True
            if self.show_tutor_decisions and self.decision is not None:
                state["decision"] = self.decision
            if getattr(self, "live", None) is not None:
                state["live"] = self.live
            if self.stream:
                state["stream"] = self.stream.state(player)
                state["turn"] = self.stream.id if self.stream.complete else None
            if listener and self.heard and self.heard[0] == listener:
                state["heard"] = self.heard[1]
            return state

    def report_decision(self, **details):
        with self.lock:
            self.decision = {**(self.decision or {}), **details}

    def update(self, state):
        with self.lock:self.phase = state
        if self.broker:self.broker.send("status",self.state())

    def connect_mqtt(self, uri):
        self.broker = Service("mounted",self.name,uri,False,"bridge")
        client = self.broker.client
        def connected(client, userdata, flags, reason, properties):
            self.mqtt_connected = not reason.is_failure
            if self.mqtt_connected:
                client.subscribe([(self.broker.base+"/cmd",1),(self.broker.base+"/status",1)])
        def received(client, userdata, msg):
            if msg.retain or len(msg.payload)>4096:return
            try:
                text = msg.payload.decode("utf8").strip()
                if msg.topic.endswith("/status") or text.lower()=="/status":
                    if text.lower() in ("","?","/status","status"):self.broker.send("status",self.state())
                    return
                p,t,a = envelope(text,self.name)
                if t in (self.broker.base+"/cmd", self.broker.base+"/status"):
                    raise ValueError("Choose a reply topic separate from the command and status inputs.")
                self.queue(p,t,a)
            except (ValueError,UnicodeError,Full) as exc:self.broker.send("reply",{"state":"error","error":str(exc)})
        def disconnected(*args):
            self.mqtt_connected = False
        client.on_connect=connected
        client.on_disconnect=disconnected
        client.on_message=received
        client.reconnect_delay_set(1,30)
        client.connect_async(*self.broker.endpoint)
        client.loop_start()

    def prepare_tutor(self, identifier, prompt):
        with self.lock:
            manager=self.tutor_preview
            if manager is None:
                return False
            if prompt is None:
                manager.discard(identifier)
                return False
            if self.jobs.unfinished_tasks or self.active or not self.tutor_warmup.done() or not self.voice_warmup.done():
                return False
            if not getattr(self,"kimodo",None) and (asks_for_yaw(prompt) or matrix_text(prompt) is not None):
                return False
            return manager.offer(identifier,prompt)

    def queue(self, prompt, dest=None, ack=None, recording=None, voice='professor',tutor='full',fresh=False,preview=None):
        job = dict(id=uuid4().hex, prompt=prompt, dest=dest, ack=ack, recording=recording, voice=voice,tutor=tutor,fresh=fresh)
        with self.lock:
            scripted = os.environ.get("INSTRUCTOR_SCRIPTED_TUTOR") == "1" and str(prompt).startswith("#script ")
            if self.require_tutor_connection and not self.tutor_warmup.done() and not scripted:
                raise RuntimeError("Connecting to the Uno Q tutor. Try again once it is ready.")
            if self.tutor_preview is not None:
                identifier=preview if tutor=="full" and recording is None else None
                job["prepared"]=self.tutor_preview.take(identifier,prompt)
            try:
                self.jobs.put_nowait(job)
            except Full:
                if job.get("prepared"):
                    job["prepared"].close()
                raise
        return job["id"]

    def matrix(self, text):
        if getattr(self, "board_io", None):
            return self.board_io.display(text)
        if not self.matrix_dir.is_dir():
            raise RuntimeError("The instructor's App Lab matrix bridge is unavailable.")
        job = uuid4().hex
        req = self.matrix_dir / "request.tmp"
        req.write_text(json.dumps(dict(id=job,text=text,expires=time.time()+36)))
        req.replace(self.matrix_dir/"request.json")
        deadline = time.monotonic()+36
        while time.monotonic()<deadline:
            reply = self.matrix_dir/"answer.json"
            if reply.is_file():
                data = json.loads(reply.read_text())
                if data.get("id")==job:
                    if data.get("ok"):return
                    raise RuntimeError(data.get("error","Matrix command failed."))
            time.sleep(.10)
        raise TimeoutError("No acknowledgement from the LED matrix.")

    def call_tutor_tools(self, tutor, prompt, job):
        from head_display.tutor import VOICE_MOTION
        from head_display.telemetry import measured_yaw
        request = tutor.tool_plan(prompt)
        observations = {}
        display = matrix_text(prompt)
        if display is not None:
            self.update("displaying")
            self.matrix(display)
            observations["displayed"] = display
            return None,dict(state="done",**observations)
        if request.display:
            raise ValueError("Specify the text to display on the LED matrix")
        if asks_for_yaw(prompt):
            observations["yaw_deg"] = round(measured_yaw(self.telemetry),2)
            if not job["recording"] and not re.search(r"\b(aloud|speak|say)\b",prompt,re.I):
                return None,dict(state="done",**observations)
            reply = f"My measured yaw is {observations['yaw_deg']:.1f} degrees."
            return dict(prompt=prompt,motion=VOICE_MOTION,reply=reply,
                        trajectory=dict(description="",cue="",observed=observations)),observations
        if request.read_yaw:
            raise ValueError("The request did not ask for a live yaw reading")
        narrated = bool(re.search(
            r"\b(?:while|as|and)\s+(?:you\s+)?(?:explain(?:ing)?|describ(?:e|ing)|teach(?:ing)?|say(?:ing)?)\b",
            prompt,re.I))
        speak = request.speak or (bool(request.motion) and narrated)
        if request.motion and not speak:
            import numpy as np
            from head_display.listening_control import standing_reference
            from head_display.trajectory_playback import action_embedding, silent_part
            from motion.speech_features import Meaning
            if self.trajectory_meaning is None:
                self.trajectory_meaning = Meaning(threads=1)
            intent = action_embedding(self.trajectory_meaning,request.motion)
            frames = np.repeat(standing_reference(self.trajectory_bundle)[None],300,axis=0)
            self.publisher.set_trajectory(job["id"],0,silent_part(intent,len(frames)))
            self.update("moving")
            try:
                if not self.publisher.start(frames,turn=job["id"]).wait(8):
                    raise TimeoutError("The motion publication did not finish")
            finally:
                self.publisher.set_trajectory(job["id"],None,None)
            return None,dict(state="motion_unconfirmed",motion=request.motion,**observations)
        if not speak:
            return None,dict(state="done",**observations)
        plan = dict(prompt=prompt,motion=request.motion or VOICE_MOTION,
                    trajectory=dict(description=request.motion,cue=request.cue,observed=observations))
        if not request.motion and getattr(request,"reply",None):
            plan["reply"] = request.reply
        return plan,observations

    def handle(self, job):
        started=time.monotonic()
        with self.lock:
            self.active = job["id"]
            if self.show_tutor_decisions:
                self.decision = dict(id=job["id"], request=job["prompt"], model=self.tutor.label)
        from head_display.voice import recognize, archive_take, cached
        from head_display.streaming import Turn, prepare, store_motion
        from head_display.tutor import general_question, asks_about_action, VOICE_MOTION, HARDWARE
        if job["recording"]:
            self.update("transcribing")
            try:
                import soundfile as sf
                import numpy as np
                samples, _ = sf.read(job["recording"], dtype="float32")
                if samples.size == 0 or np.max(np.abs(samples)) < .003:
                    raise ValueError("The microphone returned silence.")
                job["prompt"]=self.voice_worker.submit(recognize,self.root,job["recording"]).result()
                job["asr_seconds"]=round(time.monotonic()-started,3)
                with self.lock:
                    self.heard = (job["id"], job["prompt"])
            finally:
                Path(job["recording"]).unlink(missing_ok=True)
        if getattr(self,"kimodo",None):
            if self.show_tutor_decisions and job["recording"]:
                self.report_decision(request=job["prompt"])
            from head_display.kimodo_turn import run
            return run(self,job,started)
        self.update("planning")
        if self.planner is None:self.planner=self.planner_warmup.result()
        prompt = job["prompt"]
        continuous = getattr(self,"trajectory_bundle",None) is not None
        direct_tokens=os.environ.get("INSTRUCTOR_ACTION_HEAD")=="tokens"
        general = direct_tokens or general_question(prompt,self.planner.intent)
        tutor=self.fast_tutor if job["tutor"]=="fast" else self.tutor
        lesson=tutor.reviewed(prompt) if general and not direct_tokens and not job.get("fresh") else None
        recalled=lesson["reply"] if lesson else (tutor.recall(prompt) if general and not direct_tokens and not job.get("fresh") else None)
        request_yaw=asks_for_yaw(prompt)
        text=matrix_text(prompt)
        prepared=job.get("prepared")
        if prepared is not None and (continuous or not general or recalled or request_yaw or text is not None):
            prepared.close()
            prepared=None
        if continuous:
            plan, observed = self.call_tutor_tools(tutor,prompt,job)
            if plan is None:
                return observed
            general,lesson,recalled = True,None,plan.get("reply")
        elif general and (direct_tokens or not HARDWARE.search(prompt) or asks_about_action(prompt)):
            plan = dict(prompt=prompt,motion=VOICE_MOTION)
            if asks_about_action(prompt) and self.last and self.last.get("motion")!=VOICE_MOTION:
                plan["recent_motion"]=self.last.get("motion")
        else:
            plan = self.planner.answer(prompt)
        if recalled:
            plan["reply"]=recalled
        yaw = None
        if request_yaw and not continuous:
            general = False
            from head_display.telemetry import measured_yaw
            yaw = measured_yaw(self.telemetry)
            if not job["recording"] and not re.search(r"\b(aloud|speak|say)\b",job["prompt"],re.I):
                return dict(state="done", yaw_deg=round(yaw,2), source="G1 base IMU")
            plan = {"reply": f"My measured yaw is {yaw:.1f} degrees.",
                    "motion": "gesture along with the spoken explanation"}
        if text is not None and not continuous:
            self.update("displaying")
            self.matrix(text)
            return dict(state="done",displayed=text)
        folder = self.root/"turns"/job["id"]
        folder.mkdir(parents=True)
        stream = Turn(job["id"], folder, started, self.publisher)
        with self.lock:
            self.stream=stream
            self.turn=None
        stream.mark("planning_complete", engine="reviewed lesson" if lesson else (tutor.label if general else "scratch"), recalled=bool(recalled))
        self.update("synthesizing")
        try:
            try:
                prepare(self,stream,plan,job["voice"],general and not recalled,tutor,job.get("fresh",False),
                        prepared=prepared)
                played=stream.wait_end()
            except RuntimeError:
                if not stream.user_interrupted:
                    raise
                played=False
            if stream.user_interrupted:
                return cancelled_reply(stream,plan["motion"])
            if played is False:
                raise RuntimeError("Speech generation stopped.")
            self.speech_state=getattr(stream,"speech_state",None)
            reply=" ".join(part["text"] for part in stream.parts if part["text"])
            if not any(part["display_voice"] for part in stream.parts):
                archive_take(self.root,folder,job["voice"])
                if plan["motion"]==VOICE_MOTION and not continuous:
                    store_motion(self.root,folder,cached(self.root,reply,job["voice"]))
            if general:
                tutor.remember(job["prompt"],reply)
            result=dict(state="done",reply=reply,motion=plan["motion"],voice=job["voice"],
                        playback="confirmed",robot="references published" if self.publisher else "disconnected",
                        reference_frames=stream.frames,parts=len(stream.parts),
                        language_model="reviewed lesson" if lesson else (tutor.label if general else "scratch course tutor"))
            if prepared is not None and prepared.used:
                result["preview_lead_s"]=round(started-prepared.started,3)
            if getattr(stream,"motion_report",None) is not None:
                result["motion_generation"]=stream.motion_report
            if continuous:
                result.update(observed)
                result["motion_generator"] = "continuous trajectory"
            if lesson:result["source"]=lesson["source"]
        finally:
            stream.cancel.set()
            if stream.speech_playback:
                stream.publisher.clear_playback(stream.id)
            if continuous:
                stream.publisher.set_trajectory(stream.id,None,None)
            stream.save()
        # The publisher has no motor feedback and cannot confirm physical execution.
        if plan["motion"]!="gesture along with the spoken explanation":
            result["state"]="motion_unconfirmed"
        if yaw is not None:result["yaw_deg"] = round(yaw,2)
        return result

    def worker(self):
        while True:
            job=self.jobs.get()
            try:result=self.handle(job)
            except Exception as exc:
                result=dict(state="error",error=str(exc))
                print("Turn error:",repr(exc),flush=True)
            finally:
                if job.get("prepared"):
                    job["prepared"].close()
            result["id"]=job["id"]
            with self.lock:
                self.last=result
                self.active=None
                self.turn=None if self.turn==job["id"] else self.turn
                self.stream=None
            if self.broker and job["dest"]:
                self.broker.send("reply",result)
                if result.get("mqtt_acknowledgement",{}).get("topic")!=job["dest"]:
                    payload=job["ack"] if result["state"]=="done" and job["ack"] else json.dumps(result)
                    self.broker.client.publish(job["dest"],payload,qos=1)
            elif self.board_io and job["dest"]:
                try:
                    self.board_io.result(job, result)
                except (OSError, RuntimeError) as error:
                    print("Uno MQTT result:", str(error), flush=True)
            self.update("idle")
            self.jobs.task_done()

    def play(self, data):
        turn=data.get("turn")
        player=data.get("player") or "legacy"
        activity=data.get("activity") is True
        with self.lock:
            if turn=="welcome":
                if self.active is not None:
                    return {"play":False}
                if activity and getattr(self.publisher,"speech_playback",False):
                    if self.welcome_audio is None:
                        from head_display.speech_activity import wav_mask
                        path=self.root/"turns/welcome/voice.wav"
                        with wave.open(str(path),"rb") as wav:
                            seconds=wav.getnframes()/wav.getframerate()
                        self.welcome_audio=wav_mask(path),seconds
                    if self.welcome_player != player:
                        self.publisher.clear_playback("welcome")
                        self.welcome_revision=-1
                    self.welcome_player=player
                    return {"play":True,"start_in":.06,"activity":True}
                return {"play":True,"start_in":.06}
            stream=self.stream
        if not stream or stream.id!=turn:
            return {"play":False}
        lead=float(data.get("lead",.09))
        result=stream.play(data.get("part"),player,lead,activity,data.get("clockHeartbeat") is True)
        if result["play"] and self.phase!="speaking":
            self.update("speaking")
        return result

    def playback(self, data):
        turn=data.get("turn")
        player=data.get("player")
        with self.lock:
            if turn=="welcome":
                import math
                from head_display.speech_activity import browser_window
                if not self.welcome_audio or player != self.welcome_player:
                    return False
                revision=data.get("revision")
                if type(revision) not in (int,float) or not math.isfinite(revision) or revision<=self.welcome_revision:
                    return False
                mask,seconds=self.welcome_audio
                window=browser_window(mask,seconds,data,time.monotonic())
                self.publisher.set_playback("welcome",0,window)
                self.welcome_revision=revision
                return True
            stream=self.stream
        return bool(stream and stream.id==turn and stream.playback(data.get("part"),player,data))

    def ended(self, data):
        with self.lock:
            stream=self.stream
        if not stream or data.get("turn")!=stream.id:
            return False
        return stream.end(data.get("part"),data.get("player") or "legacy")

    def cancel_playback(self,data):
        return cancel_owned(self,data)

    def browser_recording(self, payload, voice="professor",tutor="full",fresh=False):
        if tutor not in ("fast","full"):raise ValueError("Unknown tutor selection.")
        if voice not in ("professor","piper"):
            raise ValueError("Unknown voice selection.")
        try:
            with wave.open(BytesIO(payload)) as clip:
                frames = clip.getnframes()
                if (clip.getnchannels(), clip.getsampwidth(), clip.getframerate(), clip.getcomptype()) != (1, 2, 16000, "NONE"):
                    raise ValueError("Use 16 kHz mono PCM audio.")
                if not 1600 <= frames <= 240000 or len(clip.readframes(frames)) != frames * 2:
                    raise ValueError("Send between 0.1 and 15 seconds of complete audio.")
        except (wave.Error, EOFError) as exc:
            raise ValueError("The microphone returned an invalid WAV file.") from exc
        with self.lock:
            if self.active or not self.jobs.empty():
                raise ValueError("The Uno Q is still answering the previous turn.")
            path = self.root / "turns" / ("mic-" + uuid4().hex + ".wav")
            try:
                path.write_bytes(payload)
                return {"id": self.queue("", recording=path,voice=voice,tutor=tutor,fresh=fresh)}
            except Exception:
                path.unlink(missing_ok=True)
                raise

    def record(self, start, token=None):
        if not self.mic_device:raise ValueError("A microphone has not been selected on the Uno Q.")
        with self.lock:
            if start:
                if self.recorder and self.recorder.poll() is None:raise ValueError("A recording is in progress.")
                if self.active:raise ValueError("Please wait for this reply to finish.")
                self.microphone_token=secrets.token_hex(16)
                self.mic_file=self.root/"turns"/("mic-"+self.microphone_token+".wav")
                args=["arecord","-q","-D",self.mic_device,"-t","wav","-f","S16_LE","-r","16000","-c","1","-d","15",str(self.mic_file)]
                self.recorder=subprocess.Popen(args)
                return {"token":self.microphone_token}
            if not self.recorder or token!=self.microphone_token:raise ValueError("Recording session expired.")
            proc=self.recorder
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=3)
            self.recorder=None
            self.microphone_token=None
            if not self.mic_file.exists() or self.mic_file.stat().st_size<3200:
                raise ValueError("The microphone returned no usable audio.")
            return {"id":self.queue("",recording=self.mic_file)}


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if str(args[0]).startswith("GET /api/state"):return
            super().log_message(fmt,*args)

        def data(self, code, mime, contents):
            self.send_response(code)
            self.send_header("Content-Type",mime)
            self.send_header("Cache-Control","no-store" if mime in ("application/json","text/html","application/javascript") else "private, max-age=120")
            self.send_header("Content-Length",str(len(contents)))
            self.end_headers()
            try:self.wfile.write(contents)
            except (ConnectionResetError,BrokenPipeError):pass

        def respond(self, data, code=200):
            self.data(code,"application/json",json.dumps(data).encode())

        def do_GET(self):
            url=urlsplit(self.path)
            path=url.path
            if path=="/api/state":
                listener=parse_qs(url.query).get("listening",[None])[0]
                return self.respond(app.state(listener,parse_qs(url.query).get("player",[None])[0]))
            assets={"/":("index.html","text/html"),"/talk":("index.html","text/html"),
                    "/speech-input.js":("speech-input.js","application/javascript"),"/professor.glb":("professor.glb","model/gltf-binary"),
                    "/face.js":("face.js","application/javascript")}
            if path in assets:
                name,mime=assets[path]
                file=app.root/"web"/name
            else:
                match=re.fullmatch(r"/turn/(welcome|[a-f0-9]{32})/((?:[0-9]{1,4}/)?(?:face\.json|voice\.wav)|timings\.json)",path)
                if not match:return self.respond({"error":"Unknown resource"},404)
                file=app.root/"turns"/match[1]/match[2]
                mime="audio/wav" if match[2].endswith("wav") else "application/json"
            if not file.is_file():return self.respond({"error":"Missing resource"},404)
            self.data(200,mime,file.read_bytes())

        def do_POST(self):
            origin=self.headers.get("Origin")
            if origin and urlsplit(origin).netloc!=self.headers.get("Host"):
                return self.respond({"error":"Same-origin request required"},403)
            try:
                n=int(self.headers.get("Content-Length","0"))
                url=urlsplit(self.path)
                if url.path=="/api/mic/upload":
                    if self.headers.get_content_type()!="audio/wav":
                        return self.respond({"error":"Send a WAV audio turn."},415)
                    if not 44 < n <= 484096:
                        return self.respond({"error":"Audio turn is empty or too long."},413)
                    voice=parse_qs(url.query).get("voice",["professor"])[0]
                    tutor=parse_qs(url.query).get("tutor",["full"])[0]
                    return self.respond(app.browser_recording(self.rfile.read(n),voice,tutor,parse_qs(url.query).get("fresh")==["1"]),202)
                if n<0 or n>4096:return self.respond({"error":"Invalid request length"},413)
                data=json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(data,dict):raise ValueError("Expected an object.")
                if self.path=="/api/play":result=app.play(data)
                elif self.path=="/api/playback":result={"ok":app.playback(data)}
                elif self.path=="/api/ended":
                    result={"ok":app.ended(data)}
                elif self.path=="/api/cancel":
                    result={"ok":app.cancel_playback(data)}
                elif self.path=="/api/prepare":
                    identifier=data.get("id")
                    if data.keys()!={"id","prompt"} or not isinstance(identifier,str) or not re.fullmatch(r"[a-f0-9]{32}",identifier):
                        raise ValueError("Invalid tutor preparation identifier.")
                    prompt=data["prompt"]
                    if prompt is not None:
                        prompt,_,_=envelope(json.dumps({"prompt":prompt}),app.name)
                    result={"accepted":app.prepare_tutor(identifier,prompt)}
                elif self.path=="/internal/mqtt" and getattr(app,"board_io",None):
                    if self.client_address[0] != "127.0.0.1" or self.headers.get("Origin"):
                        return self.respond({"error":"Local board relay required"},403)
                    prompt,destination,ack=envelope(json.dumps(data),app.name)
                    result={"id": app.queue(prompt,dest=destination,ack=ack)}
                elif self.path=="/api/cmd":
                    prompt,_,_=envelope(json.dumps(data),app.name)
                    voice=data.get("voice","professor")
                    if voice not in ("professor","piper"):raise ValueError("Unknown voice selection.")
                    tutor=data.get("tutor","full")
                    if tutor not in ("fast","full"):raise ValueError("Unknown tutor selection.")
                    preview=data.get("preview")
                    if preview is not None and (not isinstance(preview,str) or not re.fullmatch(r"[a-f0-9]{32}",preview)):
                        raise ValueError("Invalid tutor preparation identifier.")
                    result={"id":app.queue(prompt,voice=voice,tutor=tutor,preview=preview)}
                elif self.path in ("/api/mic/start","/api/mic/stop"):
                    result=app.record(self.path.endswith("start"),data.get("token"))
                else:return self.respond({"error":"Unknown endpoint"},404)
                self.respond(result)
            except (ValueError,Full,OSError,RuntimeError) as exc:self.respond({"error":str(exc) or "Queue full"},400)
    return Handler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home",default=".")
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8088)
    parser.add_argument("--name",default="codrin")
    parser.add_argument("--mqtt",action="store_true")
    parser.add_argument("--broker",default=DEFAULT_BROKER)
    parser.add_argument("--mic-device",default=os.getenv("INSTRUCTOR_MIC"))
    parser.add_argument("--sonic-bind",default=os.getenv("INSTRUCTOR_SONIC_BIND"))
    parser.add_argument("--telemetry",default=os.getenv("INSTRUCTOR_G1_STATE"))
    parser.add_argument("--matrix-dir",default="/home/arduino/ArduinoApps/sonic-instructor/assets/instructor-matrix")
    args=parser.parse_args()
    app=Instructor(args)
    ThreadingHTTPServer((args.host,args.port),handler(app)).serve_forever()


if __name__=="__main__":
    main()
