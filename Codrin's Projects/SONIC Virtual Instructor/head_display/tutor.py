"""General questions use a local streaming text model. Hardware commands stay with the course planner."""
import atexit
from concurrent.futures import CancelledError
from contextlib import ExitStack, contextmanager
from http.client import HTTPException
import hashlib
from itertools import takewhile
import json
import re
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from head_display.telemetry import asks_for_yaw

VOICE_MOTION = "gesture along with the spoken explanation"
MODEL = "LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf"
FAST_MODEL = "LFM2-350M-Q4_K_M.gguf"
SYSTEM = ("You are a robotics professor speaking through your G1 body. Its controller performs the requested movements. "
          "Talk to the student as you would in class. Use everyday words, give a concrete example when it helps, "
          "and explain why it works. Answer general questions too. Match the detail the student asks for.")
# Must match the system prompt used in the fine-tuning data (cluster/llm/make_dataset.py) exactly.
LIVE_SYSTEM = ("You are Chris, a robotics professor, talking out loud through a humanoid robot body "
               "to a student at a class demo.")
LIVE_MAX_TOKENS = 260
LIVE_TEMPERATURE = 0.3
TOOL_START_TEXT = "<|tool_call_start|>"
NARRATION_SYSTEM = (
    "You're a robotics professor explaining something aloud to one student. Use everyday words. "
    "Start with the idea they asked about and use an example they can picture. "
    "Follow the requested length and keep a simple explanation brief."
)
CLASSROOM_EXAMPLES = (
    ("What could I learn from you?", "We could figure out how a robot keeps its balance. Ask me for a wave and we'll talk about why lifting one arm matters."),
    ("Why does a puddle disappear even on a cool day?", "Picture the water molecules jostling around. Some at the surface have enough energy to escape into the air, so the puddle slowly shrinks."),
)
CLASS_INTRO = re.compile(
    r"(?:(?:hey|hi|hello)(?: professor)?[,! ]+)?(?:what (?:can you do|can you (?:teach|show) (?:me|us)|"
    r"can (?:i|we) (?:ask|learn from) you|do you teach)|how can you help(?: (?:me|us))?)[?.! ]*", re.I)
COURSE = re.compile(r"\b(mqtt|sonic|pids?|imus?|inertial|gyroscopes?|gyros?|accelerometers?|encoders?|"
                    r"cameras?|stereo|pixels?|pitch|roll|yaw|motors?|torque|feedback|calibrat\w*|balance|"
                    r"transformers?|self.attention|neural net\w*|action diffusion)\b", re.I)
QUESTION = re.compile(r"\b(explain|teach|describe|tell me about|walk me through|how|why|what|who|where|when|"
                      r"compare|difference|example|elaborate|go on|go deeper|more detail|continue)\b", re.I)
DETAIL = re.compile(r"\b(in depth|in detail|detailed|step by step|longer|long (?:answer|explanation|lesson)|more detail|elaborate|go deeper|continue|go on)\b", re.I)
TEACHING_DOUBT = re.compile(
    r"^(?:why\s+)?(?:can't you|can you not|(?:don't you|do you not) (?:have the (?:ability|capability) to|know how to)|"
    r"are you (?:unable|not able) to|aren't you able to|you (?:can't|cannot))\s+"
    r"(?P<lesson>(?:explain|teach|describe)\s+.+?)[?.!]*$", re.I)
HARDWARE = re.compile(r"\b(led|matrix|mqtt topic|bow|wave|squat|stand still|turn (?:left|right)|raise (?:your|both)|"
                      r"read (?:the |your )?yaw|report (?:the |your )?yaw)\b", re.I)
VAGUE = re.compile(r"\b(something (?:weird|wrong)|it (?:broke|didn.t work|did something|doesn.t work)|my lab is broken)\b", re.I)


LESSON_OPENING = (
    "You are a robotics professor speaking through your G1 body. The controller handles requested movements. "
    "Answer directly in natural spoken English. Make the first sentence short and state the key fact or physical cause. "
    "Explain how it works in the remaining sentences. Follow the requested length and level of detail."
)
LESSON_PRIMERS = (
    (
        "wheel-encoder.bin",
        re.compile(r"\bencoders?\b", re.I),
        re.compile(r"\b(?:stuck|slip\w*|spin\w*|sand|loose (?:soil|gravel))\b", re.I),
        LESSON_OPENING + " Wheel encoder facts: Counts track shaft rotation. When a wheel spins in place on loose "
        "ground, the shaft rotates and counts keep changing even though the chassis stays put. Encoder odometry "
        "then overstates travel.",
    ),
    (
        "camera-line.bin",
        re.compile(r"\b(?:cameras?|images?|pixels?)\b", re.I),
        re.compile(r"\b(?:line[ -](?:following|tracking)|black lines?|dark tape|follow\w* (?:a|the) line)\b", re.I),
        LESSON_OPENING + " Camera line tracking facts: Threshold image brightness to find dark pixels in a lower "
        "strip of the image. Estimate the center of the line in the strip. Compare line center to image center "
        "to get a signed error. Steering feedback acts on this error after each camera frame.",
    ),
)


def lesson_system(prompt):
    matches = [system for _, subject, context, system in LESSON_PRIMERS
               if subject.search(prompt) and context.search(prompt)]
    return matches[0] if len(matches) == 1 else None


def sentence_count(prompt):
    names=("one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve")
    match=re.search(r"\b("+"|".join(names)+r"|[0-9]{1,2}) (?:complete |short )?sentences?\b",prompt,re.I)
    if not match:
        return None
    word=match[1].lower()
    n=names.index(word)+1 if word in names else int(word)
    return n if 1<=n<=12 else None


def asks_about_action(prompt):
    """Distinguish a definition from an instruction to perform a movement."""
    words=prompt.strip().lower()
    return bool(re.search(r"\b(?:explain|describe|tell me)\s+(?:what|why|how|the meaning of)\b|^(?:what|why|how)\b",words)
                and HARDWARE.search(words)
                and not re.search(r"\b(?:and then|then|while you|and please|and (?:also )?(?:bow|wave|squat))\b",words))


def general_question(prompt, intent):
    if asks_about_action(prompt):return True
    if VAGUE.search(prompt) or not (QUESTION.search(prompt) or "?" in prompt):
        return False
    if HARDWARE.search(prompt) and not re.search(r"\b(explain|teach|describe|tell me about)\b", prompt, re.I):
        return False
    if DETAIL.search(prompt) or sentence_count(prompt):
        return True
    topic, confidence = intent.topic(prompt)
    return not COURSE.search(prompt) or topic in ("other", "unclear") or confidence < .45


FOLLOWUP = re.compile(
    r"\b(?:previous(?:ly)?|again|continue|go on|go deeper|elaborate|(?:another|more) (?:example|detail)|you (?:said|mentioned))\b"
    r"|\b(?:explain|repeat|describe|demonstrate|do|show|mean|expand on|more about) (?:that|it|them|those)\b"
    r"|^(?:(?:and|but|so|then) )?(?:why|how|what) (?:is|are|does|do|did|would|will|can) (?:it|that|they|those)\b",re.I)
def lesson_key(prompt, model=MODEL):
    if not QUESTION.search(prompt) or FOLLOWUP.search(prompt) or HARDWARE.search(prompt):
        return None
    if not re.search(r"\b(explain|teach|describe|why|how|what is|what are|tell me about)\b", prompt, re.I):
        return None
    if re.search(r"\b(today|current|latest|now|yesterday|tomorrow|my|our|price|weather|time is it)\b",prompt,re.I):
        return None
    words=re.findall(r"[a-z0-9']+",prompt.lower())
    key=re.sub(r"^(?:(?:hey|hi|hello|professor|please) |(?:can|could|would) you )+", "", " ".join(words))
    version = "v3" if model == MODEL and lesson_system(prompt) else "v2"
    return hashlib.sha256(f"lfm25-8ed2880-lesson-{version} {key}".encode()).hexdigest()


class GeneralTutor:
    def __init__(self, home, model=MODEL, *, local_server=None, sentence_speech=False):
        self.home = Path(home)
        self.model = model
        self.label=model.removesuffix(".gguf")
        self.cache_dir=self.home/("lesson-cache" if model==MODEL else "lesson-cache-fast")
        self.proc = None
        self.local_server = local_server
        self.sentence_speech=sentence_speech
        if local_server:
            self.url = local_server
        self.start_lock=threading.Lock()
        self.prefix_lock=threading.Lock()
        self.prefix_saved=False
        self.lesson_prefixes={}
        self.ordered_snapshot=None
        self.tool_delimiters = None
        self.slot_dir=None
        self.history = []
        self.limited = False
        card_path=Path(__file__).with_name('lessons.json')
        self.lessons=json.loads(card_path.read_text(encoding='utf8'))
        atexit.register(self.close)

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

        if self.slot_dir is not None:
            self.slot_dir.cleanup()
            self.slot_dir=None
        self.prefix_saved=False
        self.lesson_prefixes.clear()
        self.ordered_snapshot=None

    def start(self):
        if self.local_server:
            return
        with self.start_lock:
            self._start()

    def _start(self):
        if self.proc and self.proc.poll() is None:
            return
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        model = self.home/"models"/self.model
        cli = self.home/"bin/llama-b12847/llama-server"
        if self.slot_dir is None:
            ramdisk=Path("/dev/shm")
            self.slot_dir=tempfile.TemporaryDirectory(prefix="tutor-prefix-",dir=ramdisk if ramdisk.is_dir() else None)
        args = [str(cli), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
                "-t", "4", "-tb", "4", "-c", "2048", "-np", "1", "-b", "128", "--no-webui",
                "--poll", "0", "--poll-batch", "0", "--no-warmup", "--slot-save-path", self.slot_dir.name, "--log-disable"]
        with (self.home/"logs/general-tutor.log").open("a") as log:
            self.proc = subprocess.Popen(args, stdout=log, stderr=log)
        deadline = time.monotonic()+75
        while time.monotonic()<deadline and self.proc.poll() is None:
            try:
                with urlopen(self.url+"/health", timeout=1) as response:
                    if response.status == 200:
                        return
            except (URLError, TimeoutError):
                time.sleep(.2)
        self.close()
        raise RuntimeError("The local general tutor could not start. Check logs/general-tutor.log.")

    def post(self,path,body,timeout=45):
        req=Request(self.url+path,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=timeout) as response:return json.load(response)

    def _prime_chat_system(self, system, filename, *, save_system_only=False):
        messages = [dict(role="system", content=system), dict(role="user", content="Hi")]
        rendered = self.post("/apply-template", {"messages": messages})["prompt"]
        end_system = rendered.index(system) + len(system)
        prefixes = [(filename, rendered[:rendered.index("Hi", end_system)])]
        if save_system_only:
            prefixes.insert(0, ("system.bin", rendered[:end_system]))
        for name, prefix in prefixes:
            tokens = self._prompt_tokens(prefix)
            self.post("/completion", dict(prompt=tokens, id_slot=0, n_predict=1, temperature=0, cache_prompt=True))
            saved = self.post("/slots/0?action=save", dict(filename=name))
            if saved.get("n_saved", 0) < len(tokens):
                raise ValueError("Incomplete instructor prefix")

    def prime(self):
        # LFM cannot rewind arbitrary tokens in a previous answer. Start fresh
        # questions from saved system state, including the few vetted lessons.
        with self.prefix_lock:
            self.lesson_prefixes.clear()
            try:
                self.start()
                self._prime_chat_system(SYSTEM, "instructor.bin", save_system_only=True)
                self.prefix_saved = True
            except (OSError, ValueError, RuntimeError) as exc:
                self.prefix_saved = False
                print("Tutor prefix warmup:", str(exc), flush=True)
            if self.model == MODEL:
                for filename, _, _, system in LESSON_PRIMERS:
                    try:
                        self._prime_chat_system(system, filename)
                        self.lesson_prefixes[system] = filename
                    except (OSError, ValueError, RuntimeError) as exc:
                        print("Tutor lesson prefix warmup:", str(exc), flush=True)

    def tool_plan(self, prompt):
        from head_display.tutor_tools import ROUTER, ROUTING_EXAMPLES, TOOL_START, TOOL_END, ToolPlan
        payload,reply = self._native_plan(prompt,ROUTER,ROUTING_EXAMPLES,80)
        return ToolPlan.from_native_call(payload) if payload is not None else ToolPlan.speech(reply)

    def ordered_plan(self, prompt):
        from head_display.tutor_tools import OrderedPlan,parse_ordered
        start,end,request=self._ordered_request(prompt,160)
        reply=self.post("/completion",request,timeout=90)
        payload,reply=self._native_reply(reply["tokens"],reply["content"],reply.get("stop_type"),start,end)
        return parse_ordered(payload) if payload is not None else OrderedPlan((),reply)

    def offline_matrix_plan(self, prompt):
        from head_display.tutor_tools import TOOL_START, TOOL_END, OrderedPlan, parse_ordered
        system = ("The Uno Q has its LED matrix and MQTT. For an explicit request for these tools, "
                  "return one native ordered tool list. display(text=...) writes the exact requested "
                  "text, and mqtt_ack(topic=..., message=...) sends an explicitly requested acknowledgement "
                  "after the display. If any other action or speech is requested, answer in plain text "
                  "that the laptop is required.")
        examples = [
            ('Type "Ready" on the matrix.', TOOL_START + '[display(text="Ready")]' + TOOL_END),
            ('Show "Go" on the matrix and send "done" on MQTT topic lab.',
             TOOL_START + '[display(text="Go"), mqtt_ack(topic="lab", message="done")]' + TOOL_END),
            ('Display "Go" and wave.', "The laptop is required."),
        ]
        payload, reply = self._native_plan(prompt, system, examples, 96)
        return parse_ordered(payload) if payload is not None else OrderedPlan((), reply)

    def _ordered_request(self,prompt,limit):
        from head_display.tutor_tools import ORDERED_EXAMPLES,ORDERED_ROUTER,TOOL_START,TOOL_END,routing_prompt
        examples=[(q,TOOL_START+a+TOOL_END if a.startswith("[") else a) for q,a in ORDERED_EXAMPLES]
        system=ORDERED_ROUTER
        if self.sentence_speech:
            system+=(" For a spoken explanation, answer from general robotics knowledge. Start with one short, useful "
                     "complete sentence and develop it with other short sentences. Save live readings for device requests.")
        request = routing_prompt(prompt)
        if CLASS_INTRO.fullmatch(prompt.strip()):
            system = ("You're a university robotics professor meeting a student in class. Answer aloud in two "
                      "conversational sentences. Give one specific thing you can teach, then invite them to "
                      "ask a question or see a left-handed wave or a bow. Use words you would actually say aloud.")
            examples = [CLASSROOM_EXAMPLES[0]]
        elif request == prompt and QUESTION.search(prompt) and not asks_for_yaw(prompt):
            # Keep the shared command prefix, then demonstrate how the
            # professor talks. The student stays in the final user message.
            examples.extend(CLASSROOM_EXAMPLES)
            if doubt := TEACHING_DOUBT.fullmatch(prompt.strip().replace("’", "'")):
                lesson = doubt["lesson"]
                request = lesson[0].upper() + lesson[1:] + "."
            subject_request = re.sub(r"\s+(?:in detail|in depth|step by step)[.!?]*$", "", request, flags=re.I)
            if card := self.reviewed(subject_request):
                system = ("You're teaching one student aloud. Retell the supplied explanation in your own "
                          "conversational words. Keep the factual distinctions in the source. "
                          "Use its example and observations. Give one spoken paragraph, about five sentences "
                          "unless the student asks for a specific count. Begin with the explanation.")
                request = "Student: " + request + "\nSource explanation: " + card["reply"]
                examples = []
        return self._native_request(request,system,examples,limit)

    def _prompt_tokens(self,rendered):
        return self.post("/tokenize",dict(content=rendered,add_special=True,parse_special=True))["tokens"]

    def prime_ordered(self):
        """Save the recurrent state at the final shared token before the user prompt."""
        with self.prefix_lock:
            try:
                examples=[self._prompt_tokens(self._ordered_request(marker,1)[2]["prompt"])
                          for marker in ("Zq7C","A13S")]
                prefix=[a for a,_ in takewhile(lambda pair:pair[0]==pair[1],zip(*examples))]
                if len(prefix)<100:
                    return
                version=hashlib.sha256(json.dumps([self.model,prefix]).encode()).hexdigest()[:16]
                filename=f"ordered-{version}.bin"
                try:
                    saved=self.post("/slots/0?action=restore",dict(filename=filename)).get("n_restored")
                except OSError:
                    saved=None
                if saved!=len(prefix):
                    self.post("/completion",dict(prompt=prefix,id_slot=0,n_predict=1,temperature=0,
                                                 cache_prompt=True),timeout=90)
                    saved=self.post("/slots/0?action=save",dict(filename=filename)).get("n_saved")
                if saved==len(prefix):
                    self.ordered_snapshot=(prefix,filename)
            except (OSError,ValueError,RuntimeError,KeyError) as error:
                print("Ordered tutor warmup",str(error),flush=True)

    def _ordered_restore(self,request):
        with self.prefix_lock:
            if not self.ordered_snapshot:
                return request
            prefix,filename=self.ordered_snapshot
            try:
                tokens=self._prompt_tokens(request["prompt"])
                if tokens[:len(prefix)]==prefix:
                    restored=self.post("/slots/0?action=restore",dict(filename=filename))["n_restored"]
                    if restored!=len(prefix):
                        raise ValueError("Incomplete native prompt restore")
                    return dict(request,prompt=tokens,id_slot=0)
            except (OSError,ValueError,KeyError) as error:
                self.ordered_snapshot=None
                print("Ordered tutor restore",str(error),flush=True)
            return request

    def _native_plan(self,prompt,system,examples,limit):
        start,end,request=self._native_request(prompt,system,examples,limit)
        result=self.post("/completion",request,timeout=90)
        return self._native_reply(result["tokens"],result["content"],result.get("stop_type"),start,end)

    def _native_request(self,prompt,system,examples,limit):
        from head_display.tutor_tools import TOOL_START,TOOL_END
        self.start()
        if self.tool_delimiters is None:
            ids = self.post("/tokenize", dict(content=TOOL_START + TOOL_END, parse_special=True))["tokens"]
            if len(ids) != 2 or ids[0] == ids[1]:
                raise ValueError("The tutor model has no native tool delimiters")
            self.tool_delimiters = tuple(ids)
        start, end = self.tool_delimiters
        messages = [dict(role="system", content=system)]
        for example, answer in examples:
            messages.extend((dict(role="user", content=example), dict(role="assistant", content=answer)))
        messages.append(dict(role="user", content=prompt.replace("<|", "< |")))
        rendered = self.post("/apply-template", {"messages": messages})["prompt"]
        return start,end,dict(prompt=rendered,n_predict=limit,temperature=0,return_tokens=True,cache_prompt=True)

    def _native_reply(self,tokens,content,stop,start,end):
        if start not in tokens and end not in tokens:
            # A clipped answer can still establish the route, but should be regenerated for speech.
            reply=content.strip() if stop in ("eos","word") else ""
            return None,reply
        if tokens[0] != start or tokens.count(start) != 1 or tokens.count(end) != 1:
            raise ValueError("Malformed tutor tool delimiters")
        payload = self.post("/detokenize", {"tokens": tokens[1:tokens.index(end)]})["content"]
        return payload,""

    def _ordered_stream_body(self,prompt):
        count=sentence_count(prompt)
        limit=min(768,64*count+16) if count else (360 if DETAIL.search(prompt) else 240)
        start,end,body=self._ordered_request(prompt,max(160,limit))
        body=self._ordered_restore(body)
        return start,end,json.dumps(dict(body,stream=True)).encode()

    def prepare_ordered(self,prompt,preview):
        if preview.closed:
            raise CancelledError()
        start,end,body=self._ordered_stream_body(prompt)
        return (start,end),preview.request(self.url+"/completion",body)

    @contextmanager
    def ordered_stream(self,prompt,prepared=None):
        from head_display.tutor_tools import OrderedPlan,parse_ordered

        self.limited=False
        with ExitStack() as stack:
            response=None
            if prepared is not None:
                stack.callback(prepared.finish_reading)
                if prepared_reply:=prepared.response():
                    (start,end),(_,response)=prepared_reply
            if response is None:
                start,end,body=self._ordered_stream_body(prompt)
                request=Request(self.url+"/completion",data=body,headers={"Content-Type":"application/json"})
                response=stack.enter_context(urlopen(request,timeout=90))
            else:
                prepared.used=True

            def tokens():
                for line in response:
                    if not line.startswith(b"data: "):
                        continue
                    raw=line[6:].strip()
                    if raw==b"[DONE]":
                        break
                    event=json.loads(raw)
                    if event.get("stop"):
                        self.limited=event.get("stop_type")=="limit"
                        return
                    if "error" in event:
                        raise RuntimeError("The native tutor stream returned an error")
                    if event.get("tokens"):
                        yield event["tokens"],event.get("content","")
                raise RuntimeError("The native tutor stream ended before completion")

            events=tokens()
            first=next(events,None)
            if first is None:
                yield OrderedPlan(()),None
            elif first[0][0]==start:
                calls=list(first[0])
                for ids,_ in events:
                    calls.extend(ids)
                payload,_=self._native_reply(calls,"",None,start,end)
                yield parse_ordered(payload),None
            else:
                def speech():
                    from itertools import chain
                    for ids,fragment in chain((first,),events):
                        if start in ids or end in ids:
                            raise ValueError("A tool delimiter followed the beginning of ordinary speech")
                        if fragment:
                            yield fragment

                yield OrderedPlan(()),speech()

    def _chat_body(self,prompt,recent_motion=None,*,cue=None,tool_results=(),narration=False):
        count=sentence_count(prompt)
        system=NARRATION_SYSTEM if narration else SYSTEM
        if asks_about_action(prompt):
            system+=" Define the gesture and describe how the body moves."
            if recent_motion:
                system+=" The robot just demonstrated this movement: "+recent_motion+"."
        if cue:
            system += " Include this exact phrase once at a relevant moment in the answer: "+json.dumps(cue)+"."
        if tool_results:
            system += " Use these observed device results: "+json.dumps(tool_results)+"."
        followup = FOLLOWUP.search(prompt)
        context = self.history[-4:] if followup else []
        if self.model == MODEL and system == SYSTEM and not followup:
            system = lesson_system(prompt) or SYSTEM
        msgs = [dict(role="system",content=system), *context, dict(role="user",content=prompt)]
        data = dict(model="local", messages=msgs, stream=True, temperature=0, cache_prompt=True, max_tokens=min(768,64*count+16) if count else (360 if DETAIL.search(prompt) else 240))
        return system,json.dumps(data).encode()

    def _restore_chat_prefix(self,system):
        with self.prefix_lock:
            filename = self.lesson_prefixes.get(system)
            if filename is None and self.prefix_saved and system.startswith(SYSTEM):
                filename = "instructor.bin" if system == SYSTEM else "system.bin"
            if filename:
                try:
                    self.post("/slots/0?action=restore", dict(filename=filename))
                except (OSError, ValueError) as exc:
                    if self.lesson_prefixes.pop(system, None) is None:
                        self.prefix_saved = False
                    print("Tutor prefix restore:", str(exc), flush=True)

    def prepare_chat(self,prompt,preview):
        if preview.closed:
            raise CancelledError()
        self.start()
        system,body=self._chat_body(prompt)
        self._restore_chat_prefix(system)
        return body,preview.request(self.url+"/v1/chat/completions",body)

    def _chat_fragments(self,stream):
        finished=None
        for raw in stream:
            if not raw.startswith(b"data: "):
                continue
            event=raw[6:].strip()
            if event==b"[DONE]":
                break
            obj=json.loads(event)
            if "error" in obj:
                raise RuntimeError("Local language generation failed.")
            choice=obj["choices"][0]
            finished=choice.get("finish_reason") or finished
            fragment=choice.get("delta",{}).get("content")
            if fragment:
                yield fragment
        if finished not in ("stop","length"):
            raise RuntimeError("The language model disconnected before completing the reply.")
        self.limited=finished=="length"

    def fragments(self,prompt,recent_motion=None,*,cue=None,tool_results=(),prepared=None,cancel=None,
                  narration=False):
        self.start()
        self.limited=False
        system,body=self._chat_body(prompt,recent_motion,cue=cue,tool_results=tool_results,narration=narration)
        if prepared is not None:
            try:
                if prepared_reply:=prepared.response():
                    draft_body,(_,draft)=prepared_reply
                    if draft_body==body:
                        for fragment in self._chat_fragments(draft):
                            if cancel is not None and cancel.is_set():
                                return
                            prepared.used=True
                            yield fragment
                        if prepared.used:
                            return
            except (OSError,HTTPException,RuntimeError,ValueError,KeyError,IndexError,TypeError):
                if prepared.used and (cancel is None or not cancel.is_set()):
                    raise
            finally:
                prepared.finish_reading()
        if cancel is not None and cancel.is_set():
            return
        self.limited=False
        self._restore_chat_prefix(system)
        request=Request(self.url+"/v1/chat/completions",data=body,headers={"Content-Type":"application/json"})
        with urlopen(request,timeout=120) as stream:
            yield from self._chat_fragments(stream)

    # ---- Live mode: one streamed reply with inline tool calls (used by the fine-tuned professor model) ----

    def _live_render(self,prompt):
        messages=[dict(role="system",content=LIVE_SYSTEM),
                  dict(role="user",content=prompt.replace("<|","< |"))]
        return self.post("/apply-template",{"messages":messages})["prompt"]

    def prime_live(self):
        """Save the model state right after the constant system prompt, so each question only pays for its own tokens."""
        with self.prefix_lock:
            try:
                self._ensure_delimiters()
                a,b=(self._prompt_tokens(self._live_render(m)) for m in ("Zq7C","A13S"))
                prefix=[x for x,_ in takewhile(lambda pair:pair[0]==pair[1],zip(a,b))]
                version=hashlib.sha256(json.dumps([self.model,prefix]).encode()).hexdigest()[:16]
                filename=f"live-{version}.bin"
                try:
                    saved=self.post("/slots/0?action=restore",dict(filename=filename)).get("n_restored")
                except OSError:
                    saved=None
                if saved!=len(prefix):
                    self.post("/completion",dict(prompt=prefix,id_slot=0,n_predict=1,temperature=0,cache_prompt=True),timeout=120)
                    saved=self.post("/slots/0?action=save",dict(filename=filename)).get("n_saved")
                self.live_snapshot=(prefix,filename) if saved==len(prefix) else None
            except (OSError,ValueError,RuntimeError,KeyError) as error:
                self.live_snapshot=None
                print("Live tutor warmup",str(error),flush=True)

    def _ensure_delimiters(self):
        from head_display.tutor_tools import TOOL_START,TOOL_END
        if self.tool_delimiters is None:
            ids=self.post("/tokenize",dict(content=TOOL_START+TOOL_END,parse_special=True))["tokens"]
            if len(ids)!=2 or ids[0]==ids[1]:
                raise ValueError("The tutor model has no native tool delimiters")
            self.tool_delimiters=tuple(ids)
        return self.tool_delimiters

    def _live_body(self,prompt):
        rendered=self._live_render(prompt)
        body=dict(prompt=rendered,n_predict=LIVE_MAX_TOKENS,temperature=LIVE_TEMPERATURE,top_p=.9,
                  return_tokens=True,cache_prompt=True,stream=True)
        snapshot=getattr(self,"live_snapshot",None)
        if snapshot:
            prefix,filename=snapshot
            with self.prefix_lock:
                try:
                    tokens=self._prompt_tokens(rendered)
                    if tokens[:len(prefix)]==prefix:
                        if self.post("/slots/0?action=restore",dict(filename=filename))["n_restored"]==len(prefix):
                            body.update(prompt=tokens,id_slot=0)
                except (OSError,ValueError,KeyError) as error:
                    self.live_snapshot=None
                    print("Live tutor restore",str(error),flush=True)
        return body

    def live_stream(self,prompt,cancel=None):
        """Yield ("text", fragment) and ("call", ToolCall) events in the order the model produces them.

        Tool calls arrive between Liquid's native delimiters anywhere in the reply, so an action can be placed
        in the middle of an explanation. Malformed calls are dropped and reported as ("error", message).
        """
        from head_display.tutor_tools import parse_live
        self.start()
        self.limited=False
        start,end=self._ensure_delimiters()
        body=self._live_body(prompt)
        request=Request(self.url+"/completion",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
        self.last_live=dict(prompt=prompt,started=time.monotonic(),first_token_s=None,tokens=0,calls=[])
        inside=None
        with urlopen(request,timeout=120) as response:
            for line in response:
                if cancel is not None and cancel.is_set():
                    return
                if not line.startswith(b"data: "):
                    continue
                raw=line[6:].strip()
                if raw==b"[DONE]":
                    break
                event=json.loads(raw)
                if "error" in event:
                    raise RuntimeError("The tutor stream returned an error")
                ids=event.get("tokens") or []
                content=event.get("content","")
                if ids and self.last_live["first_token_s"] is None:
                    self.last_live["first_token_s"]=round(time.monotonic()-self.last_live["started"],3)
                self.last_live["tokens"]+=len(ids)
                for token in ids:
                    if token==start:
                        inside=[]
                    elif token==end and inside is not None:
                        payload="".join(inside)
                        inside=None
                        try:
                            plan=parse_live(payload)
                        except ValueError as error:
                            yield "error",f"{error}: {payload[:120]}"
                            continue
                        for call in plan.calls:
                            self.last_live["calls"].append(dict(name=call.name,arguments=call.arguments))
                            yield "call",call
                # Streamed events carry one token each; a delimiter event's text is never speech.
                if not (start in ids or end in ids):
                    if inside is not None:
                        inside.append(content)
                    elif content:
                        yield "text",content
                if event.get("stop"):
                    self.limited=event.get("stop_type")=="limit"
                    break
        self.last_live["total_s"]=round(time.monotonic()-self.last_live["started"],3)

    def reviewed(self,prompt):
        text=" ".join(re.findall(r"[a-z0-9']+",prompt.lower()))
        subject=re.sub(r"^(?:(?:hey|hi|hello|professor|please) |(?:can|could|would) you )*", "", text)
        subject=re.sub(r"^(?:explain|what is|what's|tell me about|teach me about|teach me|describe|how does) ", "", subject)
        subject=re.sub(r" (?:to me|for me|please|work)$","",subject)
        return next((card for card in self.lessons if subject in card["aliases"]),None)

    def recall(self, prompt):
        key=lesson_key(prompt, self.model)
        if key:
            try:
                data=json.loads((self.cache_dir/(key+".json")).read_text())
                if data.get("key")==key and isinstance(data.get("reply"),str) and data["reply"].strip():
                    return data["reply"]
            except (OSError,ValueError):
                pass
        return None

    def remember(self, prompt, reply):
        key=lesson_key(prompt, self.model)
        if key:
            folder=self.cache_dir
            folder.mkdir(exist_ok=True)
            path=folder/(key+".json")
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(key=key,reply=reply),ensure_ascii=False),encoding="utf8")
            tmp.replace(path)
        self.history = [*self.history[-2:], dict(role="user",content=prompt), dict(role="assistant",content=reply)]

