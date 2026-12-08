"""Live conversational turn: one streamed reply whose inline tool calls run while the professor keeps talking.

Example reply from the tutor (Uno Q):
    That's a great question. Now I will bow. <|tool_call_start|>[move(description="Bow")]<|tool_call_end|>
    Quantum dynamics describes how ...

The text streams into the voice and co-speech pipeline phrase by phrase. A `move` call is generated on the laptop
right away. If the request asked for it during speech ("bow while you explain"), it starts as soon as it is
ready; otherwise ("bow and then explain") the reply pauses after the words before the call and
continues once the action ends. The body then hands back to
co-speech motion. `display` runs immediately, `read_yaw` is spoken in place, `mqtt_ack` is sent when everything
else has finished.
"""
from concurrent.futures import ThreadPoolExecutor, wait
import os
import re
import threading
import time
from uuid import uuid4

from head_display.kimodo_turn import segmented_speech
from head_display.phrases import FLUSH


class LiveActions:
    """Prepare and start body actions in order, each anchored to a word position in the reply."""

    def __init__(self, app, log):
        self.app = app
        self.bridge = app.kimodo
        self.log = log
        self.stream = None
        self.ready = threading.Condition()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-action")
        self.futures = []
        self.cancelled = threading.Event()

    def attach(self, stream):
        with self.ready:
            self.stream = stream
            self.ready.notify_all()

    def request(self, description, anchor_words, sequential=False):
        timing = {}  # "ends_at": monotonic time the action is planned to end, once it starts
        future = self.worker.submit(self._run, description, anchor_words, sequential, timing)
        future.timing = timing
        self.futures.append(future)
        return future

    def wait_until_nearly_done(self, future, lead=3., timeout=40):
        """Block until `lead` seconds before the action's planned end (or it finished, failed or the turn ended),
        so the next phrase is synthesized while the body completes the movement; the stream's `hold_until` keeps
        its playback from starting before the end."""
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline and not self.cancelled.is_set():
            if self.stream is not None and self.stream.cancel.is_set():
                return
            if "ends_at" in future.timing and time.monotonic() >= future.timing["ends_at"] - lead:
                return
            wait([future], timeout=.1)

    def _start_time(self, anchor_words, sequential=False):
        """Monotonic time at which the professor reaches `anchor_words`; None if the turn ended first.

        Sequential actions start when every word before the call has been played (the reply waits for them)."""
        with self.ready:
            self.ready.wait_for(lambda: self.stream is not None or self.cancelled.is_set(), timeout=30)
        stream = self.stream
        if stream is None:
            return None
        settled = None
        with stream.cv:
            while sequential and not (stream.cancel.is_set() or self.cancelled.is_set()):
                parts = stream.parts
                all_started = len(stream.word_offsets) == len(parts) == len(stream.starts)
                spoken = sum(len(p["text"].split()) for p in parts)
                settled = (settled or time.monotonic()) if all_started else None
                # The word count can differ slightly after phrase cleanup; a settled queue is enough after 1.5 s.
                if all_started and (spoken >= anchor_words or time.monotonic() - settled > 1.5):
                    return stream.starts[-1] + parts[-1]["seconds"] if parts else time.monotonic()
                stream.cv.wait(.1)
            while not (stream.cancel.is_set() or self.cancelled.is_set()):
                offsets = stream.word_offsets
                index = next((i for i, w in enumerate(offsets) if w >= anchor_words), None)
                if index is not None and len(stream.starts) > index:
                    return stream.starts[index]
                if index is None and (stream.text_done or stream.complete):
                    # The action was the last thing in the reply: start it as the final phrase ends.
                    if stream.starts and len(stream.starts) == len(stream.parts):
                        return stream.starts[-1] + stream.parts[-1]["seconds"]
                    if not stream.parts:
                        return time.monotonic()
                stream.cv.wait(.1)
        return None

    def _run(self, description, anchor_words, sequential=False, timing=None):
        timing = {} if timing is None else timing
        ident = uuid4().hex
        entry = dict(description=description, anchor_words=anchor_words, id=ident,
                     timing="sequential" if sequential else "during speech")
        self.log.append(entry)
        began = time.monotonic()
        try:
            self.app.update(f"generating motion: {description}")
            record = self.bridge.prepare(ident, dict(description=description))
            entry.update(generate_s=round(time.monotonic() - began, 3), event_s=record.get("event_s"),
                         worker_s=round((record.get("worker") or {}).get("seconds", 0.), 3), seconds=record.get("seconds"),
                         unconfirmed=record.get("unconfirmed"))
            if record.get("unconfirmed"):
                raise ValueError("motion check failed: " + ", ".join(record["unconfirmed"]))
            if sequential:
                start = self._start_time(anchor_words, True)
            else:
                # Asked for during speech: start as soon as it is ready. Generation already puts it after the call's
                # words, and the tutor sometimes places the call at the very end of its reply.
                start = None
            if start is None:
                start = time.monotonic()
            if record.get("seconds"):
                timing["ends_at"] = max(start, time.monotonic()) + record["seconds"]
                if sequential and self.stream is not None:
                    # The reply resumes as the body reaches its final stationary 0.3 s.
                    with self.stream.cv:
                        self.stream.hold_until = timing["ends_at"] - .3
            delay = max(0., start - time.monotonic())
            self.bridge.request("/overlay", dict(turn=ident, delay=min(delay, 5.)), timeout=2)
            entry.update(started_late_s=round(max(0., time.monotonic() - start), 3), delay_s=round(delay, 3), state="playing",
                         start_clock=round(max(start, time.monotonic()) - self.stream.started, 3))
            actual = self.bridge.wait(ident, timeout=30)
            entry.update(state="done", end_clock=round(time.monotonic() - self.stream.started, 3), actual=dict(unconfirmed=actual.get("unconfirmed", []),
                                                   min_pelvis_m=actual.get("min_pelvis_m")))
        except (OSError, ValueError, RuntimeError, TimeoutError) as error:
            entry.update(state="error", error=str(error))

    def finish(self, timeout=40):
        deadline = time.monotonic() + timeout
        for future in self.futures:
            try:
                future.result(timeout=max(.1, deadline - time.monotonic()))
            except Exception:  # Errors are already recorded in the log entry.
                pass
        self.worker.shutdown(wait=False, cancel_futures=True)

    def cancel(self):
        self.cancelled.set()
        with self.ready:
            self.ready.notify_all()


WORD = re.compile(r"\S+")
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")
MARKUP = re.compile(r"[*#_`~|>]+")
LIST_MARK = re.compile(r"(\n)[ \t]*(?:\d{1,2}[.)]|[-•])[ \t]+")
# After read_yaw the measured value is spoken for the model; drop any value the model adds itself.
YAW_CLAIM = re.compile(r"\d[\d.]*\s*(?:°|degrees?)|\b(?:yaw|heading|facing)\b[^.!?]*\d", re.I)
SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")
# "Bow while you explain ..." keeps talking through the action; anything else ("bow and then explain", "bow")
# runs it in sequence: the reply pauses during the action and continues when it ends.
MQTT_WORD = re.compile(r"\bM\.?\s?Q\.?\s?T\.?\s?T\b", re.I)


def spoken_ack(request, call, default_topic):
    """The acknowledgement a spoken turn may send, or None.

    The tutor sometimes adds an unrequested mqtt_ack (e.g. topic "fred") to ordinary spoken answers. A spoken turn
    publishes only when the user said "MQTT", on the topic the user named (default: this instructor's own topic),
    never on one the model made up.
    """
    if not MQTT_WORD.search(request):
        return None
    from head_display.mqtt_service import envelope
    try:
        _, topic, message = envelope(request, default_topic)
    except ValueError:
        return None
    return dict(topic=topic, message=message or call.get("message") or "I am done")


SIMULTANEOUS = re.compile(r"\b(?:while|as you(?:'re| are)?|during|at the same time|simultaneously|meanwhile)\b", re.I)


def actions_during_speech(request):
    return bool(SIMULTANEOUS.search(request or ""))


class YawGuard:
    """Once the measured yaw is spoken, pass text sentence by sentence and drop invented yaw values."""

    def __init__(self):
        self.active = False
        self.held = ""
        self.dropped = []

    def _keep(self, sentence, out):
        (self.dropped if YAW_CLAIM.search(sentence) else out).append(sentence)

    def feed(self, text, final=False):
        if not self.active:
            return text
        self.held += text
        out = []
        while (match := SENTENCE_END.search(self.held)) and (match.end() < len(self.held) or final):
            sentence, self.held = self.held[:match.end()], self.held[match.end():]
            self._keep(sentence, out)
        if final and self.held.strip():
            self._keep(self.held, out)
            self.held = ""
        return "".join(out)


class Spoken:
    """Turn streamed chat text into speakable text: no markdown, list numbers or emoji.

    Text is released only up to the last whitespace so markers split across tokens ("*" + "*") are seen whole.
    """

    def __init__(self):
        self.pending = ""
        self.line_start = True

    def feed(self, text, final=False):
        self.pending += text
        cut = len(self.pending) if final else max(self.pending.rfind(" "), self.pending.rfind("\n")) + 1
        if cut <= 0:
            return ""
        raw, self.pending = self.pending[:cut], self.pending[cut:]
        chunk = LIST_MARK.sub(r"\1", ("\n" if self.line_start else "") + raw)
        if self.line_start:
            chunk = chunk[1:]
        self.line_start = raw.rstrip(" \t").endswith("\n") or (self.line_start and not raw.strip())
        chunk = EMOJI.sub("", MARKUP.sub("", chunk)).replace("\n", " ")
        return re.sub(r"  +", " ", chunk)


def scripted_stream(app, script, tokens_per_s=6.4, first_token_s=.7):
    """Test fixture (INSTRUCTOR_SCRIPTED_TUTOR=1): replay a fixed reply at the Uno's measured pace.

    `script` is a JSON list of strings (spoken text) and objects such as {"move": "Bow"}, {"display": "Hi"},
    {"read_yaw": true} or {"mqtt_ack": {"message": "I am done"}}.
    """
    import json
    from head_display.tutor_tools import ToolCall
    began = time.monotonic()
    app.tutor.last_live = dict(prompt="#script", started=began, first_token_s=first_token_s, tokens=0, calls=[])
    time.sleep(first_token_s)
    for item in json.loads(script):
        if isinstance(item, str):
            for piece in re.findall(r"\S+\s*", item.strip() + " "):
                time.sleep(1.3 / tokens_per_s)  # about 1.3 tokens per English word
                app.tutor.last_live["tokens"] += 1
                yield "text", piece
        else:
            name, value = next(iter(item.items()))
            if name == "request":
                continue  # the user's wording for this test turn (read by run_live), not part of the reply
            args = ({"description": value} if name == "move" else {"text": value} if name == "display"
                    else value if isinstance(value, dict) else {})
            app.tutor.last_live["calls"].append(dict(name=name, arguments=args))
            yield "call", ToolCall(name, args)
    app.tutor.last_live["total_s"] = round(time.monotonic() - began, 3)


def run_live(app, job, started):
    from head_display.telemetry import measured_yaw

    app.update("thinking")
    warmup = app.tutor_warmup
    scripted = os.environ.get("INSTRUCTOR_SCRIPTED_TUTOR") == "1" and job["prompt"].startswith("#script ")
    if warmup and not scripted:
        if getattr(app, "require_tutor_connection", False) and not warmup.done():
            raise RuntimeError("The connection to the Uno Q tutor was interrupted.")
        warmup.result()
    turn = job["id"]
    actions_log, acks, displays, errors = [], [], [], []
    display_jobs = []  # (text, thread, outcome): the matrix must confirm before any MQTT "done"
    actions = LiveActions(app, actions_log)
    words = [0]
    result = dict(state="done", backend="live inline tools", tools=[])
    # Shown live in the page's "under the hood" strip.
    app.live = dict(id=turn, prompt=job["prompt"], source="mqtt" if job.get("dest") else "voice",
                    tools=result["tools"], actions=actions_log, tutor=None, started=time.time())

    spoken_text = Spoken()
    yaw_guard = YawGuard()
    request = job["prompt"]
    if request.startswith("#script "):
        import json
        request = next((i["request"] for i in json.loads(request[8:]) if isinstance(i, dict) and "request" in i), "")
    sequential = not actions_during_speech(request)
    result["action_timing"] = "sequential" if sequential else "during speech"

    def say(text, final=False):
        text = yaw_guard.feed(spoken_text.feed(text, final), final)
        words[0] += len(WORD.findall(text))
        if text:
            app.live["reply"] = app.live.get("reply", "") + text
        return text

    prompt = job["prompt"]
    if os.environ.get("INSTRUCTOR_SCRIPTED_TUTOR") == "1" and prompt.startswith("#script "):
        events = scripted_stream(app, prompt[len("#script "):])
    else:
        events = app.tutor.live_stream(prompt)

    def source():
        for kind, value in events:
            app.live["tutor"] = getattr(app.tutor, "last_live", None)
            if kind == "text":
                text = say(value)
                if text:
                    yield text
                continue
            # A tool call anchors to the words spoken so far, so release any held partial word first.
            text = say("", final=True)
            if text:
                yield text
            if kind == "error":
                errors.append(value)
            elif value.name == "move":
                future = actions.request(value.arguments["description"], words[0], sequential)
                result["tools"].append(dict(name="move", arguments=value.arguments))
                if sequential:
                    # Voice what came before the call, then hold the rest of the reply until the action ends.
                    yield FLUSH
                    actions.wait_until_nearly_done(future)
            elif value.name == "display":
                text = value.arguments["text"]
                displays.append(text)
                outcome = {}

                def show(text=text, outcome=outcome):
                    try:
                        app.matrix(text)
                    except Exception as error:
                        outcome["error"] = str(error)
                shown = threading.Thread(target=show, daemon=True)
                shown.start()
                display_jobs.append((text, shown, outcome))
                result["tools"].append(dict(name="display", arguments=value.arguments))
            elif value.name == "read_yaw":
                yaw = round(measured_yaw(app.telemetry), 1)
                result["yaw_deg"] = yaw
                result["tools"].append(dict(name="read_yaw", value=yaw))
                spoken = f" My yaw is {'minus ' if yaw < 0 else ''}{abs(yaw):.1f} degrees. "
                words[0] += len(WORD.findall(spoken))
                yaw_guard.active = True
                yield spoken
            elif value.name == "mqtt_ack":
                # MQTT jobs carry their own reply topic; spoken turns publish only when asked (see spoken_ack).
                ack = value.arguments if job.get("dest") else spoken_ack(request, value.arguments, app.name)
                if ack is None:
                    result.setdefault("ignored_calls", []).append(dict(name="mqtt_ack", arguments=value.arguments))
                    continue
                acks.append(ack)
                result["tools"].append(dict(name="mqtt_ack", arguments=ack))  # sent after the reply
        text = say("", final=True)
        if text:
            yield text

    def before_finish(stream, done):
        app.update("finishing movement")
        actions.finish()

    app.update("speaking")
    try:
        played, parts, spoken = segmented_speech(app, job, started, source(), turn, False, incremental=True,
                                                 on_stream=actions.attach, before_finish=before_finish)
    finally:
        actions.cancel()
        actions.finish(timeout=1)
    result.update(reply=spoken, parts=parts, playback="confirmed" if played else "cancelled", speech_turn=turn,
                  actions=actions_log, displayed=displays, tutor=getattr(app.tutor, "last_live", None))
    stream = actions.stream
    if stream is not None:
        # Seconds after the command reached the laptop service.
        if stream.starts:
            result["first_audio_s"] = round(stream.starts[0] - started, 3)
        result["timeline"] = list(getattr(stream, "events", []))[:40]
    if errors:
        result["tool_errors"] = errors
    if yaw_guard.dropped:
        result["dropped_yaw_claims"] = yaw_guard.dropped
    if not played:
        result.update(state="cancelled", error="Playback was cancelled")
        return result
    for text, shown, outcome in display_jobs:
        shown.join(40)
        if shown.is_alive() or "error" in outcome:
            result.update(state="error", error=f"The LED matrix did not show {text!r}: {outcome.get('error', 'timed out')}")
    if result.get("state") == "error":
        return result  # the service/board report the error on the reply topic instead of "done"
    if job.get("dest") and "yaw_deg" in result and not acks:
        acks.append({})  # an MQTT command asked for the yaw: send the reading back even if the tutor did not
    for ack in acks:
        topic = job.get("dest") or ack.get("topic") or app.name
        message = job.get("ack") or ack.get("message") or "I am done"
        if "yaw_deg" in result:
            # Return the measured value, never the tutor's placeholder wording ("Yaw value").
            reading = f"Yaw: {result['yaw_deg']:.1f} degrees"
            message = f"{job['ack']} ({reading})" if job.get("ack") else reading
        try:
            if getattr(app, "board_io", None):
                app.board_io.publish(topic, message)
            elif app.broker and app.mqtt_connected:
                app.broker.client.publish(topic, message, qos=1).wait_for_publish(timeout=5)
            else:
                raise RuntimeError("MQTT is disconnected")
            result.setdefault("mqtt_acknowledgements", []).append(dict(topic=topic, message=message))
            # The service/board skip their own completion message when this topic was already acknowledged.
            result["mqtt_acknowledgement"] = dict(topic=topic, message=message)
        except (OSError, ValueError, RuntimeError) as error:
            result.update(state="error", error=f"MQTT acknowledgement failed: {error}")
    failed = [a for a in actions_log if a.get("state") != "done"]
    if failed:
        result["action_errors"] = [dict(description=a["description"], error=a.get("error")) for a in failed]
    return result
