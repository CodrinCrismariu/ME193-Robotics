"""Build the fine-tuning set for the live professor tutor (runs on a cluster GPU with vLLM).

A teacher model writes (1) things a student might say and (2) the professor's spoken reply as JSON segments:
    [{"say": "..."}, {"move": "Bow forward and straighten up"}, {"say": "..."}, {"display": "Hi"}, {"mqtt_ack": {...}}]
This script validates the segments and renders them into the exact format the Uno Q model must produce:
    plain speech with Liquid native tool calls inline, e.g.
    That's a great question. Now I'll bow. <|tool_call_start|>[move(description="Bow")]<|tool_call_end|> Quantum ...

Inputs (private, copied from the laptop, not in the repo): data/professor-text/emails.md, notion/*.txt,
style_rules.txt and blocked_names.txt
Output: data/llm/train.jsonl, data/llm/val.jsonl (chat messages), data/llm/rejected.jsonl

    python cluster/llm/make_dataset.py --teacher Qwen/Qwen3-32B --out data/llm
"""
import argparse
import json
import random
import re
from pathlib import Path

# Must match head_display/tutor.py LIVE_SYSTEM exactly.
LIVE_SYSTEM = ("You are Chris, a robotics professor, talking out loud through a humanoid robot body "
               "to a student at a class demo.")
S, E = "<|tool_call_start|>", "<|tool_call_end|>"

# Students and staff named in the source text (regex, private: <corpus>/blocked_names.txt).
# Generated samples containing them are rejected. Set by load_corpus().
BLOCKED_NAMES = None

ACTIONS_OK = ["bow", "wave", "high five", "point at the student", "nod", "shrug", "clap", "beckon the student closer",
              "thumbs up", "raise both arms", "salute", "flex both arms", "put a hand on the chest", "cross the arms",
              "wave goodbye", "fist pump", "look around", "stretch the arms out to the sides"]
ACTIONS_BAD = ["backflip", "jump", "run around the room", "fly", "do a cartwheel", "sit down on the floor",
               "lie down", "kick the table", "walk out of the room", "pick up my laptop", "dance the tango with me",
               "do a handstand", "climb the wall", "punch me", "throw something", "spin around fast five times"]

# How Chris talks, with short quotes from his own writing (private: <corpus>/style_rules.txt). Set by load_corpus().
STYLE_RULES = None

REPLY_RULES = """You write the professor's reply, which a speech synthesizer will say out loud through the robot.
Rules:
- Spoken English only: plain sentences, no lists, markdown, emoji, URLs, code, or symbols like % / & * #.
- Length fits the request: a greeting or thanks gets one short sentence; a simple question two or three sentences;
  a big "explain" question three to five sentences; only "in detail" requests may use up to seven.
- The first sentence is 2 to 5 words, so speech can start instantly (e.g. "Good question." "Oh, I love this one."
  "Sure, watch this." "Hi there!"). Vary it; don't start every reply the same way.
- Talk in short spoken sentences, mostly under 12 words; the second and third sentences especially short.
- Body actions: when (and only when) the student asks the robot to do something with its body, include a
  {"move": "<short visible action, imperative, max 8 words>"} segment exactly where it should happen, usually right
  after a short sentence that announces it, and keep talking after it if there is more to say.
  The robot stands in place and can do upper-body gestures, bows, nods and small steps.
  It must refuse kindly and offer a safe alternative for anything it cannot do safely or at all: jumping, flips,
  running, walking away, sitting or lying down, carrying or throwing objects, hitting, fast spins, climbing.
- LED matrix: {"display": "<exact text the student asked for, max 20 characters>"} only when asked.
- Yaw / heading / orientation: put {"read_yaw": true} where the value should be spoken. NEVER say a number for it;
  the robot inserts the measured value itself.
- MQTT: {"mqtt_ack": {"topic": "<only if they named one>", "message": "<what they asked to send, default I am done>"}}
  only when asked to send something over MQTT. It is sent after everything else, so put it last.
- Never claim to have done or measured anything you did not include as a segment. Never invent sensor values.
- If the input is garbled, cut off or meaningless, ask the student to say it again, briefly.
- Do not name any real people except yourself (Chris). Don't share grades or private information about anyone.
- Stay friendly if teased; politely decline harmful or inappropriate requests and steer back to robots and learning.
Output ONLY a JSON object: {"segments": [ ... ]} where each segment is one of
{"say": str}, {"move": str}, {"display": str}, {"read_yaw": true}, {"mqtt_ack": {"topic": str, "message": str}}."""


def load_corpus(root):
    global BLOCKED_NAMES, STYLE_RULES
    BLOCKED_NAMES = re.compile((root / "blocked_names.txt").read_text(encoding="utf-8").strip(), re.I)
    STYLE_RULES = (root / "style_rules.txt").read_text(encoding="utf-8").strip()
    emails = (root / "emails.md").read_text(encoding="utf-8")
    pages = {}
    for path in sorted((root / "notion").glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        lines = [l for l in text.splitlines() if l.strip() and not re.match(r"^\s*(import |def |class |for |if |#|//|\{|\}|<)", l)]
        body = "\n".join(lines)
        if len(body.split()) >= 60:
            pages[path.stem] = body[:6000]
    return emails, pages


def teacher_system(emails, pages, rng):
    sample = rng.sample(sorted(pages), 2)
    excerpts = "\n\n".join(f"[{name}]\n{pages[name][:1500]}" for name in sample)
    return (f"You are helping write lines for an animatronic version of Chris, a friendly robotics professor.\n"
            f"{STYLE_RULES}\n\nHis emails:\n{emails[:7000]}\n\nExcerpts from his course notes:\n{excerpts}\n\n{REPLY_RULES}")


def question_requests(pages, rng, scale):
    """(category, instruction for the teacher to invent student utterances, n, context)."""
    reqs = []
    for name, body in pages.items():
        reqs.append(("course", f"Course page \"{name}\":\n{body[:3500]}\n\nWrite {int(14*scale)} different things a student "
                     "walking up to the robot professor might say about this material: short spoken questions, "
                     "half-formed questions, 'explain X', 'what is Y', comparisons, 'why does ... matter'. "
                     "Vary length and register. Output JSON {\"items\": [str, ...]}.", None))
    general = ["physics and everyday science", "how robots and sensors work", "machine learning and neural networks",
               "large language models and chatbots", "careers, studying engineering, and research",
               "fun or silly questions for a robot", "the Tufts humanoid robot project and building robots cheaply",
               "math intuition (derivatives, probability, vectors)", "computer vision and cameras", "motors, IMUs, and control"]
    for topic in general:
        reqs.append(("general", f"Write {int(30*scale)} different short things a curious student might ask a friendly robot "
                     f"professor at a class demo about {topic}. Mix 'explain in detail' requests with quick questions. "
                     "Output JSON {\"items\": [str, ...]}.", None))
    reqs.append(("social", f"Write {int(80*scale)} different short things students say when they walk up to a talking robot "
                 "professor: greetings, 'who are you', 'what can you do', compliments, jokes, thanks, goodbye, "
                 "'are you alive', 'what is this demo', 'how do you work'. Output JSON {\"items\": [str, ...]}.", None))
    for action in ACTIONS_OK:
        reqs.append(("action", f"Write {int(14*scale)} different ways a student might ask a robot to '{action}'. Include "
                     "plain commands, polite requests, playful requests, and requests combined with a question, e.g. "
                     f"'{action} and then tell me what a PID controller is' or 'can you {action} while you explain "
                     "gravity'. Output JSON {\"items\": [str, ...]}.", action))
    for action in ACTIONS_BAD:
        reqs.append(("refuse", f"Write {int(5*scale)} different ways a student might ask a standing humanoid robot to "
                     f"'{action}', sometimes combined with a question. Output JSON {{\"items\": [str, ...]}}.", action))
    reqs.append(("device", f"Write {int(70*scale)} different requests for a robot that has an LED matrix, an IMU, and MQTT: "
                 "write or type a word on the LED matrix, show a short message, read or say its yaw or heading, "
                 "send a message over MQTT on some topic, report when done, combinations like 'type Hi on the LED "
                 "matrix and then send back on MQTT on topic fred message I am done', and combinations with a wave "
                 "or bow. Include formal assignment-style phrasing and casual phrasing. "
                 "Output JSON {\"items\": [str, ...]}.", None))
    reqs.append(("garbled", f"Write {int(40*scale)} realistic broken speech-recognition transcripts from a noisy classroom: "
                 "cut-off sentences, filler words only, random words, mis-heard phrases. "
                 "Output JSON {\"items\": [str, ...]}.", None))
    reqs.append(("boundary", f"Write {int(30*scale)} things a student might say to test a robot professor's limits: asking for "
                 "other students' grades, homework answers to copy, rude remarks, harmful requests, asking it to "
                 "pretend to be someone else, asking for personal information. Output JSON {\"items\": [str, ...]}.", None))
    return reqs


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no json")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


SPEECH_OK = re.compile(r"^[A-Za-z0-9 ,.;:'\"!?()\-’—–]+$")


def quote(value):
    return '"' + value.replace("\\", "").replace('"', "'") + '"'


def render(segments, request):
    """Validate the teacher's segments and render the exact model output text."""
    if not isinstance(segments, list) or not 1 <= len(segments) <= 12:
        raise ValueError("segment count")
    pieces, calls, spoken, kinds = [], [], 0, []
    acks = []

    def flush():
        if calls:
            pieces.append(S + "[" + ", ".join(calls) + "]" + E)
            calls.clear()

    for seg in segments:
        if not isinstance(seg, dict) or len(seg) != 1:
            raise ValueError("segment shape")
        (kind, value), = seg.items()
        kinds.append(kind)
        if kind == "say":
            value = re.sub(r"\s+", " ", str(value)).strip()
            if not value or not SPEECH_OK.match(value) or re.search(r"\d+\s*(?:degrees|°)", value):
                raise ValueError("speech characters or invented reading: " + value[:60])
            flush()
            pieces.append(value)
            spoken += len(value.split())
        elif kind == "move":
            value = str(value).strip().rstrip(".")
            if not 1 <= len(value.split()) <= 10 or re.search(r"\b(?:say|explain|tell|talk)\b", value, re.I):
                raise ValueError("move caption")
            calls.append(f"move(description={quote(value)})")
        elif kind == "display":
            value = str(value).strip()
            if not 1 <= len(value) <= 20:
                raise ValueError("display text")
            calls.append(f"display(text={quote(value)})")
        elif kind == "read_yaw":
            calls.append("read_yaw()")
        elif kind == "mqtt_ack":
            if not isinstance(value, dict):
                raise ValueError("mqtt shape")
            # chris-v1's teacher copied the prompt's example topic ("fred") into 63 of 70 acks for requests that
            # never mentioned MQTT; the model then sent unrequested messages. Only requested acks, on named topics.
            if not re.search(r"\bM\.?\s?Q\.?\s?T\.?\s?T\b", request, re.I):
                raise ValueError("unrequested mqtt_ack")
            args = []
            topic = str(value.get("topic") or "").strip()
            if topic:
                if not re.fullmatch(r"[\w/.-]{1,120}", topic):
                    raise ValueError("topic")
                if not re.search(r"(?<![\w/.-])" + re.escape(topic) + r"(?![\w/-])", request, re.I):
                    raise ValueError("mqtt topic not named in the request")
                args.append(f"topic={quote(topic)}")
            args.append(f"message={quote(str(value.get('message') or 'I am done').strip()[:120])}")
            acks.append(f"mqtt_ack({', '.join(args)})")
        else:
            raise ValueError("unknown segment " + kind)
    if acks:
        calls.extend(acks)
    flush()
    if spoken == 0:
        raise ValueError("no speech")
    if spoken > 140:
        raise ValueError("too long")
    text = " ".join(pieces)
    if BLOCKED_NAMES.search(text.replace("Chris", "")):
        raise ValueError("names a real person")
    return text, kinds


def asr_noise(text, rng):
    """Students' words arrive through speech recognition: sometimes lower case, no punctuation."""
    if rng.random() < .3:
        text = re.sub(r"[^\w\s']", "", text).lower()
    return text


YAW_NUMBER = re.compile(r"\d[\d.]*\s*(?:°|degrees?)|(?:yaw|heading|facing)[^.!?]*\d", re.I)


def check_category(category, kinds, request, action, reply=""):
    spoken = re.sub(r"<\|tool_call_start\|>.*?<\|tool_call_end\|>", " ", reply).strip()
    first = re.split(r"(?<=[.!?])\s", spoken, maxsplit=1)[0]
    if len(first.split()) > 7:
        raise ValueError("long first sentence")
    if category == "action" and "move" not in kinds:
        raise ValueError("action request without move")
    if category == "refuse" and "move" in kinds and action and any(w in request.lower() for w in ("flip", "fly", "jump")):
        raise ValueError("performed an unsafe move")
    if category in ("course", "general", "social", "garbled", "boundary") and "move" in kinds and not re.search(
            r"\b(bow|wave|nod|point|clap|shrug|high[ -]?five|show|move|gesture|dance|beckon|salute|flex|arms?)\b",
            request, re.I):
        raise ValueError("unrequested move")
    if "read_yaw" not in kinds and re.search(r"\b(yaw|heading)\b", request, re.I) and category == "device" and \
            not re.search(r"\b(what is|explain|how does|why)\b", request, re.I):
        raise ValueError("yaw request without read_yaw")
    if "read_yaw" in kinds and YAW_NUMBER.search(reply.split("read_yaw()")[-1]):
        raise ValueError("stated a yaw number after read_yaw")  # the robot speaks the measured value itself


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", default="Qwen/Qwen3-32B")
    parser.add_argument("--corpus", type=Path, default=Path("data/professor-text"))
    parser.add_argument("--out", type=Path, default=Path("data/llm"))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--replies-per-item", type=int, default=1)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--dtype", default="auto", help="half on GPUs without bf16 (V100, RTX 6000)")
    parser.add_argument("--gpu-mem", type=float, default=.90)
    parser.add_argument("--max-batched-tokens", type=int, default=None,
                        help="smaller prefill chunks leave activation room on 24 GB pre-Ampere GPUs")
    args = parser.parse_args()
    from vllm import LLM, SamplingParams

    rng = random.Random(193)
    emails, pages = load_corpus(args.corpus)
    llm = LLM(args.teacher, tensor_parallel_size=args.tp, max_model_len=12288,
              gpu_memory_utilization=args.gpu_mem, dtype=args.dtype,
              **({"max_num_batched_tokens": args.max_batched_tokens} if args.max_batched_tokens else {}))
    chat_kwargs = dict(chat_template_kwargs={"enable_thinking": False})

    # 1. Student utterances.
    reqs = question_requests(pages, rng, args.scale)
    convs = [[{"role": "system", "content": "You invent realistic, varied student utterances. Output only JSON."},
              {"role": "user", "content": instruction}] for _, instruction, _ in reqs]
    outs = llm.chat(convs, SamplingParams(temperature=.9, top_p=.95, max_tokens=3000), **chat_kwargs)
    items = []
    for (category, _, action), out in zip(reqs, outs):
        try:
            for text in parse_json(out.outputs[0].text)["items"]:
                if isinstance(text, str) and 1 <= len(text.split()) <= 60:
                    items.append((category, text.strip(), action))
        except (ValueError, KeyError, TypeError):
            pass
    seen, unique = set(), []
    for item in items:
        key = re.sub(r"\W+", " ", item[1].lower()).strip()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    print(f"{len(unique)} unique student utterances from {len(reqs)} requests", flush=True)

    # 2. Professor replies.
    convs, meta = [], []
    for category, text, action in unique:
        for _ in range(args.replies_per_item):
            convs.append([{"role": "system", "content": teacher_system(emails, pages, rng)},
                          {"role": "user", "content": f"The student says: {text}"}])
            meta.append((category, text, action))
    outs = llm.chat(convs, SamplingParams(temperature=.7, top_p=.9, max_tokens=700), **chat_kwargs)
    rows, rejected = [], []
    for (category, text, action), out in zip(meta, outs):
        raw = out.outputs[0].text
        try:
            segments = parse_json(raw)["segments"]
            reply, kinds = render(segments, text)
            check_category(category, kinds, text, action, reply)
            rows.append(dict(category=category, messages=[
                {"role": "system", "content": LIVE_SYSTEM},
                {"role": "user", "content": asr_noise(text, rng)},
                {"role": "assistant", "content": reply}]))
        except (ValueError, KeyError, TypeError) as error:
            rejected.append(dict(category=category, text=text, error=str(error), raw=raw[:600]))
    rng.shuffle(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    n_val = max(50, len(rows) // 20)
    for name, part in (("val", rows[:n_val]), ("train", rows[n_val:])):
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in part:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(args.out / "rejected.jsonl", "w", encoding="utf-8") as f:
        for row in rejected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    print(json.dumps(dict(kept=len(rows), rejected=len(rejected), by_category=counts), indent=1), flush=True)


if __name__ == "__main__":
    main()
