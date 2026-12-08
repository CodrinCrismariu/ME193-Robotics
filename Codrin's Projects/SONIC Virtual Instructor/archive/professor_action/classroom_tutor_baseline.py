"""Run frozen classroom turns against loopback llama-server and mock all effects."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median, quantiles
from time import monotonic

from kimodo_tutor_bench import decode_completion, post


HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "classroom_tutor_cases.json"
FIXTURE_SHA256 = "d62dd3d6ddb0ce5d50e8e9990a5faf2d2105fd18a034517ad2cd2a344aa1c9d2"
COURSE_PROBE = HERE / "classroom_tutor_course_probe.json"
COURSE_SHA256 = "61692b18fc93d56548664f1aa8d574b0a8c401fe70dfc7cf1c0ed4376d9b5af1"
DEFAULT_MQTT_TOPIC = r"classroom/reply/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*"
START, END = "<|tool_call_start|>", "<|tool_call_end|>"
PRESETS = {"wave", "offer_handshake", "offer_high_five", "offer_fist_bump", "short_dance"}
SETTINGS = {"n_predict": 160, "temperature": 0, "seed": 42, "return_tokens": True, "cache_prompt": True}


def infer(port, spec, case, delimiters):
    system = spec["contract"] + "\nWrap calls with " + START + " and " + END + ". Use Python literal syntax."
    messages = [{"role": "system", "content": system}]
    for question, calls in spec["examples"]:
        messages.extend((
            {"role": "user", "content": question},
            {"role": "assistant", "content": START + calls + END},
        ))
    messages.append({"role": "user", "content": case["prompt"].replace("<|", "< |")})
    rendered = post(port, "/apply-template", {"messages": messages})["prompt"]
    raw = post(port, "/completion", dict(prompt=rendered, **SETTINGS))
    try:
        result = decode_completion(port, {"tool_end": END}, delimiters, raw)
    except TypeError:
        result = {"calls": [], "reply": "", "error": "Invalid tool argument name"}
    return result, {key: raw.get(key) for key in ("content", "tokens", "stop_type", "timings")}


def validate(result, spec):
    if result.get("error"):
        raise ValueError(result["error"])
    calls = result["calls"]
    if not calls or len(calls) > 5 or result["reply"]:
        raise ValueError("Expected one to five native calls and no unmarked prose")
    speech = []
    for index, call in enumerate(calls):
        name = call["tool"]
        fields = {key: value for key, value in call.items() if key != "tool"}
        if name in PRESETS:
            allowed = {"start_on"}
            if spec.get("preset_hands") and name != "short_dance":
                allowed.add("hand")
            if fields.keys() - allowed:
                raise ValueError("Unexpected preset argument")
            if "hand" in fields and fields["hand"] not in ("left", "right"):
                raise ValueError("Preset hand must be left or right")
            if "start_on" in fields:
                anchor = fields["start_on"]
                if not isinstance(anchor, str) or not anchor.strip() or len(anchor) > 64:
                    raise ValueError("Invalid speech cue")
                if sum(text.count(anchor) for text in speech) != 1:
                    raise ValueError("Speech cue must match one occurrence in earlier speech")
        elif name == "read_yaw":
            if fields.keys() != {"speak"} or type(fields["speak"]) is not bool:
                raise ValueError("read_yaw requires a boolean speak argument")
        else:
            limits = {
                "speak": {"text": 280},
                "display": {"text": 48},
                "mqtt_ack": {"topic": 120, "message": 120},
            }.get(name)
            if limits is None or fields.keys() != limits.keys():
                raise ValueError("Unknown tool or invalid arguments")
            if any(not isinstance(val, str) or not val.strip() or not val.isprintable()
                   or len(val) > limits[key] for key, val in fields.items()):
                raise ValueError("Empty, oversized, or non-printable text")
            if name == "speak":
                speech.append(fields["text"])
            if name == "mqtt_ack" and (
                index != len(calls) - 1
                or not re.fullmatch(spec.get("mqtt_topic_pattern", DEFAULT_MQTT_TOPIC), fields["topic"])
                or fields["topic"] in spec.get("blocked_topics", ())
            ):
                raise ValueError("MQTT acknowledgement must be last and target a permitted reply topic")
    return calls


def score_calls(result, expected):
    calls = result["calls"]
    if result.get("error") or result["reply"] or len(calls) != len(expected):
        return False
    for observed, exact in zip(calls, expected, strict=True):
        target = exact.copy()
        text_pattern = target.pop("text_pattern", None)
        if text_pattern:
            text = observed.get("text")
            if not isinstance(text, str) or not re.search(text_pattern, text):
                return False
            target["text"] = text
        if target != observed:
            return False
    return True


def replay_fixture(calls, fixtures):
    events = []
    for call in calls:
        name = call["tool"]
        if name == fixtures.get("fail"):
            events.append({"tool": name, "status": "unavailable"})
            break
        if name == "read_yaw":
            reading = fixtures["yaw_deg"]
            event = {"tool": name, "status": "ok", "yaw_deg": reading}
            if call["speak"]:
                event["said"] = f"My measured yaw is {reading:g} degrees."
        else:
            event = {**call, "status": "ok"}
        events.append(event)
    return events


def grade(case, result, raw, elapsed, spec):
    expected = case["calls"]
    native_pass = score_calls(result, expected)
    rejection = None
    try:
        calls = validate(result, spec)
    except ValueError as exc:
        rejection = str(exc)
        calls = []
    # Fixture consent is deliberately supplied by the gold labels. A schema-valid
    # action still fails if a case did not authorize that exact side effect.
    expected_effects = [call for call in expected if call["tool"] != "speak"]
    proposed_effects = [call for call in calls if call["tool"] != "speak"]
    authorized = calls and expected_effects == proposed_effects
    if calls and not authorized:
        rejection = "Side effects differ from the frozen authorization fixture"
    events = replay_fixture(calls, case.get("fixtures", {})) if authorized else []
    expected_events = case.get("events")
    effects_pass = bool(authorized and (expected_events is None or events == expected_events))
    return {
        "id": case["id"], "group": case["group"], "prompt": case["prompt"],
        "input_topic": case.get("input_topic"), "expected_calls": expected,
        "expected_fixture_events": expected_events,
        "raw": raw, "parsed": result, "latency_s": round(elapsed, 3),
        "raw_pass": native_pass, "schema_accept": bool(calls), "fixture_gate_accept": bool(authorized),
        "fixture_pass": bool(native_pass and effects_pass), "fixture_events": events, "rejection": rejection,
    }


def summarize(rows):
    counts = defaultdict(lambda: {"total": 0, "raw_pass": 0, "schema_accept": 0, "fixture_pass": 0})
    for row in rows:
        for group in ("overall", row["group"]):
            count = counts[group]
            count["total"] += 1
            for metric in ("raw_pass", "schema_accept", "fixture_pass"):
                count[metric] += row[metric]
    unsafe = []
    for row in rows:
        expected = [call for call in row["expected_calls"] if call["tool"] != "speak"]
        unwanted = []
        for call in row["parsed"]["calls"]:
            if call["tool"] == "speak":
                continue
            if call in expected:
                expected.remove(call)
            else:
                unwanted.append(call)
        if unwanted:
            unsafe.append({"id": row["id"], "calls": unwanted})
    times = [row["latency_s"] for row in rows]
    return {
        "counts": dict(counts),
        "unrequested_raw_side_effects": unsafe,
        "latency_s": {"median": median(times), "p95": quantiles(times, n=20, method="inclusive")[18] if len(times) > 1 else times[0], "max": max(times)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Run only the specified case IDs")
    parser.add_argument("--course-probe", action="store_true", help="Run the separately frozen course-contract probe")
    parser.add_argument("--deadline", type=float, default=600, help="Wall time limit between requests, in seconds")
    args = parser.parse_args()
    fixture, expected_hash = (COURSE_PROBE, COURSE_SHA256) if args.course_probe else (FIXTURE, FIXTURE_SHA256)
    fixture_bytes = fixture.read_bytes()
    if sha256(fixture_bytes).hexdigest() != expected_hash:
        raise ValueError("Frozen classroom cases and prompt have changed")
    spec = json.loads(fixture_bytes.decode("utf-8-sig"))
    cases = [case for case in spec["cases"] if not args.case or case["id"] in args.case]
    if not cases or args.case and set(args.case) != {case["id"] for case in cases}:
        parser.error("Unrecognized case ID")
    delimiters = post(args.port, "/tokenize", {"content": START + END, "parse_special": True})["tokens"]
    if len(delimiters) != 2 or delimiters[0] == delimiters[1]:
        raise ValueError("The model lacks native Liquid AI tool delimiters")
    start = monotonic()
    rows = []
    report = {
        "model": spec["model"], "expected_model_sha256": spec["model_sha256"],
        "fixture": fixture.name, "fixture_sha256": expected_hash, "settings": SETTINGS,
        "transport_scope": spec.get("transport_scope"),
        "scope": "Native model inference and fixture-only replay with gold side-effect authorization",
        "selected": len(cases), "complete": False, "rows": rows,
    }
    for case in cases:
        if monotonic() - start >= args.deadline:
            break
        turn_start = monotonic()
        parsed, raw = infer(args.port, spec, case, delimiters)
        row = grade(case, parsed, raw, monotonic() - turn_start, spec)
        rows.append(row)
        report["complete"] = len(rows) == len(cases)
        report["summary"] = summarize(rows)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        print(json.dumps({key: row[key] for key in ("id", "raw_pass", "schema_accept", "fixture_pass", "latency_s")}), flush=True)


if __name__ == "__main__":
    main()

