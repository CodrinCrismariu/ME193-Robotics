"""Translate an instruction into body-relative target points using a local LFM tutor."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ANCHORS = (
    "head", "torso", "pelvis", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_knee", "right_knee", "left_hip", "right_hip",
)
SYSTEM = """You control a humanoid's spatial motion interface. Interpret the student's instruction as a request directed to the robot. Return one JSON object.
Use route "speak" if the student asks only for words, an explanation, or no physical demonstration. Use route "other_motion" if the student asks the robot to perform a motion without placing its own palm on or near its own body. For either route return just the route field.
Use route "place_hands" if the student asks the robot to position one or both of its palms relative to its own body. Return route, contacts and cue. Each contact contains hand, anchor and offset. Hand is left or right, from the robot's perspective. Anchor is the target landmark, independent of which hand moves. Include exactly one contact for each requested hand. Offset is a 3-number array [x,y,z] of palm-center displacement from the anchor in meters. Positive x is forward, positive y is left, and positive z is up. Estimate realistic distances relative to the named landmark on an adult-sized humanoid. A palm on the surface of a body part goes outside that part's center. Two palms usually occupy different positions.
The head landmark is the center of the head, torso is the center of the chest and pelvis is the center of the hips. Shoulder, elbow, knee and hip joint centers use their left_ or right_ name.
If the user message includes a spoken_response, cue is a short exact phrase from that response naming the action. If no such phrase is supplied, cue is an empty string."""

CONTACT = {
    "type": "object",
    "properties": {
        "hand": {"enum": ["left", "right"]},
        "anchor": {"enum": list(ANCHORS)},
        "offset": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
    },
    "required": ["hand", "anchor", "offset"],
    "additionalProperties": False,
}


def routing_schema(utterance=""):
    reach = {
        "type": "object",
        "properties": {
            "route": {"const": "place_hands"},
            "contacts": {"type": "array", "minItems": 1, "maxItems": 2, "items": CONTACT},
            "cue": {"type": "string"} if utterance else {"const": ""},
        },
        "required": ["route", "contacts", "cue"],
        "additionalProperties": False,
    }
    ordinary = {
        "type": "object",
        "properties": {"route": {"enum": ["speak", "other_motion"]}},
        "required": ["route"],
        "additionalProperties": False,
    }
    return {"oneOf": [ordinary, reach]}


SCHEMA = routing_schema()
PROMPT_SHA256 = hashlib.sha256(SYSTEM.encode()).hexdigest()
SCHEMA_SHA256 = hashlib.sha256(json.dumps(SCHEMA, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass
class SpatialParse:
    goals: dict | None
    raw: str
    error: str | None
    elapsed_seconds: float
    usage: dict
    timings: dict
    finish_reason: str | None


def validate(goals, utterance=""):
    """Validate cross-field invariants the server's JSON grammar cannot express."""
    if not isinstance(goals, dict) or set(goals) != {"mode", "intent", "contacts", "cue"}:
        raise ValueError("Missing or unexpected fields in spatial goals")
    mode, intent, contacts, cue = (goals[key] for key in ("mode", "intent", "contacts", "cue"))
    if not isinstance(contacts, list) or not isinstance(cue, str):
        raise ValueError("Invalid contact or speech cue type")
    if mode == "ordinary":
        if intent not in ("speech", "legacy") or contacts or cue:
            raise ValueError("Ordinary mode requires a legacy or speech intent and empty goals")
        return goals
    if mode != "reach" or intent != "contact" or not 1 <= len(contacts) <= 2:
        raise ValueError("Reach mode requires one or two contacts")
    seen = set()
    for contact in contacts:
        if not isinstance(contact, dict) or set(contact) != {"hand", "anchor", "offset"}:
            raise ValueError("Invalid fields in contact")
        hand, anchor, offset = (contact[key] for key in ("hand", "anchor", "offset"))
        if hand not in ("left", "right") or hand in seen or anchor not in ANCHORS:
            raise ValueError("Invalid or repeated hand or landmark")
        if not isinstance(offset, list) or len(offset) != 3 or any(
            type(x) not in (int, float) or not math.isfinite(x) for x in offset
        ):
            raise ValueError("A contact offset must contain three finite coordinates")
        seen.add(hand)
    if cue and not has_cue(cue, utterance):
        raise ValueError("Speech cue is absent from the actual utterance")
    return goals


def has_cue(cue, utterance):
    words = lambda text: re.findall(r"\w+", text.casefold())
    target, transcript = words(cue), words(utterance)
    return bool(target) and any(transcript[i:i + len(target)] == target for i in range(len(transcript)))


def decode(raw_goals, utterance):
    route = raw_goals.get("route") if isinstance(raw_goals, dict) else None
    if route in ("speak", "other_motion") and set(raw_goals) == {"route"}:
        intent = "speech" if route == "speak" else "legacy"
        return validate(dict(mode="ordinary", intent=intent, contacts=[], cue=""), utterance)
    if route == "place_hands" and set(raw_goals) == {"route", "contacts", "cue"}:
        return validate(dict(mode="reach", intent="contact", contacts=raw_goals["contacts"], cue=raw_goals["cue"]), utterance)
    raise ValueError("Invalid spatial route or unexpected fields")


def request_body(prompt, utterance=""):
    """Use llama-server's chat template and JSON-schema constrained sampling."""
    text = prompt if not utterance else json.dumps({"instruction": prompt, "spoken_response": utterance}, ensure_ascii=False)
    return dict(model="local", messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)],
                stream=False, temperature=0, max_tokens=192, cache_prompt=False,
                response_format={"type": "json_schema", "json_schema": {"name": "spatial_goals", "schema": routing_schema(utterance)}})


def parse_spatial_goals(url, prompt, *, utterance="", timeout=45):
    request = Request(url.rstrip("/") + "/v1/chat/completions",
                      data=json.dumps(request_body(prompt, utterance)).encode(),
                      headers={"Content-Type": "application/json"})
    started = time.monotonic()
    raw, usage, timings, finish = "", {}, {}, None
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode()
        reply = json.loads(raw)
        usage, timings = reply.get("usage", {}), reply.get("timings", {})
        choice = reply["choices"][0]
        finish = choice.get("finish_reason")
        if finish != "stop":
            raise ValueError(f"The model stopped with finish_reason={finish!r}")
        goals = decode(json.loads(choice["message"]["content"]), utterance)
    except HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        return SpatialParse(None, raw, str(exc), time.monotonic() - started, usage, timings, finish)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        return SpatialParse(None, raw, str(exc), time.monotonic() - started, usage, timings, finish)
    return SpatialParse(goals, raw, None, time.monotonic() - started, usage, timings, finish)
