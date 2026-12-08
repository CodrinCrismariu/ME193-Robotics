"""Structured tutor decisions with free text as the motion description."""
import ast
import json
import re
from dataclasses import dataclass, field


TOOL_START = "<|tool_call_start|>"
TOOL_END = "<|tool_call_end|>"
TOOLS = (
    dict(name="move",
         description="Perform a requested G1 body movement. Keep the requested side and sequence. "
                     "If the user also asks for speech, supply a short phrase for the tutor to say at the movement.",
         parameters=dict(type="object", required=["description"], properties={
             "description": dict(type="string"), "cue": dict(type="string")})),
    dict(name="display",
         description="Write the user's requested text on the robot's LED matrix.",
         parameters=dict(type="object", required=["text"], properties={"text": dict(type="string")})),
    dict(name="read_yaw",
         description="Read the robot's current actual yaw from the IMU. Set speak true only if asked to say it aloud.",
         parameters=dict(type="object", properties={"speak": dict(type="boolean")})),
)

ROUTER = (
    "List of tools: " + json.dumps(TOOLS, separators=(",", ":")) + "\n"
    "The tools operate a real robot. The move tool accepts free-form body commands including arm gestures. "
    "Call the matching tool for explicit physical or live measurement requests. "
    "Answer explanatory questions in plain text."
)

ROUTING_EXAMPLES = (
    ("Wave to the class while describing motor torque.",
     TOOL_START + '[move(description="Wave to the class", cue="turning force")]' + TOOL_END),
    ("Turn right, then lift both arms.",
     TOOL_START + '[move(description="Turn right, then lift both arms")]' + TOOL_END),
    ("Say the live yaw reading out loud.",
     TOOL_START + "[read_yaw(speak=True)]" + TOOL_END),
    ("How does a robot know its yaw?", "Encoder or IMU readings help estimate heading."),
)


def _text(value, limit):
    if not isinstance(value, str) or len(value) > limit or not value.strip() or not value.isprintable():
        raise ValueError("Invalid tutor tool text")
    return value.strip()


@dataclass(frozen=True)
class ToolPlan:
    motion: str
    cue: str
    display: str
    read_yaw: bool
    speak: bool
    reply: str = field(default="", compare=False)

    @classmethod
    def speech(cls, reply=""):
        return cls("", "", "", False, True, reply)

    @classmethod
    def from_native_call(cls, content):
        """Read the content between Liquid AI's native tool-call delimiters."""
        if not isinstance(content, str) or len(content) > 768:
            raise ValueError("Invalid tutor tool payload")
        try:
            expression = ast.parse(content.strip(), mode="eval").body
        except (SyntaxError, RecursionError) as exc:
            raise ValueError("Invalid tutor tool syntax") from exc
        if not isinstance(expression, ast.List) or len(expression.elts) != 1:
            raise ValueError("Expected one tutor tool call")
        call = expression.elts[0]
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
            raise ValueError("Invalid tutor tool invocation")
        fields = {}
        for keyword in call.keywords:
            if keyword.arg is None or keyword.arg in fields or not isinstance(keyword.value, ast.Constant):
                raise ValueError("Invalid tutor tool argument")
            fields[keyword.arg] = keyword.value.value
        name = call.func.id
        if name == "move" and "description" in fields and fields.keys() <= {"description", "cue"}:
            motion = _text(fields["description"], 180)
            cue = _text(fields["cue"], 64) if "cue" in fields else ""
            return cls(motion, cue, "", False, bool(cue))
        if name == "display" and fields.keys() == {"text"}:
            return cls("", "", _text(fields["text"], 48), False, False)
        if name == "read_yaw" and fields.keys() <= {"speak"} and type(fields.get("speak", False)) is bool:
            return cls("", "", "", True, fields.get("speak", False))
        raise ValueError("Unknown tutor tool or arguments")

    @classmethod
    def parse(cls, content):
        kind,*fields = (x.strip() for x in content.strip().split("|"))
        limits = {"talk":(),"yaw":(),"say-yaw":(),"led":(48,),"move":(180,),"demo":(64,180)}
        if kind not in limits or len(fields)!=len(limits[kind]) or any(
            not f or len(f)>limit or any(ord(c)<32 for c in f) for f,limit in zip(fields,limits[kind])
        ):
            raise ValueError("Invalid tutor tool request")
        return cls(fields[-1] if kind in ("move","demo") else "",
                   fields[0] if kind=="demo" else "",
                   fields[0] if kind=="led" else "",
                   kind in ("yaw","say-yaw"),kind in ("talk","demo","say-yaw"))


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict


@dataclass(frozen=True)
class OrderedPlan:
    calls: tuple[ToolCall,...]
    reply: str = ""


ORDERED_TOOLS = (
    dict(name="move", description="Carry out explicitly requested G1 body motion. Preserve side and sequence. "
         "Describe visible body motion and preserve any requested movement name or footwork. "
         "Include segments only for multiple ordered motions. "
         "For a movement alone omit speak and cue. Set speak True with a cue only for requested simultaneous speech.",
         parameters=dict(type="object",required=["description"],properties={
             "description":{"type":"string"},"segments":{"type":"array","items":{"type":"string"}},
             "cue":{"type":"string"},"speak":{"type":"boolean"}})),
    TOOLS[1],TOOLS[2],
    dict(name="speak",description="Say the exact words explicitly requested, in order after preceding operations.",
         parameters=dict(type="object",required=["text"],properties={"text":{"type":"string"}})),
    dict(name="mqtt_ack",description="Send the requested MQTT acknowledgement after the other tools succeed.",
         parameters=dict(type="object",properties={"topic":{"type":"string"},"message":{"type":"string"}})),
)

ORDERED_ROUTER = (
    "List of tools: "+json.dumps(ORDERED_TOOLS,separators=(",",":"))+"\n"
    "You control an instructor robot. For a requested action use exactly one native tool-call list in execution order. "
    "Keep the requested side, sequence, text and destination. In the movement description, leave speech and cue words out. "
    "For requested narration, copy any exact cue words. For words requested after a move, add a separate speak call. "
    "Never announce or infer sensor values or claim device completion. Follow the requested answer length. "
    "Answer questions about a capability and instructions that disallow action in plain text. "
    "If a request asks for an action while explaining something, use the move tool even if "
    "the user specifies how many sentences to say. For explanations alone, speak in plain text. "
    "Start with a short complete sentence."
)
ORDERED_EXAMPLES = (
    ("Silently wave with your right hand and then make a small turn.",
     '[move(description="Wave with the right hand, then make a small turn", segments=["Wave with the right hand", "Make a small turn"])]'),
    ("Give a small shrug while explaining motor torque in two sentences.",
     '[move(description="Shrug both shoulders and relax", speak=True)]'),
    ("Raise both palms as you describe solar power. Do it when you say light becomes electricity.",
     '[move(description="Raise both palms together and then lower them", cue="light becomes electricity", speak=True)]'),
    ("Write Ok on the LED matrix and reply DONE on MQTT topic team/receipt.",
     '[display(text="Ok"), mqtt_ack(topic="team/receipt", message="DONE")]'),
    ("Read the current yaw and say it aloud.", '[read_yaw(speak=True)]'),
    ("Describe an LED matrix. Leave the display alone.", "An LED matrix arranges small lights in rows and columns."),
    ("Explain how an IMU measures yaw in two short sentences.",
     "A gyroscope senses rotation around the vertical axis. Integrating its readings over time estimates changes in yaw."),
)


SPOKEN_LENGTH_AFTER_MOTION = re.compile(
    r"(\b(?:while|as)\s+(?:you\s+)?(?:explain|describ|teach)\w*\b[^.!?]*?)"
    r"\s+in\s+(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|[0-9]{1,2})"
    r"\s+(?:(?:short|complete)\s+)?sentences?(?=\s*(?:[.!?]|$))", re.I)


NARRATION_CLAUSE = re.compile(
    r"\b(?:while|as)\s+(?:you\s+)?(?:do it,\s+)?"
    r"(explain(?:ing)?|describ(?:e|ing)|teach(?:ing)?)\s+", re.I)
REQUEST_FOR_EXPLANATION = re.compile(
    r"^(?:what|why|how|when|where|who|explain|describe|teach|talk|tell|compare|don.t|do not)\b",
    re.I)


def spoken_request(prompt):
    """Keep the topic and speech instructions for the narration pass."""
    if clause := NARRATION_CLAUSE.search(prompt):
        verb = clause[1].lower().removesuffix("ing")
        verb = "describe" if verb == "describ" else verb
        return f"{verb.capitalize()} {prompt[clause.end():].strip()}"
    return prompt


def routing_prompt(prompt):
    """Separate a simple movement directive from its simultaneous narration."""
    if any(quote in prompt for quote in ('"', "'", "\u201c", "\u2018")):
        return prompt
    compact = SPOKEN_LENGTH_AFTER_MOTION.sub(r"\1", prompt, count=1)
    clause = NARRATION_CLAUSE.search(compact)
    if not clause or re.search(r"\bthen\b", compact, re.I):
        return compact
    main = compact[:clause.start()].strip(" ,")
    tail = compact[clause.end():].strip().rstrip(".!")
    if re.search(r"[.!?;:]", main) or re.search(r"[.!?;]", tail):
        return compact
    action = re.sub(r"^(?:(?:please|can you|could you|would you)\s+)+","",main,flags=re.I)
    if not action or REQUEST_FOR_EXPLANATION.search(action):
        return compact
    speech = spoken_request(compact).rstrip(".!")
    return f"{action[0].upper()}{action[1:]}. While you do it, {speech[0].lower()}{speech[1:]}."


def _literal(value):
    if isinstance(value,ast.Constant) and type(value.value) in (str,bool):
        return value.value
    if isinstance(value,ast.List) and 1<=len(value.elts)<=4 and all(
            isinstance(x,ast.Constant) and type(x.value) is str for x in value.elts):
        return [x.value for x in value.elts]
    raise ValueError("Tool arguments must be literal text, flags or a list of text")


LIVE_TOOLS = (
    dict(name="move", description="Make the robot body perform a visible action now, while speech continues.",
         parameters=dict(type="object",required=["description"],properties={"description":{"type":"string"}})),
    dict(name="display", description="Write short text on the LED matrix.",
         parameters=dict(type="object",required=["text"],properties={"text":{"type":"string"}})),
    dict(name="read_yaw", description="Read the robot's current yaw from its IMU and say it.",
         parameters=dict(type="object",properties={})),
    dict(name="mqtt_ack", description="Send an MQTT message after everything else is done.",
         parameters=dict(type="object",properties={"topic":{"type":"string"},"message":{"type":"string"}})),
)


def parse_live(content):
    """Parse one inline tool-call list from the live speech stream."""
    return parse_ordered(content, LIVE_TOOLS)


def parse_ordered(content, tools=ORDERED_TOOLS):
    if not isinstance(content,str) or len(content)>2048:
        raise ValueError("Invalid ordered tool payload")
    try:
        node = ast.parse(content.strip(),mode="eval").body
    except (SyntaxError,RecursionError) as exc:
        raise ValueError("Invalid native tool syntax") from exc
    if not isinstance(node,ast.List) or not 1<=len(node.elts)<=5:
        raise ValueError("Expected one to five ordered tool calls")
    definitions = {row["name"]:row["parameters"] for row in tools}
    calls = []
    for entry in node.elts:
        if not isinstance(entry,ast.Call) or not isinstance(entry.func,ast.Name) or entry.args:
            raise ValueError("Invalid native tool invocation")
        name = entry.func.id
        parameters = definitions.get(name)
        if parameters is None:
            raise ValueError(f"Unsupported tool {name}")
        fields = {}
        for keyword in entry.keywords:
            if keyword.arg not in parameters["properties"] or keyword.arg in fields:
                raise ValueError("Unexpected or repeated tool argument")
            fields[keyword.arg] = _literal(keyword.value)
        if any(key not in fields for key in parameters.get("required",())):
            raise ValueError(f"Missing required {name} argument")
        for key,value in fields.items():
            typ = parameters["properties"][key]["type"]
            if typ=="boolean" and type(value) is not bool:
                raise ValueError("Expected a boolean tool flag")
            if typ=="array":
                if not isinstance(value,list):
                    raise ValueError("Expected an ordered list of motion descriptions")
                fields[key] = [_text(x,180) for x in value]
            if typ=="string":
                size = {"description":400,"cue":80,"text":48 if name=="display" else 200,"topic":120,"message":200}.get(key,200)
                fields[key] = _text(value,size)
        if name=="mqtt_ack" and "topic" in fields and not re.fullmatch(r"[\w/.-]{1,120}",fields["topic"]):
            raise ValueError("Invalid MQTT acknowledgement topic")
        calls.append(ToolCall(name,fields))
    if any(call.name=="mqtt_ack" for call in calls[:-1]):
        raise ValueError("An MQTT acknowledgement belongs after the operations")
    return OrderedPlan(tuple(calls))
