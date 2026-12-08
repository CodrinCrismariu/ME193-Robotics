"""Build a private, reproducible corpus for teacher speech. The test set stays out of training."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import requests
from professor_action.voice_curriculum import FACTS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/professor-action"
SEED = [
    "If the encoder reports twelve ticks, what angle did the wheel actually turn?",
    "A camera measures light. An inertial sensor measures something quite different.",
    "Start at zero, wait half a second, and then read the yaw again.",
    "Notice the pause here. The motor keeps turning while the controller waits.",
    "Why would two identical commands produce slightly different joint positions?",
    "The gear ratio is five to one, so the output shaft turns more slowly.",
    "Imagine offering your hand to a classmate. Where does your elbow settle?",
    "We can measure the error before we decide how strongly to correct it.",
    "First check the ground connection, then take another reading.",
    "Which matters more in this experiment, sensor accuracy or repeatability?",
]
TOPICS = ["wheel encoders", "cameras and depth", "inertial sensors", "sample timing",
          "motor drivers", "gears and torque", "human gestures", "feedback control",
          "breadboards", "measurement uncertainty", "coordinate frames", "robot balance",
          "microphones", "quaternions", "image exposure", "calibration", "neural networks",
          "token prediction", "MQTT messages", "LED matrices", "force sensing", "wheel slip",
          "power supplies", "robot simulation", "precision and recall", "distance sensing",
          "data collection", "loop timing", "speech synthesis", "grippers"]
STYLES = ["one direct explanation", "a numerical example with units written as spoken",
          "a question for a student", "a contrast between two observations",
          "two short sentences with a pause", "an instruction with stress on an important word",
          "a response to a plausible misconception", "a prediction the class can test"]
def key(text):
    return hashlib.sha256(re.sub(r"[^a-z0-9 ]", "", text.lower()).encode()).hexdigest()[:14]

def generate(path, count, url, split):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    seen = {r["id"] for r in rows}
    other = DATA / ("voice-test.jsonl" if split == "train" else "voice-lines.jsonl")
    if other.exists():
        seen.update(json.loads(x)["id"] for x in other.read_text(encoding="utf-8").splitlines())
    def add(text, author, topic):
        ident = key(text)
        if ident in seen or not 5 <= len(text.split()) <= 36 or len(rows) >= count:
            return
        row = dict(id=ident, text=text, split=split, author=author, topic=topic)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
        seen.add(ident)
    if split == "train":
        for text, topic in zip(SEED, TOPICS):
            add(text, "Codex GPT-6", topic)
    batch = len(rows) // 8
    while len(rows) < count:
        topic = TOPICS[(batch + (13 if split == "test" else 0)) % len(TOPICS)]
        style = STYLES[(batch // len(TOPICS) + batch * 3 + (2 if split == "test" else 0)) % len(STYLES)]
        prompt = (f"Write eight distinct lines a hands-on engineering professor might actually say about {topic}. "
                  f"Use {style}. Each line must be five to twenty-five words, plain spoken English. "
                  "Write one complete utterance per line. No list labels, speaker names, quotes, or commentary.")
        grounded = split == "train" and len(rows) >= 200
        if grounded:
            keyword,fact=FACTS[batch % len(FACTS)]
            topic=keyword
            mode=("one clear explanation","a check-your-understanding question","an observation from the lab",
                  "a two-sentence answer with a short pause","an instruction for observing the effect",
                  "a comparison the students can test","a correction to a common misunderstanding",
                  "a response to a student who is new to robotics")[(batch//len(FACTS)+batch)%8]
            prompt=(f"Source fact: {fact}\nWrite eight different spoken lines based only on that fact. "
                    f"Use the word {keyword} in each line. Use {mode}. Speak clearly and naturally to one student. "
                    "Use seven to twenty five words per line. Preserve every technical claim and number. "
                    "Do not add metaphors, numbers, brand names, general pep talks, or new facts. "
                    "Give eight standalone lines, one per line, without commentary.")
        result = requests.post(url.rstrip("/")+"/v1/chat/completions", json={
            "model":"local", "messages":[{"role":"user","content":prompt}],
            "temperature":.86, "seed": 901 + batch + 100000*(split == "test"), "max_tokens":490
        },timeout=240).json()
        for line in result["choices"][0]["message"]["content"].splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('\"“”')
            if grounded and (keyword not in line.lower() or re.search(r"\d",line)):
                continue
            if line.endswith((".", "!", "?")) and not re.search(r"^(here are|sure[,!]|professor:)",line,re.I):
                add(line,"Qwen2.5-3B-Instruct-Q4_K_M",topic)
        batch += 1
        print(f"{split}: {len(rows)}/{count}", flush=True)

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count",type=int,default=200)
    ap.add_argument("--split",choices=["train","test"],default="train")
    ap.add_argument("--url",default="http://127.0.0.1:8097")
    a=ap.parse_args()
    generate(DATA/("voice-lines.jsonl" if a.split=="train" else "voice-test.jsonl"),a.count,a.url,a.split)

