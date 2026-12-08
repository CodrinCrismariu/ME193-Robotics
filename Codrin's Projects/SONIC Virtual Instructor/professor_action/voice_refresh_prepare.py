from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
import json
import re

ROOT = Path("data/professor-action")
OUT = ROOT / "voice_refresh"
PROMPTS = """
Which encoder reading would change if I swapped the two motor leads?
Would the little cart drift less if we moved the battery toward the rear axle?
Hold the gyroscope still, then tilt it slowly toward the red tape.
Try two gentle pushes before we make the feedback loop any faster.
Look at the torque limit again. Did it change when the wrist turned?
Can we tell whether the microphone clipped while the fan was running?
Suppose the broker disconnects halfway through the demonstration. What would the robot do?
The accelerometer sees gravity even when the chassis is standing still.
You've got the right idea. Now explain it without using the word calibration.
If the glass is halfway full, would you plan a slower turn around this corner?
Wait a second. The yaw angle just wrapped around instead of jumping physically.
One student logged current in milliamps and the other used amps.
When the two paths cross, give the smaller robot enough room to reverse.
We can compare both traces if the timestamps start on the same edge.
Read the quaternion aloud, and tell me which frame it belongs to.
That was closer. Can you repeat the motion with the other elbow tucked in?
The first matrix changes the coordinates. The second one moves the object.
If the red light blinks twice, leave the gripper open until the message comes back.
Let's hear what surprised you about the motor before we read the graph.
A tiny delay can make a steady-looking system overshoot the target.
Watch the gear beside the marked screw, especially when we change direction.
Why would a missing token matter more at the start of this sentence?
The offset was calibrated on a flat surface over by the window.
Before we shorten the reply, check whether the student's original question got answered.
""".strip().splitlines()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def normalize(text):
    return " ".join(re.findall("[a-z0-9]+", text.lower()))


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def prepare():
    OUT.mkdir(exist_ok=True)
    old = json.loads(Path("checkpoints/piper-articulation/training.json").read_text())
    first = json.loads(Path("checkpoints/piper-speaker/training.json").read_text())
    previously_seen = set(old["candidate_ids"]) | set(first["candidate_ids"])
    manifests = [ROOT / name for name in (
        "voice-lines.jsonl", "voice-test.jsonl", "voice-test-round2.jsonl",
        "voice-transfer-test.jsonl", "accepted-audit.jsonl",
    )]
    known = [row for path in manifests for row in read(path)]
    known_ids = {row["id"] for row in known}
    known_text = set(normalize(row["text"]) for row in known)
    historical_eval = {normalize(row["text"]) for path in manifests[1:4] for row in read(path)}
    rows = []
    max_similarity = 0.
    for text in PROMPTS:
        norm = normalize(text)
        ident = sha256(norm.encode()).hexdigest()[:14]
        similarity = max(SequenceMatcher(None, norm, other).ratio() for other in known_text
                         if .7 <= len(other) / len(norm) <= 1.4)
        if ident in known_ids or similarity >= .84:
            raise ValueError(f"Held-out line overlaps prior text: {text} ({similarity:.3f})")
        max_similarity = max(max_similarity, similarity)
        rows.append(dict(id=ident, text=text, split="test"))
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Evaluation IDs are duplicated")
    selected = []
    seen = set(historical_eval)
    for row in sorted(read(ROOT / "accepted.jsonl"), key=lambda row: (row["word_error"], row["id"])):
        norm = normalize(row["text"])
        if row["split"] != "train" or not row["accepted"] or norm in seen:
            continue
        file = ROOT / "teacher" / f'{row["id"]}.wav'
        if not file.is_file() or not file.with_suffix(".json").is_file():
            continue
        selected.append(row)
        seen.add(norm)
    if len(selected) < 4000 or len({row["id"] for row in selected}) != len(selected):
        raise ValueError("Missing or duplicate accepted recordings")
    write(OUT / "train.jsonl", selected)
    write(OUT / "evaluation.jsonl", rows)
    (OUT / "provenance.json").write_text(json.dumps(dict(
        train_lines=len(selected), expanded_lines=sum(row["id"] not in previously_seen for row in selected),
        hours=sum(row["seconds"] for row in selected)/3600, historical_lines_screened=len(known_text),
        max_evaluation_text_similarity=max_similarity, evaluation_lines=len(rows),
        topics=Counter(row.get("topic", "") for row in selected)), indent=2))
    print((OUT / "provenance.json").read_text(), flush=True)


if __name__ == "__main__":
    prepare()

