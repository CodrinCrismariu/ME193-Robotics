"""Freeze a new voice test and select clear Qwen examples with varied phrasing."""
import hashlib
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import random
import re
import sys


EVALUATION = """
What would a stereo camera see if we covered the right lens before restarting the robot?
Give the wrist a little room. We can check the encoder again after the arm settles.
Do we know whether the wheel slipped, or are we inferring that from the sound?
The motor pulled forty milliamps at rest. Just watch what happens when it starts to turn.
There are two coordinate frames here. Which one did you use for the quaternion?
I can hear the fan from here, but that doesn't tell me whether the microphone clipped.
The gyroscope gives us a rate. The angle comes from adding up those changes over time.
Right there, at the edge of the table, is where the smaller wheel starts to skid.
Can you walk me through the feedback loop with the proportional gain turned all the way down?
We used the same gear, the same axle, and a battery that was almost flat.
Check the timestamp on that MQTT message before you call it an extra command.
Suppose I rotate the camera upward by fifteen degrees. How would the horizon move in the image?
No rush. Leave the gripper where it is until the yaw reading stops changing.
If the accelerometer is tilted, some of gravity shows up along the sideways axis.
The red trace is current, the blue trace is speed, and the dotted line is our target.
That result makes sense once you account for torque at the joint instead of force at the hand.
Look closely at the LED matrix. The outer columns light up before the middle.
What was the first clue that the sensor cable had come loose?
Three point two newtons sounds reasonable. Let's check which direction that force was measured.
We can make the reply more useful by giving one short example and leaving a pause before the conclusion.
""".strip().splitlines()

TECHNICAL = re.compile(
    r"\b(encoder|gyroscope|accelerometer|quaternion|torque|yaw|mqtt|matrix|milliamps?|ster(?:eo|oscopy)|"
    r"disparity|feedback|motor|coordinate|calibrat\w*|timestamp)\b", re.I)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def write(path, rows):
    with path.open("x", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def normalize(text):
    return " ".join(re.findall("[a-z0-9]+", text.lower()))


def choose(out):
    root=Path("data/professor-action")
    refresh=root/"voice_refresh"
    prior=json.loads(Path("checkpoints/piper-articulation/training.json").read_text())["candidate_ids"]
    trained=set(prior)
    accepted=read(refresh/"train.jsonl")
    history=[*accepted,*read(refresh/"evaluation.jsonl")]
    for name in ("voice-test","voice-test-round2","voice-transfer-test"):
        history.extend(read(root/(name+".jsonl")))
    known={normalize(row["text"]) for row in history}
    heldout=[]
    maximum=0.
    for text in EVALUATION:
        normalized=normalize(text)
        similarity=0.
        for other in known:
            if not .7<=len(other)/len(normalized)<=1.4:
                continue
            comparison=SequenceMatcher(None,normalized,other)
            if comparison.quick_ratio()>similarity:
                similarity=max(similarity,comparison.ratio())
        if similarity>=.84:
            raise ValueError(f"Frozen evaluation overlaps known text by {similarity:.3f}: {text}")
        maximum=max(maximum,similarity)
        heldout.append(dict(id=hashlib.sha256(normalized.encode()).hexdigest()[:14],text=text,split="test"))
    banned={row["id"] for row in history if row.get("split")!="train"} | {row["id"] for row in heldout}

    random.Random(8129).shuffle(accepted)
    buckets={"questions":[],"phrases":[],"technical":[],"ordinary":[]}
    for row in accepted:
        text=row["text"]
        if (row["id"] in banned or row["word_error"]!=0 or not 2<=row["seconds"]<=7 or
                not 6<=len(text.split())<=24 or not (root/"teacher"/(row["id"]+".wav")).is_file()):
            continue
        if "?" in text:
            label="questions"
        elif re.search(r"[,;:]|[.!]\s+[A-Z]", text):
            label="phrases"
        elif TECHNICAL.search(text):
            label="technical"
        else:
            label="ordinary"
        buckets[label].append(row)
    selected=[]
    for label,rows in buckets.items():
        limit={"questions":220,"phrases":220,"technical":180,"ordinary":100}[label]
        unseen=[row for row in rows if row["id"] not in trained]
        review=[row for row in rows if row["id"] in trained]
        revisit=limit//4
        picked=unseen[:limit-revisit]+review[:revisit]
        if len(picked)<limit:
            already={row["id"] for row in picked}
            picked.extend(row for row in [*unseen,*review] if row["id"] not in already)
        if len(picked)<limit:
            raise ValueError(f"Insufficient vetted recordings for {label}")
        selected.extend(dict(row,polish_category=label) for row in picked[:limit])
    ids={row["id"] for row in selected}
    if len(ids)!=len(selected) or ids & banned:
        raise ValueError("Voice training and evaluation overlap")
    out.mkdir(parents=True,exist_ok=True)
    write(out/"train.jsonl",selected)
    write(out/"evaluation.jsonl",heldout)
    write(out/"calibration.jsonl",read(refresh/"evaluation.jsonl")[:8])
    record=dict(train_lines=len(selected),hours=sum(row["seconds"] for row in selected)/3600,
                unseen_in_piper70=len(ids-trained),categories=Counter(row["polish_category"] for row in selected),
                evaluation_lines=len(heldout),highest_text_overlap=round(maximum,4))
    (out/"selection.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    print(record,flush=True)


if __name__=="__main__":
    choose(Path(sys.argv[1]))
