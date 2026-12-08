"""Check new office-hour questions, speech content and desktop/board decoder agreement."""
import json
import re
from time import perf_counter
from engine import Instructor
from language import LanguageModel
from edge_language import EdgeLanguage,EdgeDecoder
from teaching import teaching_prompt,should_expand,choose_explanation
from sonic import ROOT

# Handwritten after the training examples. Pass requires both a fact and an example
# or a useful next observation. Match alternatives only within the same criterion.
CASES=[
 ("Can you talk me through closed-loop control on a wheel?",[r"target|degrees",r"encoder|measure"]),
 ("The robot is on my desk. Why is its heading estimate creeping up?",[r"bias|rate error",r"integrat|over time|accumulat|over and over"]),
 ("I keep getting about one g with the board lying flat. Why?",[r"specific force|supports|pushes up|supports it",r"table|free fall"]),
 ("My wheel went beyond the angle I asked for. What happens now?",[r"error changes sign|past its target",r"other way|settles"]),
 ("If I hide the right camera lens, can I still find stereo depth?",[r"two|second",r"match|disparity"]),
 ("How would I use angle readings to get my wheel's speed?",[r"angle",r"time|second"]),
 ("Could you unpack self-attention using a sentence?",[r"token|queries",r"motor|value"]),
 ("What would I see if I twist an IMU that's lying flat?",[r"gyro",r"accelerometer|gravity"]),
 ("Give me an example of roll with the board in my hand.",[r"forward axis",r"horizon|edge"]),
 ("What role does the motor play as a wheel climbs a hill?",[r"torque",r"load|wheel"]),
 ("Would you help me pick a place for dinner tonight?",[r"robotics lab",r"sensing|motion"]),
 ("Something went wrong in my setup. Where should I start?",[r"what did you|what you",r"see|do"]),
]


def main():
    actor=Instructor()
    compact=LanguageModel.load(ROOT/"checkpoints/small/sft.pt")
    edge=EdgeLanguage()
    rows=[]
    for prompt,patterns in CASES:
        actual=actor.plan(prompt)
        generate=lambda q: compact.answer(actor.tokenizer,q)
        draft=actor.intent.coach(prompt,generate(prompt),generate)
        expected=draft["reply"]
        if should_expand(expected) or "teaching_question" in draft:
            generated=actor.teacher.answer(actor.tokenizer,teaching_prompt(draft.get("teaching_question",prompt),expected))["reply"]
            expected=choose_explanation(expected,generated)
        begin=perf_counter()
        board=edge.answer(prompt)
        elapsed=perf_counter()-begin
        checks=[bool(re.search(x,actual["reply"],re.I)) for x in patterns]
        rows.append(dict(prompt=prompt,reply=actual["reply"],motion=actual["motion"],criteria=checks,
                         board_reply=board["reply"],board_matches_torch=(board["reply"]==expected and board["motion"]==draft["motion"]),
                         board_decoder_ms_on_desktop=round(elapsed*1000)))
        print(prompt,actual["reply"],actual["motion"],checks,flush=True)
    report={"prompt_count":len(rows),"both_content_criteria":sum(all(r["criteria"]) for r in rows),
            "board_matches_compact_torch":sum(r["board_matches_torch"] for r in rows),"cases":rows}
    (ROOT/"runs/naturalness/teaching-evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report["both_content_criteria"],report["board_matches_compact_torch"],flush=True)


if __name__=="__main__":
    main()

