"""Caption curriculum for the second Kimodo teacher pass (live text-to-motion, v2).

The live tutor writes short imperative move descriptions ("Bow", "Wave hello with the right hand"). This set
covers how it is likely to phrase each demo action, both sides for one-handed actions, plus the original families
for breadth. Each row becomes `--samples` Kimodo takes.

    python -m professor_action.action_captions --out data/professor-action/kimodo-v2-rows.jsonl
"""
import argparse
import json
from pathlib import Path

from professor_action.kimodo_teacher import FAMILIES

# {side} rows are generated for left and right; plain rows once (the teacher picks a natural side).
DEMO = {
    "bow": ["Bow", "Take a bow", "Bow to the student", "Bow politely", "Bow forward and straighten up",
            "Give a polite bow from the waist", "Bow to the audience", "Make a small respectful bow",
            "Bow deeply and stand back up", "Bow like a performer after a show", "Thank the class with a bow",
            "Bend forward at the waist in a bow and rise"],
    "wave": ["Wave", "Wave hello", "Wave hello with the {side} hand", "Wave to the student",
             "Wave goodbye with the {side} hand", "Give a friendly wave", "Raise the {side} hand and wave",
             "Wave at the class", "Wave hi with a big smile", "Wave the {side} hand side to side above the shoulder",
             "Greet the students with a wave", "Wave enthusiastically with the {side} arm"],
    "high_five": ["Give a high five", "High five", "Give a high five with the {side} hand",
                  "Raise the {side} palm for a high five", "Offer the student a high five",
                  "Hold up the {side} hand for a high five", "Lift the {side} open palm forward for a high five",
                  "Give the student a high five with the {side} hand", "Celebrate with a high five",
                  "Reach the {side} palm up and forward for a high five"],
    "point": ["Point forward", "Point at the student", "Point at the student with the {side} hand",
              "Point to the board with the {side} arm", "Point at the screen", "Point straight ahead with the {side} index finger",
              "Extend the {side} arm and point forward", "Point toward the robot behind you", "Point at the audience",
              "Point to the {side}", "Point at something in front with the {side} hand", "Point and hold the arm out"],
    "nod": ["Nod", "Nod in agreement", "Nod yes", "Nod your head", "Give a small nod", "Nod twice",
            "Nod to acknowledge the student", "Nod slowly", "Nod as if to say yes", "Nod approvingly",
            "Give an encouraging nod", "Nod the head up and down"],
    "shrug": ["Shrug", "Shrug the shoulders", "Shrug with both arms", "Shrug with open palms",
              "Give a questioning shrug", "Shrug as if to say who knows", "Raise both shoulders in a shrug",
              "Shrug and turn the palms up", "Do a big shrug", "Shrug playfully",
              "Lift both palms and shrug", "Give a small uncertain shrug"],
    "clap": ["Clap", "Clap your hands", "Clap both hands", "Clap your hands together", "Applaud",
             "Clap a few times", "Give the student a round of applause", "Clap three times",
             "Clap the hands in front of the chest", "Applaud the class", "Clap enthusiastically",
             "Clap slowly twice"],
    "beckon": ["Beckon", "Beckon the student closer", "Beckon the student to come closer",
               "Beckon with the {side} hand", "Wave the student over with the {side} hand",
               "Gesture for the student to come here", "Invite the student over with a beckoning hand",
               "Use the {side} hand to call someone over", "Motion for the student to come closer",
               "Curl the {side} hand toward the body to beckon", "Wave someone over", "Call the student over"],
}
SIDES = ("left", "right")

# Round 2 teacher prompts. Round 1 showed Kimodo follows body-level descriptions ("Lift both palms and shrug" 7/8)
# and mostly ignores bare verbs ("Shrug" 0/8), so the teacher only gets wording it can act on. The student still
# learns casual wording: every accepted take is labelled with the spoken aliases below (see kimodo_v2_data).
TEACHER = {
    "beckon": ["Use the {side} hand to call someone over", "Beckon with the {side} hand",
               "Raise the {side} hand palm up and curl the fingers toward the body again and again",
               "Hold the {side} forearm forward and pull the hand back toward the chest several times",
               "Reach the {side} hand forward and sweep it back toward yourself to call someone over"],
    "point": ["Point at something in front with the {side} hand", "Extend the {side} arm and point forward",
              "Point straight ahead with the {side} index finger",
              "Raise the {side} arm straight forward at shoulder height and hold it there to point",
              "Hold the {side} arm out straight in front of the body and point"],
    "wave": ["Wave enthusiastically with the {side} arm", "Wave hello with the {side} hand", "Raise the {side} hand and wave",
             "Raise the {side} hand above the shoulder and wave it side to side several times",
             "Lift the {side} arm high and wave the hand back and forth"],
    "shrug": ["Lift both palms and shrug", "Shrug and turn the palms up", "Shrug with both arms", "Shrug with open palms",
              "Raise both hands out to the sides with the palms up and shrug",
              "Spread both arms out with open palms and lift the shoulders"],
    "clap": ["Clap three times", "Clap a few times", "Clap both hands",
             "Bring both hands together in front of the chest and clap several times",
             "Clap the hands together repeatedly in front of the body"],
    "nod": ["Nod", "Nod in agreement", "Nod to acknowledge the student", "Nod the head up and down several times",
            "Nod yes repeatedly"],
}

# Spoken aliases the student is trained on for every accepted take of a family ({side} = the hand the take used).
# Round 1 captions that ask for something the judge does not check (pointing sideways or behind) are left out.
ALIASES = {family: [c for c in captions if c not in ("Point to the {side}", "Point toward the robot behind you")]
           for family, captions in DEMO.items()}
ALIASES["beckon"] += ["Come here gesture", "Motion the student over with the {side} hand"]
ALIASES["point"] += ["Point at the class", "Point at that"]
ALIASES["wave"] += ["Wave hi", "Say hello with a wave"]
ALIASES["shrug"] += ["Shrug like you are not sure", "Make a shrug"]
ALIASES["clap"] += ["Clap for the class", "Clap your hands for everyone"]
ALIASES["nod"] += ["Nod to say yes", "Nod once"]
ALIASES["bow"] += ["Bow to everyone"]
ALIASES["high_five"] += ["Up high, give me five"]


def teacher_rows():
    out = []
    for family, captions in TEACHER.items():
        for j, caption in enumerate(captions):
            for side in (SIDES if "{side}" in caption else ("none",)):
                out.append(dict(id=f"teach-{family}-{side}-{j}", families=[family], side=side,
                                texts=[caption.format(side=side)], seconds=[4.0]))
    return out


def rows():
    out = []
    for family, captions in DEMO.items():
        for j, caption in enumerate(captions):
            for side in (SIDES if "{side}" in caption else ("none",)):
                out.append(dict(id=f"demo-{family}-{side}-{j}", families=[family], side=side,
                                texts=[caption.format(side=side)], seconds=[4.0]))
    for family, descriptions in FAMILIES.items():
        if family in DEMO:
            continue
        for j, description in enumerate(descriptions):
            for side in (SIDES if "{side}" in description else ("none",)):
                out.append(dict(id=f"other-{family}-{side}-{j}", families=[family], side=side,
                                texts=[description.format(side=side)], seconds=[4.0]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/professor-action/kimodo-v2-rows.jsonl"))
    parser.add_argument("--teacher-round", action="store_true", help="round 2: body-level teacher prompts only")
    args = parser.parse_args()
    table = teacher_rows() if args.teacher_round else rows()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in table), encoding="utf-8")
    print(len(table), "rows ->", args.out)


if __name__ == "__main__":
    main()
