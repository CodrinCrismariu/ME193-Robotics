"""Spoken examples and instruction paraphrases used only to train the action branch."""
from pathlib import Path
import json
from professor_action.kimodo_teacher import FAMILIES,SEQUENCES
from professor_action.voice_lines import key

REPLIES={
"bow":"A bow is a greeting made by bending forward at the waist and returning upright.",
"handshake":"For a handshake, I offer my {side} hand, make a small shake, and let go.",
"high_five":"For a high five, I raise my {side} palm and reach toward the other person's hand.",
"wave":"A wave is a greeting. Watch how my {side} hand moves.",
"point":"I'll point to that spot with my {side} hand so you can see it.",
"step_back":"I'll step back once to make some room in front of me.",
"step_forward":"I step forward once and finish with my weight over my feet.",
"sidestep":"Watch this sidestep to the {side}. The other foot follows.",
"turn":"Here is a turn toward the {side}. My feet and torso change direction.",
"clap":"I'll clap my hands twice so you can hear the rhythm.",
"offer":"I offer the object on my open {side} hand and wait for you.",
"receive":"To receive the box, I reach toward it and bring it closer.",
"shrug":"A shrug raises the shoulders briefly, as if to say I'm unsure.",
"present":"I can present the exhibit by opening my {side} arm toward it.",
"beckon":"When I beckon with my {side} hand, I'm inviting someone closer.",
"stop":"An open {side} palm facing forward asks the other person to stop.",
"overhead":"Watch the overhead reach as both hands move up and then come down.",
"crouch":"A crouch lowers my body as my knees bend and my ankles adjust.",
"lean":"I lean gently to the {side}, then bring my torso back to center.",
"weight_shift":"Notice the weight shift toward my {side} leg before I return to center.",
"count":"To count the points, I give each one a separate beat with my hand.",
"compare":"I compare the two choices by indicating one side and then the other.",
"trace":"I'll trace a small circle with my {side} hand, starting here.",
"cradle":"I cradle the imaginary box against my chest with both arms.",
"listen":"I'm finished explaining. I'll listen to your next question now.",
"nod":"A nod is a small movement of the head that can acknowledge an answer."}
def words(fam,side):
    return REPLIES[fam].format(side=side)
def packages():
    for f,desc in FAMILIES.items():
        for side in (("left","right") if "{side}" in desc[0] else ("none",)):
            yield f+"-"+side,words(f,side)
    for first,second in SEQUENCES:
        for side in ("left","right"):
            yield first+"-"+second+"-"+side,words(first,side)+" "+words(second,side)
if __name__=="__main__":
    dest=Path("data/professor-action/action-speech.jsonl")
    seen=set()
    with dest.open("w") as fp:
        for name,line in packages():
            ident=key(line)
            if ident in seen:continue
            seen.add(ident);fp.write(json.dumps(dict(id=ident,text=line,name=name,split="motion",author="Codex GPT-6"))+"\n")

