"""Generate solo demonstrations and continuous sequences using the full NVIDIA G1 teacher."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

# Captions supervise a trajectory generator. The runtime never reads this catalogue.
FAMILIES = {
"bow":["bow from the waist and rise back to standing","incline the torso toward an audience in a polite bow"],
"handshake":["extend the {side} hand forward at waist height, offer a handshake, shake briefly and withdraw","offer a {side}-handed handshake to an imaginary partner, then relax the arm"],
"high_five":["lift the {side} open palm for a high five, reach forward briefly and lower it","offer a {side}-handed high five to an imaginary classmate and return to standing"],
"wave":["greet someone with a relaxed {side}-handed wave","wave hello with the {side} hand, then lower it"],
"point":["point toward the board with the {side} arm, then lower it","indicate something in front using the {side} hand"],
"step_back":["take a single step backward and settle","step back a short distance and stand still"],
"step_forward":["take a short step forward and stop","advance one step then regain a relaxed stance"],
"sidestep":["take one step to the {side} and bring the feet together","sidestep to the {side} and stand comfortably"],
"turn":["rotate a quarter turn to the {side} on the spot","turn toward the {side} and stand still"],
"clap":["clap the hands a few times and lower the arms","bring the palms together twice in applause"],
"offer":["offer a small object using the {side} hand","hold out the {side} palm as though presenting a small object"],
"receive":["reach with both hands to receive a small box","bring both hands forward to accept something, then bring it back"],
"shrug":["raise both shoulders slightly in a questioning shrug","give a relaxed shrug with open palms"],
"present":["open the {side} arm to present something beside the body","gesture toward an exhibit on the {side} with an open hand"],
"beckon":["beckon someone closer with the {side} hand","use the {side} hand to invite someone to come over"],
"stop":["show a stop signal with the {side} palm facing out","raise one open {side} hand to ask someone to pause"],
"overhead":["reach both arms overhead and bring them down","stretch both hands upward before relaxing"],
"crouch":["crouch carefully and return to standing","bend both knees and lower the body, then rise"],
"lean":["lean gently to the {side} and come back upright","shift the trunk to the {side} and recover"],
"weight_shift":["shift weight onto the {side} foot and return to center","move body weight toward the {side} leg while standing"],
"count":["count off items on one hand while teaching","enumerate three points using hand gestures"],
"compare":["indicate two alternatives with alternating hands","compare objects on either side with measured arm gestures"],
"trace":["trace a small circle in front with the {side} hand","draw a circle in the air using the {side} hand"],
"cradle":["hold an imaginary small box against the torso and release","cradle an object in both arms and lower them"],
"listen":["settle into an attentive listening posture after talking","finish explaining and let the arms settle naturally"],
"nod":["nod once to acknowledge a student's answer","give a small nod of agreement and return to an attentive posture"],
}
SEQUENCES=[("high_five","step_back"),("bow","step_back"),("wave","turn"),("point","step_forward"),
           ("handshake","bow"),("present","step_back"),("clap","listen"),("turn","offer"),("sidestep","point"),
           ("stop","listen"),("receive","step_back"),("trace","listen")]

def curriculum():
    rows=[]
    for family,descriptions in FAMILIES.items():
        sides=("left","right") if "{side}" in descriptions[0] else ("none",)
        for side in sides:
            for j,description in enumerate(descriptions):
                text=description.format(side=side)
                rows.append(dict(id=f"{family}-{side}-{j}",families=[family],side=side,texts=[text],seconds=[4.0]))
    for first,second in SEQUENCES:
        for side in ("left","right"):
            texts=[FAMILIES[f][0].format(side=side) for f in (first,second)]
            rows.append(dict(id=f"sequence-{first}-{second}-{side}",families=[first,second],side=side,texts=texts,seconds=[3.2,2.4]))
    return rows

def generate(args):
    from kimodo.model import load_model
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder
    from functools import lru_cache
    base=LLM2VecEncoder("McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
           "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
           dtype="bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16",  # V100 / RTX 6000 lack bf16
           llm_dim=4096,device="cuda")
    @lru_cache(maxsize=512)
    def one(caption):
        result,length=base(caption)
        return result,int(length)
    class CachedEncoder:
        def __call__(self,texts):
            if isinstance(texts,str):return one(texts)
            items=[one(x) for x in texts]
            return torch.stack([x for x,_ in items]),[n for _,n in items]
    teacher=load_model("Kimodo-G1-RP-v1",device="cuda",text_encoder=CachedEncoder())
    converter=MujocoQposConverter(teacher.skeleton)
    args.out.mkdir(exist_ok=True,parents=True)
    table=[json.loads(l) for l in args.rows.read_text().splitlines() if l.strip()] if args.rows else curriculum()
    for i,row in enumerate(table[:args.limit]):
        if all((args.out/(row["id"]+f"-{s}.npz")).exists() for s in range(args.samples)):continue
        seed=19300+i;torch.manual_seed(seed);np.random.seed(seed)
        prompt=row["texts"]
        durations=[round(s*teacher.fps) for s in row["seconds"]]
        with torch.inference_mode():
            motion=teacher(prompt,durations,constraint_lst=[],num_denoising_steps=args.steps,num_samples=args.samples,
                           multi_prompt=True,num_transition_frames=5,post_processing=False,return_numpy=True)
            q=converter.dict_to_qpos(motion,"cuda")
        if q.ndim==2:q=q[None]
        for j,take in enumerate(q):
            if take.ndim!=2 or take.shape[1]!=36 or not np.isfinite(take).all():
                raise ValueError("Invalid G1 teacher trajectory")
            dest=args.out/(row["id"]+f"-{j}.npz")
            tmp=dest.with_suffix(".part.npz")
            np.savez_compressed(tmp,qpos=take.astype("f4"),fps=teacher.fps,
                         meta=json.dumps(dict(**row,seed=seed,sample=j,model="nvidia/Kimodo-G1-RP-v1")))
            os.replace(tmp,dest)
        print(i+1,row["id"],q.shape,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("data/professor-action/kimodo"))
    p.add_argument("--samples",type=int,default=4);p.add_argument("--steps",type=int,default=40)
    p.add_argument("--limit",type=int,default=10000)
    p.add_argument("--rows",type=Path,help="JSONL rows (see action_captions); default: built-in curriculum")
    generate(p.parse_args())

