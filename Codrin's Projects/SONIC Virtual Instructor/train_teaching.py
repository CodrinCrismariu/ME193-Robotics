"""Fine-tune the compact scratch transformer to explain its draft through a lab example."""
import argparse
import math
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from curriculum import ASK,PREFIX,MOTIONS,LESSONS as TOPICS
from teaching import teaching_prompt
from teaching_examples import LESSONS
from language import LanguageModel
from sonic import ROOT


CONFUSIONS={"imu_drift":["yaw","imu","gyro"],"accel":["gyro","imu"],"depth":["camera"],
            "encoder":["motor"],"feedback":["pid","motor"],"camera":["depth"],"imu":["gyro","accel"],
            "gyro":["yaw","imu_drift"],"attention":["transformer"],"pid":["feedback"]}
MORE={
    "imu":["If I swivel a board that is flat on a desk, which IMU signal should change?",
           "I am turning a horizontal board without tipping it. What do its two sensors detect?",
           "When I twist an inertial sensor around the vertical, what does each part measure?"],
    "imu_drift":["The robot hasn't turned but the displayed heading is creeping up. What's happening?",
                 "I left my board still. Why is its estimated yaw slowly changing?",
                 "My angle estimate wanders while the gyro is stationary. What should I check?"],
    "accel":["I left the board flat and it shows about 1 g. Where does that come from?", "My board measures about one g even when nothing moves. How come?",
             "Why am I measuring gravity on the desk with the board completely still?",
             "Why does a stationary IMU show acceleration on one axis?"],
    "feedback":["My wheel went a little past its target angle. What happens next?",
                "What will a controller do if the encoder goes beyond the set point?"],
    "depth":["I put my hand over the left camera. Can the robot still measure stereo depth?",
             "If one lens is blocked, what happens to disparity?"],
    "encoder":["What can a pair of angle readings tell me about wheel speed?"],
    "attention":["How does the model decide which other words to weight?"],
    "pid":["There is a steady offset with a heavy load. Which part corrects it?"]}
OUTSIDE=["Who won the match last night?","Plan a vacation for me","Write me a recipe for soup",
         "Can you pick a movie for tonight?","What is the best hotel in Paris?","Should I buy this stock?",
         "Tell me tomorrow's forecast","How do I bake a cake?","What's your favorite concert?",
         "Can you recommend a restaurant?","Tell me a ghost story","How should I pack for a flight?"]
VAGUE=["It doesn't work","My lab is broken","Something looks wrong","Can you explain that?",
       "My project failed","Help me debug this","It did something weird","What should I check?"]


def rows(tok,rng,count,stage):
    result=[]
    for i in range(count):
        key=list(LESSONS)[i%len(LESSONS)]
        basic,questions,specific=LESSONS[key]
        terms,drafts=TOPICS[key]
        extended=list(MORE.get(key,[]))
        if stage=="context":
            if key=="imu": extended=[]
            if key=="accel": extended=[v for v in extended if not v.startswith("My board measures")]
        scenario=rng.random()<(.38 if stage=="intro" else .5)
        if scenario:
            question=rng.choice(list(questions)+(extended if stage!="intro" else []))
            target=specific
        else:
            question=rng.choice(ASK).format(rng.choice(terms.split("|")))
            target=basic
        if rng.random()<.4:
            move=rng.choice(list(MOTIONS.values()))[0].split("|")
            question=rng.choice(move)+" while you "+question
        question=rng.choice(PREFIX)+question
        wrong=stage!="intro" and rng.random()<(.57 if scenario else .12)
        if wrong:
            alternate=rng.choice(CONFUSIONS.get(key,list(TOPICS)))
            drafts=TOPICS[alternate][1]
        category=rng.random() if stage!="intro" else 1.
        if category<.035:
            question=rng.choice(OUTSIDE)
            target="I can help with the robotics lab. Would you like to try a question about sensing, motion, or how the model works?"
        elif category<.06:
            question=rng.choice(VAGUE)
            target="What did you ask the robot to do, and what did you see it do? That difference gives us a place to start."
        inp=teaching_prompt(question,rng.choice(drafts))
        text="<user> "+inp.casefold()+" <assistant> "+target+" <eos>"
        ix=tok.encode(text).ids
        cut=ix.index(tok.token_to_id("<assistant>"))
        result.append((ix,cut))
    rng.shuffle(result)
    return result


def batch(rows,rng,n):
    chosen=rng.sample(rows,n)
    width=max(len(ix) for ix,_ in chosen)-1
    x=torch.zeros(n,width,dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,(ix,cut) in enumerate(chosen):
        x[i,:len(ix)-1]=torch.tensor(ix[:-1])
        y[i,cut:len(ix)-1]=torch.tensor(ix[cut+1:])
    return x,y


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",choices=["intro","context","diagnostic"],default="diagnostic")
    ap.add_argument("--decay-steps",type=int)
    ap.add_argument("--steps",type=int,default=400)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--rate",type=float,default=.00085)
    ap.add_argument("--threads",type=int,default=4)
    args=ap.parse_args()
    rng=random.Random(738)
    torch.manual_seed(738)
    torch.set_num_threads(args.threads)
    tok=Tokenizer.from_file(str(ROOT/"data/tokenizer.json"))
    train=rows(tok,rng,8400,args.stage)
    val=rows(tok,random.Random(992),420,args.stage)
    model=LanguageModel.load(ROOT/("checkpoints/teaching.pt" if args.resume else "checkpoints/small/sft.pt"))
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.02)
    best=float("inf")
    start=time.monotonic()
    for step in range(1,args.steps+1):
        x,y=batch(train,rng,20)
        model.train()
        logits=model(x)
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
        opt.param_groups[0]["lr"]=args.rate*min(1,step/20)*(.18+.82*(1+math.cos(math.pi*step/(args.decay_steps or args.steps)))/2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%80==0 or step==args.steps:
            model.eval()
            with torch.inference_mode():
                valid=[]
                for j in range(3):
                    a,b=batch(val,random.Random(38+j),24)
                    valid.append(F.cross_entropy(model(a).flatten(0,1),b.flatten(),ignore_index=-100).item())
            score=float(np.mean(valid))
            if score<best:
                best=score
                path=ROOT/"checkpoints/teaching.pt"
                torch.save({**model.snapshot(),"phase":"office-hour supervised fine-tuning","step":step,
                            "val_loss":score},path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
            print(step,round(score,4),round(time.monotonic()-start,1),flush=True)
    print("Best validation loss",best,flush=True)


if __name__=="__main__":
    main()
