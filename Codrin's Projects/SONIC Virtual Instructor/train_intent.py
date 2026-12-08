"""Train compact text heads on imperative, observational, and compound course requests."""
import numpy as np
import random
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from curriculum import ASK,MOTIONS,LESSONS as TOPICS
from teaching_examples import LESSONS
from train_teaching import MORE,OUTSIDE,VAGUE
from course_intent import ROOT,SIZE,features


def run():
    rng=random.Random(921)
    names={k:v[0].split("|")[0] for k,v in TOPICS.items()}
    topic_rows=[]
    motion_rows=[]
    moves=[m for entry in MOTIONS.values() for m in entry[0].split("|")]
    observations=["the robot is staying still","its arm went up","both arms are moving",
                  "I turn to my left","the robot bows","the wheel turns right","it starts to squat"]
    for key,(aliases,drafts) in TOPICS.items():
        basic,qs,follow=LESSONS[key]
        specific=list(qs)+MORE.get(key,[])
        for text in [basic,follow,*drafts,*specific]:
            topic_rows.extend([(text,names[key])]*4)
        for i in range(350):
            a=rng.choice(aliases.split("|"))
            q=rng.choice(specific) if rng.random()<.5 else rng.choice(ASK).format(a)
            motion_rows.append((q,0))
            topic_rows.append((q,names[key]))
            obs=rng.choice(observations)
            motion_rows.append((rng.choice(["When ","Suppose ","I noticed "])+obs+". "+q,0))
            move=rng.choice(moves)
            command=rng.choice([move+" while you "+q,q+" and "+move,move+" and then "+q])
            motion_rows.append((command,1))
            topic_rows.append((command,names[key]))
    for q in OUTSIDE+VAGUE:
        topic_rows.extend([(q,"other" if q in OUTSIDE else "unclear")]*18)
        motion_rows.extend([(q,0)]*16)
    for move in moves:
        for pre in ("","Please ","Could you ","I want you to ","Show us how you "):
            motion_rows.append((pre+move,1))
    def matrix(rows):
        unique={s:features(s) for s,_ in rows}
        indices=[unique[s] for s,_ in rows]
        ptr=np.r_[0,np.cumsum([len(i) for i in indices])]
        ids=np.concatenate(indices)
        return csr_matrix((np.ones(len(ids)),ids,ptr),shape=(len(rows),SIZE)),[y for _,y in rows]
    x,y=matrix(motion_rows)
    gate=LogisticRegression(C=2,max_iter=180,solver="liblinear",random_state=921).fit(x,y)
    x,y=matrix(topic_rows)
    topic=LogisticRegression(C=1.2,max_iter=160,solver="liblinear",random_state=921).fit(x,y)
    scope_prompts=[]
    for category,samples in (("other",OUTSIDE),("unclear",VAGUE)):
        test,_=matrix([(s,category) for s in samples])
        class_index=list(topic.classes_).index(category)
        scope_prompts.append(samples[int(np.argmax(topic.predict_proba(test)[:,class_index]))])
    np.savez_compressed(ROOT/"checkpoints/course-intent.npz",scope_prompts=np.asarray(scope_prompts),motion=gate.coef_[0].astype("f"),
             offset=gate.intercept_[0],topics=topic.coef_.astype("f"),bias=topic.intercept_.astype("f"),
             labels=topic.classes_)
    print("Trained",len(motion_rows),"request examples and",len(topic_rows),"topic examples.")


if __name__=="__main__":
    run()

