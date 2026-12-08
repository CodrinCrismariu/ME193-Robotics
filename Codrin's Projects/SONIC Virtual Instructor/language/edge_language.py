"""NumPy causal inference for the UNO Q Linux processor, including a KV cache."""
from pathlib import Path
import argparse
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
import numpy as np
from tokenizers import Tokenizer
from language.course_intent import CourseIntent

ROOT=Path(__file__).resolve().parents[1]


def norm(x,weight,bias):
    centered=x-x.mean()
    return (centered/np.sqrt(np.mean(centered**2)+1e-5))*weight+bias


class EdgeDecoder:
    def __init__(self,weights=None,tokenizer=None):
        self.tok=Tokenizer.from_file(str(tokenizer or ROOT/"data/tokenizer.json"))
        with np.load(weights or ROOT/"checkpoints/edge.npz",allow_pickle=False) as archive:
            self.w={k:archive[k] for k in archive.files}
        self.layers,self.heads,self.context=map(int,self.w.pop("dimensions"))
        self.width=self.w["tokens.weight"].shape[1]

    def decode(self,prompt):
        prefix=self.tok.encode("<user> "+prompt.strip().casefold()+" <assistant>").ids
        if len(prefix)>self.context-50 or not prompt.strip():
            raise ValueError("Please use a short, nonempty instruction.")
        shape=(self.layers,self.context,self.heads,self.width//self.heads)
        keys,values=np.empty(shape,np.float32),np.empty(shape,np.float32)
        w=self.w

        def step(token,pos):
            x=w["tokens.weight"][token]+w["position.weight"][pos]
            for i in range(self.layers):
                b=f"blocks.{i}."
                h=norm(x,w[b+"norm1.weight"],w[b+"norm1.bias"])
                q,k,v=(w[b+"qkv.weight"] @ h).reshape(3,self.heads,-1)
                keys[i,pos],values[i,pos]=k,v
                logits=np.einsum("hd,thd->ht",q,keys[i,:pos+1])/np.sqrt(q.shape[-1])
                weights=np.exp(logits-logits.max(axis=-1,keepdims=True))
                weights/=weights.sum(axis=-1,keepdims=True)
                attended=np.einsum("ht,thd->hd",weights,values[i,:pos+1]).ravel()
                x=x+w[b+"proj.weight"] @ attended
                h=norm(x,w[b+"norm2.weight"],w[b+"norm2.bias"])
                h=w[b+"mlp.0.weight"] @ h + w[b+"mlp.0.bias"]
                h=.5*h*(1+np.tanh(.7978845608*(h+.044715*h**3)))
                x=x + w[b+"mlp.2.weight"] @ h + w[b+"mlp.2.bias"]
            return norm(x,w["final.weight"],w["final.bias"])

        for pos,token in enumerate(prefix):
            hidden=step(token,pos)
        generated=[]
        for j in range(min(96,self.context-len(prefix))):
            token=int(np.argmax(w["tokens.weight"] @ hidden))
            if token==self.tok.token_to_id("<eos>"):
                break
            generated.append(token)
            hidden=step(token,len(prefix)+j)
        return self.tok.decode(generated,skip_special_tokens=False)


class EdgeLanguage:
    def __init__(self,weights=None,tokenizer=None,teaching_weights=None):
        self.planner=EdgeDecoder(weights,tokenizer)
        self.teacher=EdgeDecoder(teaching_weights or ROOT/"checkpoints/teaching-edge.npz",tokenizer)

        self.intent=CourseIntent()

    def draft(self,prompt):
        raw=self.planner.decode(prompt)
        reply,split,motion=raw.partition("<motion>")
        if not (split and reply.strip() and motion.strip()):
            raise ValueError("The model could not complete this instruction.")
        return {"reply":reply.strip(),"motion":motion.strip()}

    def answer(self,prompt):
        from language.teaching import choose_explanation,should_expand,teaching_prompt
        result=self.intent.coach(prompt,self.draft(prompt),self.draft)
        reply,motion=result["reply"],result["motion"]
        if should_expand(reply) or "teaching_question" in result:
            expanded=self.teacher.decode(teaching_prompt(result.get("teaching_question",prompt),reply)).partition("<motion>")[0].strip()
            reply=choose_explanation(reply,expanded)
        return {"prompt":prompt,"reply":reply,"motion":motion.strip()}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompt")
    args=ap.parse_args()
    print(EdgeLanguage().answer(args.prompt))

