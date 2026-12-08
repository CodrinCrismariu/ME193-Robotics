"""Write the extended speech corpus with a fact-grounded, batched 7B instruction teacher."""
import argparse
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from professor_action.voice_curriculum import FACTS
from professor_action.voice_lines import key,STYLES

def run(a):
    tok=AutoTokenizer.from_pretrained(str(a.model),padding_side="left",local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(a.model),dtype=torch.bfloat16,device_map="cuda",attn_implementation="sdpa",local_files_only=True).eval()
    rows=[json.loads(x) for x in a.out.read_text().splitlines()]
    seen={x["id"] for x in rows}
    if a.test.exists():seen.update(json.loads(s)["id"] for s in a.test.read_text().splitlines())
    iteration=0
    while len(rows)<a.target and iteration<120:
        prompts=[];sources=[]
        for j in range(a.batch):
            n=iteration*a.batch+j
            term,fact=FACTS[n%len(FACTS)];style=STYLES[(n//len(FACTS)+3*n)%len(STYLES)]
            task=(f"Source: {fact}\nWrite eight distinct natural lines that a university robotics instructor might say "
                  f"to one student using this source, in the style of {style}. Include the term '{term}' "
                  "in every line. Preserve the source's facts, direction and numbers. Add no unsupported claim. "
                  "Use seven to twenty-five words per line. Write units and numbers as spoken English. "
                  "One line per utterance, with terminal punctuation. No labels or commentary.")
            if a.voice_style:
                delivery=("a short question with rising intonation","a calm three-to-eight word instruction",
                          "a conversational correction with a comma and a pause","an upbeat observation to one student",
                          "a comparison that stresses one contrasting word","a quick follow-up question",
                          "a two-sentence answer with a natural change of emphasis","a casual spoken explanation")[n%8]
                task=(f"Robotics fact: {fact}\nWrite eight different things a real lab instructor would say aloud to a student. "
                      f"Each should be {delivery}. Use the term '{term}' naturally in each line. "
                      "Write three to twenty-five words. Mix sentence lengths. Spell numbers and abbreviations as spoken. "
                      "Give each utterance its own line with terminal punctuation. Preserve the source fact.")
            prompts.append(tok.apply_chat_template([{"role":"user","content":task}],tokenize=False,add_generation_prompt=True));sources.append((term,fact))
        inp=tok(prompts,padding=True,return_tensors="pt").to("cuda")
        torch.manual_seed((1193 if a.voice_style else 491)+iteration)
        with torch.inference_mode():
            out=model.generate(**inp,max_new_tokens=325,do_sample=True,temperature=.78,top_p=.92,pad_token_id=tok.eos_token_id)
        answers=tok.batch_decode(out[:,inp.input_ids.shape[1]:],skip_special_tokens=True)
        with a.out.open("a") as f:
            for (term,fact),answer in zip(sources,answers):
                for t in answer.splitlines():
                    text=re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*","",t).strip().strip('"“”')
                    ident=key(text)
                    if ident in seen or len(rows)>=a.target:continue
                    if term not in text.lower() or not (3 if a.voice_style else 7)<=len(text.split())<=28 or not text.endswith((".","?","!")) or re.search(r"\d",text):continue
                    row=dict(id=ident,text=text,topic=term,source_fact=fact,author="Qwen2.5-7B-Instruct",split="train")
                    if a.voice_style:row["delivery_curriculum"]="conversational-v2"
                    f.write(json.dumps(row)+"\n");rows.append(row);seen.add(ident)
        iteration+=1;print("Unique training lines",len(rows),flush=True)
    if len(rows)<a.target:raise RuntimeError("The text teacher stopped short of its candidate target.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--target",type=int,default=2700);p.add_argument("--batch",type=int,default=16)
    p.add_argument("--model",type=Path,default=Path("assets/text-teacher"))
    p.add_argument("--out",type=Path,default=Path("data/professor-action/voice-lines.jsonl"));p.add_argument("--test",type=Path,default=Path("data/professor-action/voice-test.jsonl"))
    p.add_argument("--voice-style",action="store_true");run(p.parse_args())

