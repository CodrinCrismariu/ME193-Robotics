"""Make masked prompt/reply training sequences. Identical prompts never cross splits."""
import json
from pathlib import Path
import random
import numpy as np
from tokenizers import Tokenizer
from curriculum import example

ROOT = Path(__file__).resolve().parent

def main():
    tok = Tokenizer.from_file(str(ROOT/"data/tokenizer.json"))
    rng = random.Random(193)
    examples = {}
    while len(examples) < 24000:
        prompt,reply,motion = example(rng)
        examples.setdefault(prompt.casefold(),(prompt,reply,motion))
    rows = list(examples.values())
    rng.shuffle(rows)
    fields = {}
    width = 112
    for split, samples in (("train",rows[600:]),("val",rows[:600])):
        ids = np.zeros((len(samples),width), np.uint16)
        labels = np.full((len(samples),width), -100,np.int16)
        for i,(prompt,reply,motion) in enumerate(samples):
            text = "<user> "+prompt.casefold()+" <assistant> "+reply+" <motion> "+motion+" <eos>"
            tokens = tok.encode(text).ids
            if len(tokens)-1>width:
                raise ValueError(text)
            start = tokens.index(tok.token_to_id("<assistant>"))
            ids[i,:len(tokens)-1] = tokens[:-1]
            labels[i,start:len(tokens)-1] = tokens[start+1:]
        fields.update({split+"_ids":ids,split+"_labels":labels})
    np.savez_compressed(ROOT/"data/sft.npz",**fields)
    (ROOT/"data/sft_summary.json").write_text(json.dumps({"train":len(rows)-600,"val":600,"rng":193,"type":"original synthetic robotics curriculum"},indent=2))
    print("Prepared",len(rows),"instructions.")

if __name__=="__main__":
    main()
