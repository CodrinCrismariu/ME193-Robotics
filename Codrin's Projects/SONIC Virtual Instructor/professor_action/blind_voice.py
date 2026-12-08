"""Build a blinded, local listening comparison from the three actual rendered voices."""
import argparse
import json
from pathlib import Path
import random
import shutil

HTML="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Professor voice listening test</title><style>
body{max-width:800px;margin:2rem auto;padding:0 1rem;background:#f6f4f0;color:#24323b;font:16px/1.45 system-ui}
h1{font-size:1.75rem}article{border-top:1px solid #c8cec9;padding:1rem 0}button,select{font:inherit}
audio{display:block;width:min(100%,28em);margin:.25rem 0 .65rem} label{font-weight:600}select{margin:.4rem}
</style><h1>Which voice sounds like the professor?</h1><p>Play the real excerpt, then the three versions of each line. Choose the closest voice and mark any words you could not understand.</p>
<label>Real held-out excerpt<audio controls preload="none" src="reference.wav"></audio></label><div id="trials"></div><button id="save">Save ratings</button>
<script>
const rows=ROWS,root=document.querySelector('#trials'),saved=JSON.parse(localStorage.getItem('professor-blind-VERSION')||'{}');
function update(){localStorage.setItem('professor-blind-VERSION',JSON.stringify(saved))}
for(const r of rows){
 const card=document.createElement('article'),title=document.createElement('h2');title.textContent='Line '+r.n;card.append(title);
 const p=document.createElement('p');p.textContent=r.text;card.append(p);
 for(const tag of ['A','B','C']){const lab=document.createElement('label');lab.textContent=tag;
 const a=document.createElement('audio');a.controls=true;a.preload='none';a.src='samples/'+r.n+'-'+tag+'.wav';lab.append(a);card.append(lab)}
 const data=saved[r.n]||{choice:'',notes:''};saved[r.n]=data;
 const label=document.createElement('label');label.textContent='Closest to the reference';const sel=document.createElement('select');
 for(const tag of ['','A','B','C','Tie']){let o=new Option(tag||'Choose',tag);sel.add(o)}sel.value=data.choice;sel.onchange=()=>{data.choice=sel.value;update()};label.append(sel);card.append(label);
 const note=document.createElement('input');note.type='text';note.placeholder='Unclear words';note.setAttribute('aria-label','Unclear words on line '+r.n);note.value=data.notes;
 note.onchange=()=>{data.notes=note.value;update()};card.append(note);root.append(card)}
document.querySelector('#save').onclick=()=>{const a=document.createElement('a'),blob=new Blob([JSON.stringify(saved,null,2)],{type:'application/json'});a.href=URL.createObjectURL(blob);a.download='voice-ratings.json';a.click()}
</script></html>"""
def run(a):
    rows=[json.loads(s) for s in a.lines.read_text().splitlines()]
    if len(rows)!=30:raise ValueError("Expected 30 held-out prompts")
    a.out.mkdir(parents=True,exist_ok=True);samples=a.out/"samples";samples.mkdir(exist_ok=True)
    shutil.copyfile(a.ref,a.out/"reference.wav");rng=random.Random(a.seed)
    key=[];public=[]
    for n,r in enumerate(rows,1):
        order=[("2M",a.two),("7M",a.seven),("Qwen",a.teacher)];rng.shuffle(order)
        labels={}
        for tag,(model,folder) in zip("ABC",order):
            shutil.copyfile(folder/(r["id"]+".wav"),samples/f"{n}-{tag}.wav");labels[tag]=model
        public.append(dict(n=n,text=r["text"]));key.append(dict(id=r["id"],n=n,labels=labels))
    (a.out/"scoring-key.json").write_text(json.dumps(key,indent=2))
    (a.out/"listen.html").write_text(HTML.replace("ROWS",json.dumps(public).replace("<","\\u003c")).replace("VERSION",str(a.seed)),encoding="utf-8")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("lines","ref","two","seven","teacher","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seed",type=int,default=193173);run(p.parse_args())

