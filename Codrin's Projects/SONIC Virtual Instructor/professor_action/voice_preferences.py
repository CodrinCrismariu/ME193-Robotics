"""Blind the small voices while leaving the approved Qwen target audible on each line."""
import argparse
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import random
import re
import subprocess
import threading

PAGE="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Compare the professor voices</title><style>body{max-width:840px;margin:32px auto;padding:0 18px;font:16px/1.5 system-ui;color:#233238;background:#f6f5f1}h1{line-height:1.15}article{border-top:1px solid #bdc5c5;padding:16px 0}audio{display:block;width:100%;height:42px}label{display:block;font-weight:600}select,button{font:inherit;margin:6px}p{margin:7px 0}.takes{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}.target{margin:14px 0}.saved{font-size:.9rem}</style>
<h1>Which small voice sounds closest?</h1><p>Listen to Qwen, then compare the anonymous voices at matched loudness. The letters change on each line. Choose “None close” if every sample misses the voice.</p>
<label class="target">Real professor excerpt<audio controls preload="none" src="reference.wav"></audio></label><main id="trials"></main><button id="download">Save ratings to a file</button>
<script>
const lines=DATA,key='professor-small-voices-'+SEED;
const saved=JSON.parse(localStorage.getItem(key)||'{}');let host=location.protocol==='http:';
const audio=(url)=>{const a=document.createElement('audio');a.controls=true;a.preload='none';a.src=url;return a};
const label=(name,url)=>{const l=document.createElement('label');l.append(name,audio(url));return l};
for (const row of lines) {
 const article=document.createElement('article'),h=document.createElement('h2');h.textContent='Line '+row.number;article.append(h);
 const p=document.createElement('p');p.textContent=row.text;article.append(p);
 const target=label('Qwen target','samples/'+row.number+'-target.wav');target.className='target';article.append(target);
 const takes=document.createElement('div');takes.className='takes';for (const letter of row.letters)takes.append(label('Voice '+letter,'samples/'+row.number+'-'+letter+'.wav'));article.append(takes);
 const choice=document.createElement('select');choice.setAttribute('aria-label','Closest small voice, line '+row.number);
 for (const v of ['',...row.letters,'Tie','None close'])choice.add(new Option(v||'Choose a voice',v));choice.value=saved[row.number]||'';
 const status=document.createElement('span');status.className='saved';
 choice.onchange=async()=>{saved[row.number]=choice.value;localStorage.setItem(key,JSON.stringify(saved));status.textContent='Saved in this browser';
  if(host)try{const r=await fetch('/ratings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({seed:SEED,line:row.number,choice:choice.value})});if(r.ok)status.textContent='Rating saved'}catch{}};
 article.append('Closest small voice',choice,status);document.querySelector('main').append(article);
}
document.querySelector('#download').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(saved,null,2)],{type:'application/json'}));a.download='small-voice-ratings.json';a.click()};
</script></html>"""
def write_matched_group(files):
    import imageio_ffmpeg
    import math
    import numpy as np
    import soundfile as sf

    tracks = []
    target = -23.0
    for src, dest in files:
        measured = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostats", "-i", str(src),
             "-af", "ebur128=framelog=verbose", "-f", "null", "-"],
            check=True, capture_output=True, text=True,
        )
        values = re.findall(r"I:\s*(-?[\d.]+) LUFS", measured.stderr)
        if not values:
            raise ValueError(f"Missing integrated loudness for {src}")
        level = float(values[-1])
        audio, rate = sf.read(src, dtype="float32")
        peak = np.max(np.abs(audio))
        if level <= -70 or not math.isfinite(level) or peak <= 0:
            raise ValueError(f"No measurable speech in {src}")
        target = min(target, level + 20 * math.log10(.97 / peak))
        tracks.append((dest, audio, rate, level))
    for dest, audio, rate, level in tracks:
        sf.write(dest, audio * (10 ** ((target - level) / 20)), rate, subtype="PCM_16")
    return target

def build(a):
    rows=list(map(json.loads,a.lines.read_text().splitlines()));rng=random.Random(a.seed)
    a.out.mkdir(parents=True,exist_ok=True);sample=a.out/"samples";sample.mkdir(exist_ok=True)
    write_matched_group([(a.ref,a.out/"reference.wav")]);items=[];key=[];targets=[]
    models=dict(x.split("=",1) for x in a.take)
    for i,r in enumerate(rows,1):
        order=list(models);rng.shuffle(order);letters="ABCDEFGH"[:len(order)]
        key.append(dict(number=i,id=r["id"],mapping=dict(zip(letters,order))))
        items.append(dict(number=i,text=r["text"],letters=letters))
        filename=r["id"]+".wav"
        sources=[(a.teacher/filename,sample/f"{i}-target.wav")]
        sources.extend((Path(models[name])/filename,sample/f"{i}-{letter}.wav") for letter,name in zip(letters,order))
        targets.append(write_matched_group(sources))
    (a.out/"scoring-key.json").write_text(json.dumps(key,indent=2));(a.out/"panel.json").write_text(json.dumps(dict(seed=a.seed,items=items,target_lufs_by_line=targets)))
    page=PAGE
    if getattr(a,"naturalness",False):
        page=page.replace("Which small voice sounds closest?","Which voice flows most naturally?")
        page=page.replace("Listen to Qwen, then compare the anonymous voices at matched loudness. The letters change on each line. Choose “None close” if every sample misses the voice.",
                          "Compare the anonymous takes for rhythm, emphasis, and pauses. The letters change on each line. Use the reference and Qwen for context. Choose “None natural” if they all sound robotic.")
        page=page.replace("Closest small voice","Most natural voice")
        page=page.replace("new Option(v||'Choose a voice',v)","new Option(v==='None close'?'None natural':v||'Choose a voice',v)")
    (a.out/"listen.html").write_text(page.replace("DATA",json.dumps(items).replace("<","\\u003c")).replace("SEED",str(a.seed)),encoding="utf8")

def serve(a):
    root=a.out.resolve();panel=json.loads((root/"panel.json").read_text());lock=threading.Lock()
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(root),**kwargs)
        def do_GET(self):
            if self.path=="/":self.path="/listen.html"
            if self.path!="/listen.html" and self.path!="/reference.wav" and not re.fullmatch(r"/samples/[0-9]+-(?:target|[A-H])\.wav",self.path):
                self.send_error(404);return
            super().do_GET()
        def do_POST(self):
            if self.path!="/ratings" or self.headers.get("Origin")!=f"http://127.0.0.1:{a.port}":self.send_error(403);return
            try:
                n=int(self.headers["Content-Length"])
                if n>256:raise ValueError()
                row=json.loads(self.rfile.read(n));i=int(row["line"])
                if row["seed"]!=panel["seed"] or not 1<=i<=len(panel["items"]):raise ValueError()
                if row["choice"] not in [*panel["items"][i-1]["letters"],"","Tie","None close"]:raise ValueError()
                with lock:
                    out=root/"ratings.json";saved=json.loads(out.read_text()) if out.exists() else {}
                    saved[str(i)]=row["choice"];tmp=out.with_suffix(".tmp");tmp.write_text(json.dumps(saved,indent=2));tmp.replace(out)
                self.send_response(204);self.end_headers()
            except (KeyError,TypeError,ValueError):self.send_error(400)
    ThreadingHTTPServer(("127.0.0.1",a.port),Handler).serve_forever()
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd",required=True);b=sub.add_parser("build");s=sub.add_parser("serve")
    for name in ("lines","ref","teacher","out"):b.add_argument("--"+name,type=Path,required=True)
    b.add_argument("--take",action="append",required=True);b.add_argument("--seed",type=int,default=539193)
    b.add_argument("--naturalness",action="store_true")
    s.add_argument("--out",type=Path,required=True);s.add_argument("--port",type=int,default=8763);a=p.parse_args()
    build(a) if a.cmd=="build" else serve(a)

