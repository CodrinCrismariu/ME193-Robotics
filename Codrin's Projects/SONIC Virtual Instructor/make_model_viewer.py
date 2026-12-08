"""Build an offline character inspector from the generated 3D geometry and its G1 performance."""
import argparse
import base64
import hashlib
from html import escape
import json
from pathlib import Path
import struct
import urllib.request

ROOT=Path(__file__).resolve().parent
VIEWER=ROOT/"assets/viewer/model-viewer.min.js"
JS_URL="https://cdn.jsdelivr.net/npm/@google/model-viewer@4.4.0/dist/model-viewer.min.js"
JS_HASH="18b2e711035aa4705ee281530a55dc2338ff05eed3d70ae16d54105282a75ed5"


def data(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def glb_info(path):
    raw=path.read_bytes()
    if raw[:4]!=b"glTF" or struct.unpack_from("<I",raw,8)[0]!=len(raw):
        raise ValueError("Expected a complete binary glTF model")
    size=struct.unpack_from("<I",raw,12)[0]
    return json.loads(raw[20:20+size])


def build(raw,rigged,wave,out,source,raw_orbit=None,raw_exposure=.90):
    if not VIEWER.exists():
        VIEWER.parent.mkdir(exist_ok=True,parents=True)
        urllib.request.urlretrieve(JS_URL,VIEWER)
    if hashlib.sha256(VIEWER.read_bytes()).hexdigest()!=JS_HASH:
        raise ValueError("Unexpected model-viewer distribution.")
    state=dict(generator=source,hasRig=bool(rigged),hasVoice=bool(wave),duration=0,
               rawOrbit=raw_orbit or "15deg 84deg 111%",rawExposure=raw_exposure)
    for item in (raw,rigged):
        if item:
            assert glb_info(item)["meshes"]
    if rigged:
        info=glb_info(rigged)
        times=[info["accessors"][sampler["input"]]["max"][0]
               for animation in info["animations"] for sampler in animation["samplers"]]
        state["duration"]=max(times)
    css="""
:root{color-scheme:dark;font:16px 'Segoe UI',system-ui,sans-serif;color:#ecedeb;background:#17212a}
*{box-sizing:border-box}body{margin:0}main{max-width:1260px;margin:auto;padding:20px 30px}
header,.bar,.modes,.actions{display:flex;align-items:center;gap:9px;flex-wrap:wrap}header{justify-content:space-between;margin-bottom:14px}
h1{font-weight:560;font-size:clamp(20px,3vw,32px);letter-spacing:-.045em;margin:0}header p{margin:4px 0 0;color:#aebfc7;font-size:14px}
.stage{position:relative;border-radius:14px;background:radial-gradient(ellipse at 50% 40%,#48585e,#29373f 73%,#24313b);overflow:hidden}
model-viewer{display:block;width:100%;height:clamp(360px,69vh,820px);--poster-color:transparent;touch-action:pan-y}
.status{position:absolute;inset:48% 0 auto;text-align:center;pointer-events:none;color:#e8e5d6}
.bar{justify-content:space-between;margin-top:13px}button{font:inherit;font-size:14px;background:#263540;color:#e1e9e8;border:1px solid #53616a;border-radius:8px;padding:8px 13px;cursor:pointer}
button[aria-pressed=true]{background:#c6dedb;color:#152e32;border-color:#c6dedb}button:disabled{opacity:.48;cursor:default}
button:focus-visible,input:focus-visible{outline:3px solid #83cfc8;outline-offset:2px}
.actions input{width:clamp(85px,17vw,210px);accent-color:#9bd3c9}
.hint{color:#a9b9be;font-size:13px;margin:12px 0 0}.time{font:13px 'Consolas',monospace;color:#bed0d1}
[hidden]{display:none!important}@media(max-width:620px){main{padding:16px 12px}.bar{gap:13px}button{padding:7px 9px}model-viewer{height:62vh}}
"""
    page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clay instructor in 3D</title><style>CSS_HERE</style>
<main><header><div><h1>Clay instructor in 3D</h1><p>SOURCE_NAME</p></div>
<div class="modes" aria-label="Model"><button id="actor" aria-pressed="true">Speaking instructor</button><button id="geometry" aria-pressed="false">Generated surface</button></div></header>
<section class="stage"><model-viewer id="model" alt="Rotatable generated three-dimensional clay instructor" camera-controls interaction-prompt="none" touch-action="pan-y" shadow-intensity=".24" exposure=".90" tone-mapping="neutral" min-camera-orbit="auto 4deg 5%" max-camera-orbit="auto 176deg 380%"></model-viewer><div class="status" id="status" role="status">Loading 3D geometry…</div></section>
<div class="bar"><div class="modes" aria-label="Camera"><button id="face" aria-pressed="true">Face</button><button id="whole" aria-pressed="false">Full body</button><button id="reset">Reset view</button></div>
<div class="actions" id="transport"><button id="play">Play lesson</button><input type="range" id="seek" min="0" max="1" value="0" step=".01" aria-label="Lesson time"><span class="time" id="time">0.0 s</span><button id="volume" aria-pressed="false">Voice off</button></div></div>
<p class="hint">Drag to rotate. Scroll or pinch to zoom.</p><audio id="speech" preload="auto" hidden></audio></main>
<script type="module">LIBRARY_HERE</script>
<script id="raw-bytes" type="application/octet-stream">RAW_HERE</script><script id="rig-bytes" type="application/octet-stream">RIG_HERE</script><script id="voice-bytes" type="application/octet-stream">VOICE_HERE</script>
<script type="module">
const cfg=CONFIG_HERE;
const el=id=>document.getElementById(id);
const mv=el('model'),status=el('status');
await customElements.whenDefined('model-viewer');
function objectURL(id,type){const txt=el(id).textContent.trim();if(!txt)return '';
let bytes;if(Uint8Array.fromBase64){bytes=Uint8Array.fromBase64(txt);}else{const binary=atob(txt);bytes=new Uint8Array(binary.length);for(let i=0;i<binary.length;i++)bytes[i]=binary.charCodeAt(i);}
el(id).textContent='';return URL.createObjectURL(new Blob([bytes],{type}));}
const files={raw:objectURL('raw-bytes','model/gltf-binary'),rig:objectURL('rig-bytes','model/gltf-binary')};
const audio=el('speech');if(cfg.hasVoice)audio.src=objectURL('voice-bytes','audio/wav');
let mode=cfg.hasRig?'rig':'raw',framing='face',sound=cfg.hasVoice,playing=false;
function pressed(id,value){el(id).setAttribute('aria-pressed',String(value));}
function view(){
 mv.exposure=mode==='raw'?cfg.rawExposure:.90;
 if(mode==='raw'){mv.cameraTarget='auto auto auto';mv.cameraOrbit=cfg.rawOrbit;mv.fieldOfView='32deg';}
 else if(framing==='face'){mv.cameraTarget='0m 1.255m .035m';mv.cameraOrbit='13deg 84deg .90m';mv.fieldOfView='29deg';}
 else{mv.cameraTarget='0m .67m .015m';mv.cameraOrbit='13deg 85deg 2.62m';mv.fieldOfView='32deg';}
 mv.jumpCameraToGoal();
 pressed('face',framing==='face');pressed('whole',framing==='whole');
}
function pause(){playing=false;mv.pause();audio.pause();el('play').textContent='Play lesson';}
function change(how){if(files[how]===mv.src)return;pause();mode=how;delete document.documentElement.dataset.loaded;status.hidden=false;status.textContent='Loading 3D geometry…';
 pressed('actor',mode==='rig');pressed('geometry',mode==='raw');el('transport').hidden=mode==='raw';el('face').hidden=mode==='raw';el('whole').hidden=mode==='raw';
 view();mv.src=files[mode];}
mv.addEventListener('load',()=>{view();status.hidden=true;
 if(mode==='rig'){mv.animationName=mv.availableAnimations[0];mv.play();mv.pause();
 mv.currentTime=0;el('seek').max=String(cfg.duration);el('seek').value=0;el('time').textContent='0.0 s';}
 document.documentElement.dataset.loaded=mode;});
mv.addEventListener('error',()=>{status.hidden=false;status.textContent='The 3D viewer could not load. Open the accompanying GLB in Blender.';});
el('actor').hidden=!cfg.hasRig;el('volume').hidden=!cfg.hasVoice;
pressed('volume',sound);el('volume').textContent=sound?'Voice on':'Voice off';
el('geometry').onclick=()=>change('raw');el('actor').onclick=()=>change('rig');
el('face').onclick=()=>{framing='face';view()};el('whole').onclick=()=>{framing='whole';view()};el('reset').onclick=view;
async function syncAudio(){if(!sound||!playing)return;audio.currentTime=mv.currentTime;try{await audio.play()}catch{sound=false;pressed('volume',false);el('volume').textContent='Voice off';}}
el('play').onclick=()=>{if(playing){pause();return;}if(mv.currentTime>=cfg.duration-.07)mv.currentTime=0;playing=true;mv.play({repetitions:1});el('play').textContent='Pause';syncAudio();};
el('volume').onclick=()=>{sound=!sound;pressed('volume',sound);el('volume').textContent=sound?'Voice on':'Voice off';if(sound)syncAudio();else audio.pause();};
el('seek').oninput=()=>{mv.currentTime=Number(el('seek').value);el('time').textContent=mv.currentTime.toFixed(1)+' s';if(sound)audio.currentTime=mv.currentTime;};
mv.addEventListener('finished',pause);
function update(){if(playing){el('seek').value=mv.currentTime;el('time').textContent=mv.currentTime.toFixed(1)+' s';if(sound&&Math.abs(audio.currentTime-mv.currentTime)>.25&&!audio.paused)audio.currentTime=mv.currentTime;}requestAnimationFrame(update);}
change(mode);update();</script></html>"""
    for key,value in (("CSS_HERE",css),("SOURCE_NAME",escape(source)),("RAW_HERE",data(raw)),
           ("RIG_HERE",data(rigged) if rigged else ""),("VOICE_HERE",data(wave) if wave else ""),
           ("CONFIG_HERE",json.dumps(state).replace("<","\\u003c")),("LIBRARY_HERE",VIEWER.read_text(encoding="utf8").rsplit("//# sourceMappingURL=",1)[0])):
        page=page.replace(key,value)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(page,encoding="utf-8")
    print(out,out.stat().st_size,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw",type=Path,help="Original external generator mesh in GLB format")
    ap.add_argument("--rigged",type=Path)
    ap.add_argument("--voice",type=Path)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--source",required=True,help="Name of the external image-to-3D method")
    ap.add_argument("--raw-orbit",help="Initial azimuth, polar angle and radius for the generator's coordinate frame")
    ap.add_argument("--raw-exposure",type=float,default=.90,help="Viewer exposure for the generator's original material")
    a=ap.parse_args()
    build(a.raw,a.rigged,a.voice,a.output,a.source,a.raw_orbit,a.raw_exposure)

