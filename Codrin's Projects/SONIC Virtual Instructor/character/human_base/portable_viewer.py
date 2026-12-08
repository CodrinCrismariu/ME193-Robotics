"""Package the full animated GLB, its native WAV and an offline orbit viewer in one HTML file."""
import argparse
import base64
from pathlib import Path
import subprocess


ROOT=Path(__file__).resolve().parents[2]
TOOLS=ROOT/"assets/tools/spark-renderer"
APP=r"""
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
const canvas=document.querySelector('canvas'), play=document.querySelector('#play'), clock=document.querySelector('#clock');
const sound=document.querySelector('#speech'), audible=document.querySelector('#sound'), slider=document.querySelector('#time');
const status=document.querySelector('#status'), display=document.querySelector('#view');
const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'high-performance'});
renderer.setPixelRatio(Math.min(devicePixelRatio,1.75));
renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.AgXToneMapping;renderer.toneMappingExposure=1.21;
renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFShadowMap;renderer.shadowMap.autoUpdate=false;
const scene=new T.Scene();scene.background=new T.Color(0x354b4c);
const room=new RoomEnvironment();const generator=new T.PMREMGenerator(renderer);const cube=generator.fromScene(room,.04);
scene.environment=cube.texture;scene.environmentIntensity=.35;room.dispose();generator.dispose();
scene.add(new T.HemisphereLight(0xfff9f0,0xb6c0c5,.63));
function area(color,intensity,p) {let light=new T.DirectionalLight(color,intensity);light.position.set(...p);scene.add(light,light.target);return light;}
const key=area(0xffefdf,3.05,[-1.5,2.52,2.01]);
key.castShadow=true;key.shadow.mapSize.set(innerWidth<580?1024:2048,innerWidth<580?1024:2048);
key.shadow.camera.near=.1;key.shadow.camera.far=6;key.shadow.bias=-.000045;key.shadow.normalBias=.00055;key.shadow.intensity=.83;
area(0xe4effb,.54,[1.70,.28,1.64]);area(0xffecd8,1.24,[1.02,1.34,-.85]);
const catchlight=new T.PointLight(0xfff7e9,.045,5);catchlight.position.set(.12,1.71,1.08);scene.add(catchlight);
const oralOcclusion=new T.DataTexture(new Uint8Array([83,83,83,255]),1,1,T.RGBAFormat);oralOcclusion.needsUpdate=true;
const ground=new T.Mesh(new T.PlaneGeometry(9,9),new T.ShadowMaterial({opacity:.19}));
ground.rotation.x=-Math.PI/2;ground.position.y=-.004;ground.receiveShadow=true;scene.add(ground);
const camera=new T.OrthographicCamera(-1,1,1,-1,.005,16);
const controls=new OrbitControls(camera,canvas);
controls.enableDamping=true;controls.dampingFactor=.12;controls.minZoom=.45;controls.maxZoom=9;
let model,mixer,action,clipDuration=0,duration=0,position=0,playing=false,previous=performance.now(),mode='full',span=2,head;
function resize() {const box=canvas.getBoundingClientRect();const aspect=box.width/Math.max(1,box.height);
 renderer.setSize(Math.max(1,box.width),Math.max(1,box.height),false);
 camera.left=-span*aspect/2;camera.right=span*aspect/2;camera.top=span/2;camera.bottom=-span/2;camera.updateProjectionMatrix();}
new ResizeObserver(resize).observe(canvas);
function frame(next) {if(!model)return;mode=next;let at;
 if(mode==='face') {at=head.getWorldPosition(new T.Vector3());at.y-=.095;at.z+=.014;span=.51;}
 else {at=new T.Vector3(0,.87,.013);span=Math.max(1.95,1.75/(canvas.clientWidth/canvas.clientHeight));}
 const extent=mode==='face'?.37:1.19;const sc=key.shadow.camera;
 sc.left=-extent;sc.right=extent;sc.top=extent;sc.bottom=-extent;sc.updateProjectionMatrix();
 key.shadow.radius=mode==='face'?16:6;
 key.target.position.copy(at);key.position.copy(at).add(new T.Vector3(-1.5,1.52,2.01));renderer.shadowMap.needsUpdate=true;
 camera.zoom=1;camera.position.copy(at).add(new T.Vector3(-.95,.13,2.75));camera.updateProjectionMatrix();
 controls.target.copy(at);resize();controls.update();display.value=mode;}
display.onchange=()=>frame(display.value);
function move(seconds) {position=Math.min(duration,Math.max(0,seconds));
 if(mixer){action.enabled=true;action.paused=true;action.time=Math.min(position,clipDuration);mixer.update(0);renderer.shadowMap.needsUpdate=true;}
 slider.value=position;clock.value=position.toFixed(1)+' / '+duration.toFixed(1)+' s';}
function pause() {playing=false;play.textContent='Play';if(sound)sound.pause();}
function start() {if(!duration)return;if(position>=duration-.015)move(0);playing=true;previous=performance.now();play.textContent='Pause';
 if(sound&&audible.checked){sound.currentTime=position;sound.play().catch(()=>{audible.checked=false;});}}
play.onclick=()=>playing?pause():start();
slider.oninput=()=>{move(+slider.value);if(sound&&audible.checked)sound.currentTime=position;};
audible.onchange=()=>{if(!sound)return;if(audible.checked&&playing){sound.currentTime=position;sound.play().catch(()=>{audible.checked=false;});}else sound.pause();};
function setDuration(){duration=Math.max(clipDuration,sound&&Number.isFinite(sound.duration)?sound.duration:0);slider.max=duration;}
if(sound)sound.addEventListener('loadedmetadata',setDuration);
function tick(t) {requestAnimationFrame(tick);
 if(playing){let s=sound&&audible.checked&&!sound.paused?sound.currentTime:position+Math.min(.2,(t-previous)/1000);move(s);if(s>=duration-.01)pause();}
 previous=t;controls.update();renderer.render(scene,camera);}
function bytes() {const s=document.querySelector('#asset').textContent.trim(),n=Math.floor(s.length*3/4)-(s.endsWith('==')?2:s.endsWith('=')?1:0);
 const data=new Uint8Array(n);let at=0;for(let i=0;i<s.length;i+=262144){const chunk=atob(s.slice(i,i+262144));
 for(let j=0;j<chunk.length;j++)data[at++]=chunk.charCodeAt(j);}return data.buffer;}
new GLTFLoader().parse(bytes(),'',g=>{
 model=g.scene;scene.add(model);
 model.traverse(o=>{if(!o.isMesh)return;o.castShadow=true;o.receiveShadow=true;
 if(o.material.name==='vincent_hair')head=o;
 if(o.material.name==='vincent_eyeball'){o.material.roughness=.20;o.material.specularIntensity=.27;}
 if(o.material.name==='vincent_teeth'){o.material.color.multiply(new T.Color(.80,.76,.68));o.material.aoMap=oralOcclusion;
 o.material.aoMapIntensity=.86;o.material.envMap=cube.texture;o.material.envMapIntensity=.09;o.material.needsUpdate=true;}});
 if(!head)head=model;
 if(g.animations.length){mixer=new T.AnimationMixer(model);action=mixer.clipAction(g.animations[0]);action.setLoop(T.LoopOnce,1);action.clampWhenFinished=true;action.play();action.paused=true;clipDuration=g.animations[0].duration;}
 setDuration();play.disabled=!duration;slider.disabled=!duration;display.disabled=false;status.hidden=true;frame('full');move(0);
 document.body.dataset.ready='true';requestAnimationFrame(tick);
},e=>{status.textContent='The model could not be opened. '+e.message;console.error(e);});
"""


def main():
    cli=argparse.ArgumentParser(__doc__);cli.add_argument("glb",type=Path);cli.add_argument("html",type=Path);cli.add_argument("--audio",type=Path)
    opt=cli.parse_args()
    # The package selects its native binary for the current OS and architecture.
    build="""const fs=require('node:fs');const esbuild=require('esbuild');
const result=esbuild.buildSync({stdin:{contents:fs.readFileSync(0,'utf8'),resolveDir:process.cwd(),sourcefile:'professor-viewer.js'},
bundle:true,minify:true,format:'iife',legalComments:'inline',write:false});
process.stdout.write(result.outputFiles[0].contents);"""
    bundle=subprocess.run(["node","-e",build],input=APP,
                          text=True,encoding="utf8",capture_output=True,check=True,cwd=TOOLS).stdout
    encoded=base64.b64encode(opt.glb.read_bytes()).decode("ascii")
    audio=""
    if opt.audio:
        track=base64.b64encode(opt.audio.read_bytes()).decode("ascii")
        audio='<audio id="speech" preload="auto" src="data:audio/wav;base64,'+track+'"></audio>'
    markup="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Professor · 3D character</title><style>
*{box-sizing:border-box}html,body{height:100%;margin:0;font:15px system-ui;color:#ecf1ee;background:#203132}
body{display:grid;grid-template-rows:auto minmax(0,1fr) auto}header,footer{display:flex;align-items:center;gap:15px;padding:11px max(16px,3vw)}
h1{font-size:18px;margin:0;font-weight:610}label{display:flex;align-items:center;gap:6px}header label{margin-left:auto}
main{position:relative;min-height:0}canvas{width:100%;height:100%;display:block;touch-action:none;filter:contrast(1.075) saturate(1.045)}#status{position:absolute;inset:42% 0 auto;text-align:center}
button,select{font:inherit;color:#f4f3eb;background:#374c4c;border:1px solid #607572;border-radius:5px;padding:5px 11px}
button{min-width:68px;cursor:pointer}input{accent-color:#bed8c4}#time{flex:1;min-width:20px}output{white-space:nowrap;font-variant-numeric:tabular-nums}
small{font-size:11px;color:#b3c1bb}a{color:inherit}header small{margin-left:4px}
@media(max-width:720px){header small{display:none}header,footer{gap:7px;padding:9px 10px}label,output{font-size:12px}}
</style><header><h1>Professor</h1><small>Adapted from <a href="https://studio.blender.org/characters/vincent/v1/">Vincent</a> by Blender Foundation · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></small><label>View <select id="view" disabled><option value="full">Full body</option><option value="face">Portrait</option></select></label></header>
<main><canvas aria-label="Three-dimensional professor. Drag to orbit and scroll or pinch to zoom."></canvas><div id="status">Opening the character…</div></main>
<footer><button id="play" disabled>Play</button><input type="range" id="time" min="0" step=".01" value="0" aria-label="Performance time" disabled><output id="clock">0.0 s</output><label><input type="checkbox" id="sound" checked>Voice</label></footer>"""
    if not opt.audio:markup=markup.replace('id="sound" checked','id="sound" disabled')
    payload=markup+audio+'<script id="asset" type="application/octet-stream">'+encoded+'</script><script>'+bundle.replace("</script","<\\/script")+"</script></html>"
    temp=opt.html.with_suffix(".partial");temp.write_text(payload,encoding="utf8",newline="\n");temp.replace(opt.html)
    print(f"Offline viewer with {opt.glb.name} and {opt.audio.name if opt.audio else 'no audio'}")


if __name__=="__main__":main()
