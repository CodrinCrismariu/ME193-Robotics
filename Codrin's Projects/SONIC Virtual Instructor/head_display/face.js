import {createPortrait} from './portrait_scene.js';
import {PhrasePlayer} from './player.js';
import {LaptopVoice} from './laptop_voice.js';
import {AudienceCamera,PortraitAttention} from './attention.js';

const canvas = document.querySelector('canvas');
const gate = document.querySelector('#gate');
const notice = document.querySelector('#notice');
const options=new URLSearchParams(location.search);
const faceOnly=location.pathname==='/talk' && options.get('output')==='face';
const laptopMode=location.pathname==='/talk' && !faceOnly;
const inputOnly=laptopMode && options.get('output')==='ipad';
const micButton=document.querySelector('#micToggle');
const cameraButton=document.querySelector('#cameraToggle');
const stopButton=document.querySelector('#stopReply');
const laptop=laptopMode ? new LaptopVoice(document.querySelector('#micStatus'),micButton) : null;
if(laptopMode)canvas.setAttribute('aria-label','Animated professor. Speech is detected automatically while the microphone is enabled.');
if(faceOnly)canvas.setAttribute('aria-label','Animated professor. Enable gaze to follow viewers with the display camera.');
let portrait,audio,player,welcomePlayed=false,busy=false,pollTimer,lastMotionFailure;
const attention=new PortraitAttention(matchMedia('(prefers-reduced-motion: reduce)').matches);
const gaze=new AudienceCamera((on,error)=>{
  cameraButton.textContent=on?'Camera on':'Enable gaze';
  cameraButton.setAttribute('aria-pressed',String(on));
  if(error)message(micError(error,'camera'),5500);
});
function neutral(){portrait?.neutral();}
let lastDraw=0;
// Wake-phrase mode only accepts "Hey Chris" while someone is close to the camera (face area fraction of the frame).
const nearFraction=Number(options.get('near'))||.008;
let lastNear=-1e9,lastGazeReport=0;
if(laptop?.wakeMode)laptop.faceGate=()=>!gaze.stream || performance.now()-lastNear<2500;
function draw(now){
  requestAnimationFrame(draw);
  if(now-lastDraw<30 || document.hidden)return;
  lastDraw=now;
  const playing=player?.current() || (player && laptop?.fillerClip(player.outputTime()));
  const face=gaze.observe(now);
  if(face && face.size>=nearFraction)lastNear=now;
  if(laptop?.wakeMode && now-lastGazeReport>250){
    lastGazeReport=now;
    laptop.emit('gaze',{face:Boolean(face),near:now-lastNear<2500,size:face?.size??0,x:face?.x??0,y:face?.y??0,camera:Boolean(gaze.stream)});
  }
  const pose=attention.step(now,face,Boolean(playing));
  if(canvas.dataset.following!==String(Boolean(face)))canvas.dataset.following=String(Boolean(face));
  canvas.dataset.gazeYaw=pose.yaw.toFixed(3);
  portrait.render(playing?.data,playing ? player.outputTime()-playing.at : 0,pose);
}
let messageTimer;
function message(s,ms=2500){
  clearTimeout(messageTimer);notice.textContent=s;notice.hidden=!s;
  if(s&&ms)messageTimer=setTimeout(()=>{notice.hidden=true;},ms);
}
async function post(path,body){
  const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),
    keepalive:path==='/api/playback'});
  const data=await r.json();
  if(!r.ok)throw Error(data.error || 'Request failed.');
  return data;
}
async function poll(){
  if(!audio||busy)return;
  busy=true;
  try{
    const query=new URLSearchParams({player:player.client});
    if(laptop?.pending)query.set('listening',laptop.pending);
    const state=await (await fetch('/api/state?'+query,{cache:'no-store'})).json();
    if(!inputOnly){
      const welcome=!laptopMode && !welcomePlayed && new URLSearchParams(location.search).get('welcome')!=='off';
      await player.sync(state,welcome);
      if(player.welcome)welcomePlayed=true;
    }
    if(state.last?.motion_error && state.last.id!==lastMotionFailure){
      lastMotionFailure=state.last.id;
      message(state.last.motion_error,5000);
    }
    if(stopButton)stopButton.hidden=inputOnly || state.reply_cancel!==true || state.stream?.owned || !player.owns(state.stream?.id);
    const audible=Boolean(player.current());
    const buffering=Boolean(state.stream && player.id===state.stream.id && player.next && !audible
      && !player.clips.length && (!state.stream.complete || player.next<state.stream.ready));
    if(!laptopMode && !inputOnly && !player.early && state.stream?.buffered && !state.stream.complete)
      message('Preparing a continuous reply…',500);
    laptop?.sync(state,audible,inputOnly,buffering || (!player.early && state.stream?.buffered && !state.stream.complete));
    if(laptop && state.stream?.id && state.stream.id===player.cancelledTurn)laptop.describe('Stopping reply…');
    if(!laptopMode && buffering)message('Preparing the next phrase…',450);
  }catch(e){
    if(stopButton)stopButton.hidden=true;
    if(laptop){laptop.listen(false);laptop.describe('Uno Q connection interrupted');}
    message(e.message);
  }finally{busy=false;}
}
function micError(error,device='microphone') {
  if(error.name==='NotAllowedError')return 'Allow '+device+' access in this browser, then try again.';
  if(error.name==='NotFoundError')return 'No '+device+' was found on this display.';
  return error.message;
}
gate.addEventListener('click',async()=>{
  gate.disabled=true;
  try{
    audio??=new (window.AudioContext||window.webkitAudioContext)();
    await audio.resume();
    player??=new PhrasePlayer(audio,post,neutral);
    if(laptop || faceOnly){
      micButton.hidden=faceOnly;
      document.querySelector('#micStatus').hidden=faceOnly;
      cameraButton.hidden=inputOnly || !window.isSecureContext || !navigator.mediaDevices?.getUserMedia;
      document.querySelector('#laptopControls').hidden=false;
    }
    if(laptop){
      try{await laptop.start(audio);}
      catch(error){laptop.describe('Microphone off');message(micError(error),6000);}
      if(laptop.wakeMode && !gaze.stream && !inputOnly){
        try{await gaze.start();}catch(error){message(micError(error,'camera'),5500);}
      }
    }
    gate.hidden=true;await poll();pollTimer??=setInterval(poll,90);
  }catch(e){gate.hidden=false;message(micError(e),6000);}
  finally{gate.disabled=false;}
});
micButton.addEventListener('click',async()=>{
  micButton.disabled=true;
  try{
    if(laptop.stream)laptop.stop();
    else {await audio.resume();await laptop.start(audio);await poll();}
  }catch(e){message(micError(e));}
  finally{micButton.disabled=false;}
});
// The walk-up demo page (professor_action/live_page.html) can switch speech processing off and on.
window.addEventListener('message',async({origin,data})=>{
  if(origin!==location.origin || data?.source!=='professor-page' || data.kind!=='mic' || !laptop)return;
  try{
    if(!data.on){if(laptop.stream)laptop.stop();else laptop.emit('mic',{on:false});}
    else if(audio && !laptop.stream){await audio.resume();await laptop.start(audio);await poll();}
  }catch(e){message(micError(e));laptop.emit('mic',{on:false});}
});
stopButton?.addEventListener('click',async()=>{
  stopButton.disabled=true;
  try{
    if(await player.cancelCurrent()){
      stopButton.hidden=true;
      laptop?.describe('Stopping reply…');
    }
    await poll();
  }catch(error){message(error.message,5000);}
  finally{stopButton.disabled=false;}
});
cameraButton.addEventListener('click',async()=>{
  cameraButton.disabled=true;
  try{
    if(gaze.stream)gaze.stop();
    else await gaze.start();
  }catch(error){message(micError(error,'camera'),5500);}
  finally{cameraButton.disabled=false;}
});
window.addEventListener('pagehide',()=>{player?.reset();laptop?.close();gaze.close();});
let hold,pressed=false,recordToken=null;
async function finishRecording(token){
  try{await post('/api/mic/stop',{token});message('Thinking…');}catch(e){message(e.message);}
}
canvas.addEventListener('contextmenu',e=>e.preventDefault());
canvas.addEventListener('pointerdown',e=>{
  if(laptopMode||faceOnly||!audio||pressed)return; pressed=true;canvas.setPointerCapture(e.pointerId);
  hold=setTimeout(async()=>{
    try{const r=await post('/api/mic/start',{});recordToken=r.token;
      if(pressed)message('Listening…',0);
      else{recordToken=null;await finishRecording(r.token);}
    }catch(e){message(e.message);}
  },350);
});
function release(){
  pressed=false;clearTimeout(hold);
  if(recordToken){const token=recordToken;recordToken=null;finishRecording(token);}
}
canvas.addEventListener('pointerup',release);canvas.addEventListener('pointercancel',release);
createPortrait(canvas).then(scene=>{
  portrait=scene;gate.disabled=false;
  laptop?.preload();
  gate.textContent=laptopMode?(laptop.wakeMode?'Start the professor':laptop.voice==='piper'?'Start with Piper test voice':'Start conversation'):'Tap to enable voice';
  document.body.dataset.ready='true';requestAnimationFrame(draw);
}).catch(e=>{gate.textContent='Face could not be loaded';message(String(e.message||e),0);});
