import {DisplayRecognizer} from './client_asr.js';

// "Hey Chris" as speech recognition actually writes it: Kris, Christ, Cris, Krish, ... near the start of the utterance.
// Either a greeting before the name ("hey Chris") or the name used to address him ("Chris, ..."), so that
// "Chris said ..." or "Kris Kringle" in passing chatter does not wake the professor.
const WAKE=/(?:^|[\s,.!?])(?:(?:hey|hay|hi|hiya|okay|ok|yo|hello|a|eh)[\s,.!-]+(?:chris|kris|cris|christ|krist|crist|kriss|chriss|krish|chrissy)\b|(?:chris|kris|cris|christ|krist|crist|kriss|chriss|krish|chrissy)(?=[,.!?:]|$))[\s,.!?:-]*/i;

export function wakePhrase(text){
  const match=WAKE.exec(text);
  if(!match || match.index>24)return {matched:false,rest:text.trim()};
  return {matched:true,rest:text.slice(match.index+match[0].length).trim()};
}

export class LaptopVoice {
  constructor(status,button){
    const options=new URLSearchParams(location.search);
    this.status=status;
    this.button=button;
    this.tutor=options.get('tutor')==='fast'?'fast':'full';
    this.voice=options.get('voice')==='piper'?'piper':'professor';
    this.wakeMode=options.get('wake')==='chris';
    this.awakeUntil=0;
    this.faceGate=null;
    this.heard=document.querySelector('#heard');
    this.listening=false;
    this.session=0;
    this.submitting=false;
    this.lastError='';
  }

  emit(kind,detail={}){
    try{window.parent?.postMessage({source:'professor-voice',kind,...detail,at:Date.now()},location.origin);}catch{}
  }

  idleText(){return this.wakeMode?(performance.now()<this.awakeUntil?'Yes? I’m listening…':'Say “Hey Chris” to ask me something'):'Listening';}

  describe(text){if(this.status.textContent!==text)this.status.textContent=text;}

  preload(){
    if(window.isSecureContext && (!this.recognizer || this.recognizer.failure))
      this.recognizer=new DisplayRecognizer();
  }

  async start(audio){
    if(!window.isSecureContext || !navigator.mediaDevices?.getUserMedia)
      throw Error('Use the local display link or trusted HTTPS to enable the microphone.');
    this.preload();
    this.audio=audio;
    if(this.wakeMode)this.loadFillers(audio);
    const current=++this.session;
    this.describe('Loading speech model…');
    const stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,
      noiseSuppression:true,autoGainControl:true},video:false});
    if(current!==this.session){for(const track of stream.getTracks())track.stop();return;}
    this.stream=stream;
    try{
      this.module??=audio.audioWorklet.addModule('/speech-input.js').catch(error=>{this.module=null;throw error;});
      await Promise.all([this.module,this.recognizer.ready]);
      if(current!==this.session)return;
      this.input=audio.createMediaStreamSource(stream);
      this.worklet=new AudioWorkletNode(audio,'instructor-speech-input',{
        numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1]});
      this.quietGain=audio.createGain();
      this.quietGain.gain.value=0;
      this.input.connect(this.worklet).connect(this.quietGain).connect(audio.destination);
      this.worklet.port.onmessage=({data})=>{
        if(current!==this.session)return;
        if(data.type==='onset'){
          this.discardPreview();
          this.describe('Hearing you…');
        }else if(data.type==='quiet')this.describe(this.idleText());
        else if(data.type==='resumed')this.discardPreview();
        else if(data.type==='preview' && !this.previewWork){
          this.recognizePreview(data);
        }else if(data.type==='utterance')this.submit(data,current);
      };
      stream.getAudioTracks()[0].addEventListener('ended',()=>{if(current===this.session)this.stop();});
      this.lastError='';
      this.button.textContent='Mute mic';
      this.button.setAttribute('aria-pressed','true');
      this.describe('Connecting to the Uno Q…');
      this.emit('mic',{on:true});
    }catch(error){this.stop();throw error;}
  }

  stop(){
    this.session++;
    this.listen(false);
    if(this.worklet)this.worklet.port.onmessage=null;
    this.input?.disconnect();this.worklet?.disconnect();this.quietGain?.disconnect();
    for(const track of this.stream?.getTracks()||[])track.stop();
    this.input=null;this.worklet=null;this.stream=null;this.discardPreview();
    this.submitting=false;
    this.button.textContent='Enable mic';
    this.button.setAttribute('aria-pressed','false');
    this.describe('Microphone off');
    this.emit('mic',{on:false});
  }

  // Short thinking sounds in the professor's voice, played the moment a question is accepted.
  loadFillers(audio){
    if(this.fillers)return;
    this.fillers=fetch('/display/fillers/fillers.json').then(r=>r.ok?r.json():[]).then(list=>Promise.all(
      list.filter(f=>!/good one|nice/i.test(f.text)).map(f=>fetch('/display/fillers/'+f.file)
        .then(r=>r.arrayBuffer()).then(b=>audio.decodeAudioData(b))
        .then(async buffer=>({...f,buffer,data:f.face?await fetch('/display/fillers/'+f.face).then(r=>r.ok?r.json():null):null})))))
      .catch(()=>[]);
  }

  async playFiller(words){
    if(!this.fillers || !this.audio || words<=3)return;
    const all=await this.fillers;
    const long=words>=8;
    const pool=all.filter(f=>long || !/think/i.test(f.text)).filter(f=>f.file!==this.lastFiller);
    if(!pool.length)return;
    const pick=pool[Math.floor(Math.random()*pool.length)];
    this.lastFiller=pick.file;
    const source=this.audio.createBufferSource();
    source.buffer=pick.buffer;
    source.connect(this.audio.destination);
    const at=this.audio.currentTime+.02;
    source.start(at);
    // The face animates the filler like any other clip (see face.js draw()).
    if(pick.data)this.filler={data:pick.data,at,end:at+pick.buffer.duration};
    this.emit('filler',{text:pick.text});
  }

  fillerClip(now){
    const f=this.filler;
    return f && now>=f.at && now<f.end ? f : undefined;
  }

  close(){this.stop();this.recognizer?.close();this.recognizer=null;}

  prepareTutor(id,prompt){
    return fetch('/api/prepare',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({id,prompt})}).catch(()=>{});
  }

  recognizePreview(data){
    const preview={};
    const work=this.recognizer.decode(data.pcm,data.rate).then(result=>{
      if(this.preview===preview && this.listening && !this.submitting && this.prepareEnabled
         && this.tutor==='full' && crypto.randomUUID && /[\p{L}\p{N}]/u.test(result.text)
         && result.text.length<=640){
        preview.id=crypto.randomUUID().replaceAll('-','');
        preview.offered=this.prepareTutor(preview.id,result.text);
      }
      return {result};
    },error=>({error}));
    preview.decoded=this.previewWork=work;
    this.preview=preview;
    work.then(()=>{if(this.previewWork===work)this.previewWork=null;});
  }

  discardPreview(){
    const preview=this.preview;
    this.preview=null;
    if(preview?.offered)preview.offered.then(()=>this.prepareTutor(preview.id,null));
  }

  listen(on){
    if(this.listening===on)return;
    this.listening=on;
    // Early mode decodes at the first pause; wake mode uses it to know about "Hey Chris" by the endpoint.
    const listen=(this.prepareEnabled || this.wakeMode) && this.recognizer?.native ? 'listen-early' : 'listen';
    this.worklet?.port.postMessage(on?listen:'pause');
    if(on)this.describe(this.lastError ? this.lastError+' · '+this.idleText() : this.idleText());
    else this.discardPreview();
  }

  async submit(data,current){
    this.listening=false;
    this.submitting=true;
    this.lastError='';
    this.heard.textContent='';
    this.describe('Transcribing on this display…');
    const committedAt=performance.now();
    const preview=data.reuse ? this.preview : null;
    const reused=Boolean(preview);
    if(!reused)this.discardPreview();
    try{
      let result;
      if(preview){
        const decoded=await preview.decoded;
        if(decoded.error)throw decoded.error;
        result=decoded.result;
      }else result=await this.recognizer.decode(data.pcm,data.rate);
      if(current!==this.session)return;
      if(!/[\p{L}\p{N}]/u.test(result.text))throw Error('No clear speech detected.');
      let prompt=result.text;
      if(this.wakeMode){
        const wake=wakePhrase(result.text);
        const awake=performance.now()<this.awakeUntil;
        const near=!this.faceGate || this.faceGate();
        this.emit('heard',{text:result.text,wake:wake.matched,awake,near,decodeMs:result.decodeMs});
        if((!wake.matched && !awake) || !near){
          // Ordinary classroom chatter: drop it quietly and keep listening.
          this.describe(wake.matched && !near ? 'Step a little closer and say “Hey Chris” again' : this.idleText());
          return;
        }
        if(wake.matched && !/[\p{L}\p{N}]{2}/u.test(wake.rest)){
          this.awakeUntil=performance.now()+7000;
          this.describe(this.idleText());
          this.emit('awake');
          return;
        }
        this.awakeUntil=0;
        prompt=wake.matched?wake.rest:result.text;
        prompt=prompt.charAt(0).toUpperCase()+prompt.slice(1);
        this.playFiller(prompt.split(/\s+/).length);
        this.emit('question',{text:prompt});
      }
      this.heard.textContent='You said “'+prompt+'”';
      this.heard.dataset.decodeMs=result.decodeMs.toFixed(1);
      this.heard.dataset.backend=result.backend;
      this.heard.dataset.model=result.model ?? 'Whisper tiny.en';
      this.heard.dataset.afterEndpointMs=(performance.now()-committedAt).toFixed(1);
      this.heard.dataset.speechEndEpochMs=(performance.timeOrigin+committedAt-data.quietMs).toFixed(1);
      this.heard.dataset.reusedPreview=String(reused);
      this.describe('Thinking…');
      const command={prompt,voice:this.voice,tutor:this.tutor};
      if(preview?.id)command.preview=preview.id;
      const response=await fetch('/api/cmd',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify(command)});
      const job=await response.json();
      if(!response.ok)throw Error(job.error||'Could not send the recognized text.');
      if(current!==this.session)return;
      this.preview=null;
      this.pending=job.id;
      this.submittedAt=performance.now();
    }catch(error){
      if(current===this.session){this.lastError=error.message;if(this.stream)this.describe(error.message);}
    }finally{if(current===this.session){this.discardPreview();this.submitting=false;}}
  }

  sync(state,playing,inputOnly,buffering=false){
    this.prepareEnabled=state.tutor_preview===true;
    if(this.pending && state.last?.id===this.pending){
      if(state.last.state==='error')this.lastError=state.last.error;
      this.pending=null;
    }
    if(this.pending && state.state==='idle' && !state.current && !state.queued && performance.now()-this.submittedAt>3000)
      this.pending=null;
    if(!this.stream || !this.worklet)return;
    const available=!this.pending && !this.submitting && !playing && state.state==='idle'
      && !state.queued && !state.current && state.tutor_ready!==false;
    this.listen(available);
    if(!available && !this.submitting){
      const labels={planning:'Thinking…',synthesizing:'Preparing speech…',animating:'Preparing the face…',
        'generating motion':'Preparing movement…','generating Kimodo motion':'Preparing movement…',
        moving:'Carrying out movement',speaking:'Speaking',
        'ready for iPad':inputOnly?'Ready for iPad playback':'Starting playback…',displaying:'Updating the LED matrix…'};
      this.describe(playing?'Speaking':state.tutor_ready===false?'Warming up the tutor…':
        buffering?'Preparing the next phrase…':(labels[state.state]||'Waiting for the Uno Q…'));
    }
  }
}
