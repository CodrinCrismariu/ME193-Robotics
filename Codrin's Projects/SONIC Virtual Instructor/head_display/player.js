// Keep a single Web Audio clock for the face and all audible phrases.
export class PhrasePlayer {
  constructor(audio, post, neutral) {
    this.audio=audio; this.post=post; this.neutral=neutral;
    this.client=sessionStorage.getItem('instructor-display') || (crypto.randomUUID?.() || String(Math.random()).slice(2));
    sessionStorage.setItem('instructor-display',this.client);
    const mode=new URLSearchParams(location.search).get('playback');
    this.early=mode==='early';
    this.responsive=mode==='responsive'||mode==='prepared';
    this.prepareMedia=mode==='prepared';
    this.bufferBudget=mode==='buffered'?Infinity:1.0;
    this.strict=new URLSearchParams(location.search).get('playback')==='continuous';
    this.id=null; this.next=0; this.clips=[]; this.decoded=new Map();
    this.acknowledge=[]; this.lastEnd=0; this.log=[]; this.welcome=false;
    this.generation=0; this.reservedTurn=null; this.cancelledTurn=null;
    this.revision=0; this.clockTimer=null;
    this.audio.addEventListener?.('statechange',()=>{
      this.checkOutputClock();
    });
  }
  reset(id=null, index=0) {
    this.generation++;
    this.reservedTurn=null;
    for(const clip of this.clips) {
      this.reportPlayback(clip,false);
      clip.source.onended=null;
      try { clip.source.stop(); } catch {}
    }
    this.neutral();
    this.stopClockMonitor();
    this.firstReady=null;
    this.id=id; this.next=index; this.clips=[]; this.decoded.clear();
    this.acknowledge=[]; this.lastEnd=0; this.welcome=false; this.whole=false;
    if(id){this.log=[];window.instructorPlayback=this.log;}
  }
  owns(id){return Boolean(id && this.reservedTurn===id && this.cancelledTurn!==id);}

  async cancelCurrent() {
    const id=this.reservedTurn;
    if(!this.owns(id))return false;
    const result=await this.post('/api/cancel',{turn:id,player:this.client});
    if(result.ok){
      this.cancelledTurn=id;
      if(this.id===id)this.reset();
    }
    return result.ok===true;
  }
  current(){
    if(this.audio.state!=='running')return;
    const now=this.outputTime();
    return this.clips.find(c=>now>=c.start && now<c.end);
  }
  outputTime(){
    const stamp=this.audio.getOutputTimestamp?.();
    return stamp && stamp.performanceTime>0 && Number.isFinite(stamp.contextTime)
      ? Math.min(this.audio.currentTime,stamp.contextTime) : this.audio.currentTime;
  }
  stopClockMonitor(){
    if(this.clockTimer!==null)clearInterval(this.clockTimer);
    this.clockTimer=null;
  }
  checkOutputClock(){
    const now=this.outputTime(), wall=performance.now();
    if(now>this.lastOutput+.0001){
      this.lastAdvanced=wall;
      this.hasAdvanced=true;
    }
    this.lastOutput=now;
    const advancing=this.hasAdvanced && this.audio.state==='running' && wall-this.lastAdvanced<105;
    for(const clip of this.clips){
      if(!clip.activity)continue;
      const playing=advancing && now>=clip.start && now<clip.end;
      if(playing!==clip.reported || (playing && wall-clip.lastReport>=140)){
        this.reportPlayback(clip,playing,now);
      }
    }
  }
  watchOutputClock(){
    if(this.clockTimer!==null)return;
    this.lastOutput=this.outputTime();
    this.lastAdvanced=performance.now();this.hasAdvanced=false;
    this.clockTimer=setInterval(()=>this.checkOutputClock(),40);
  }
  async fetchClip(id, part, displayVoice=false) {
    const url='/turn/'+id+'/'+(part===null?'':part+'/');
    const read=async (path,type)=>{
      const response=await fetch(url+path+(displayVoice?'?source=display':''));
      if(!response.ok)throw Error('Speech segment could not be loaded.');
      return type==='json'?response.json():this.audio.decodeAudioData(await response.arrayBuffer());
    };
    const [data,wav]=await Promise.all([read('face.json','json'),read('voice.wav','audio')]);
    return {data,wav,displayVoice};
  }
  prefetch(s){
    for(let i=this.next;i<this.next+3;i++) {
      const prepared=this.prepareMedia && Boolean(s.display_prepared?.includes(i));
      if(i>=s.ready && !prepared)continue;
      const previous=this.decoded.get(i);
      if(previous && !(previous.error && previous.preloaded && i<s.ready))continue;
      const id=this.id, entry={preloaded:i>=s.ready};
      this.decoded.set(i,entry);
      entry.pending=this.fetchClip(id,i,prepared||s.display_clips?.includes(i))
        .then(clip=>Object.assign(entry,clip),error=>{entry.error=error;});
    }
  }
  reportPlayback(clip,playing,now=this.outputTime()) {
    if(!clip.activity)return;
    clip.reported=playing;clip.lastReport=performance.now();
    this.revision=Math.max(this.revision+.001,performance.timeOrigin+performance.now());
    this.post('/api/playback',{turn:clip.id,part:clip.part==='whole'?null:clip.part,player:this.client,
      revision:this.revision,playing:playing&&now<clip.end,clockHeartbeat:true,delay:Math.max(0,clip.start-now),
      offset:Math.max(clip.offset,now-clip.at),rtt:Math.min(.3,clip.rtt)}).catch(()=>{});
  }
  schedule(id,part,clip,at,offset=0,activity=false,rtt=0) {
    const source=this.audio.createBufferSource();
    source.buffer=clip.wav;source.connect(this.audio.destination);
    const end=at+clip.wav.duration-offset;
    const slot={id,part,source,data:clip.data,at:at-offset,start:at,offset,end,activity,rtt,reported:false,lastReport:0};
    this.clips.push(slot);
    const timing={id,part,start:at,epoch:Date.now()/1000+at-this.audio.currentTime,offset,seconds:clip.wav.duration-offset,gap:this.lastEnd?Math.max(0,at-this.lastEnd):0};
    if(clip.displayVoice)timing.displayVoice=true;
    if(clip.preloaded)timing.preloaded=true;
    const stamp=this.audio.getOutputTimestamp?.();
    if(stamp && stamp.performanceTime>0 && Number.isFinite(stamp.contextTime))
      timing.outputEpoch=(performance.timeOrigin+stamp.performanceTime)/1000+at-stamp.contextTime;
    this.log.push(timing);this.lastEnd=end;
    source.onended=()=>{
      if(this.id!==id)return;
      this.reportPlayback(slot,false);
      this.clips=this.clips.filter(x=>x!==slot);
      if(!this.clips.some(c=>c.activity))this.stopClockMonitor();
      if(!this.current())this.neutral();
      if(part===null){this.welcome=false;return;}
      this.acknowledge.push(part);
    };
    source.start(at,offset);
    if(activity){this.watchOutputClock();this.checkOutputClock();}
    document.body.dataset.played=id;
  }
  async sync(state,allowWelcome){
    const s=state.stream;
    if(!s) {
      if(this.id && !(this.welcome && !state.current))this.reset();
      if(allowWelcome && !state.current && state.turn==='welcome' && !this.welcome){
        this.reset('welcome');this.welcome=true;
        const clip=await this.fetchClip('welcome',null);
        const sent=performance.now();
        const ack=await this.post('/api/play',{turn:'welcome',player:this.client,activity:true,clockHeartbeat:true});
        if(ack.play)this.schedule('welcome',null,clip,this.audio.currentTime+.06,0,ack.activity,(performance.now()-sent)/1000);
        else this.reset();
      }
      return;
    }
    if(s.id===this.cancelledTurn)return;
    if(this.id!==s.id)this.reset(s.id,s.ended+1);
    if(s.owned)return;
    const generation=this.generation;
    if(s.ready && this.firstReady==null)this.firstReady=this.audio.currentTime;
    const budget=this.responsive ? s.responsive_budget ?? this.bufferBudget : this.bufferBudget;
    if(this.prepareMedia)this.prefetch(s);
    // Release the first hold early only when both opening clips can play on the shared clock.
    const openingPair=this.prepareMedia && this.next===0 && s.ready>=2
      && this.decoded.get(0)?.wav && this.decoded.get(1)?.wav;
    if(s.buffered && !s.complete && !this.early && !this.strict && !openingPair &&
       (this.firstReady==null || this.audio.currentTime-this.firstReady<budget)){
      this.prefetch(s);
      return;
    }
    if(this.strict && !s.segmented){
      if(!s.complete)return;
      if(this.acknowledge.length){
        const confirmed=await this.post('/api/ended',{turn:s.id,player:this.client});
        if(this.generation!==generation)return;
        if(confirmed.ok)this.acknowledge=[];
      }
      if(this.whole)return;
      const clip=await this.fetchClip(s.id,null);
      if(this.generation!==generation)return;
      const begin=this.audio.currentTime;
      const sent=performance.now();
      const ack=await this.post('/api/play',{turn:s.id,player:this.client,activity:true,clockHeartbeat:true});
      if(!ack.play || this.generation!==generation)return;
      this.reservedTurn=s.id;
      const now=this.audio.currentTime, target=now+ack.start_in-(now-begin)/2;
      const offset=ack.activity?0:Math.min(Math.max(0,now-target),Math.max(0,clip.wav.duration-.02));
      this.whole=true;
      this.schedule(s.id,'whole',clip,Math.max(now,target),offset,ack.activity,(performance.now()-sent)/1000);
      return;
    }
    while(this.acknowledge.length){
      const part=this.acknowledge[0];
      const ack=await this.post('/api/ended',{turn:s.id,player:this.client,part});
      if(this.generation!==generation)return;
      if(!ack.ok)break;
      this.acknowledge.shift();
    }
    this.next=Math.max(this.next,s.ended+1);
    this.prefetch(s);
    while(this.next<s.ready && this.lastEnd-this.audio.currentTime<.52) {
      const part=this.next, clip=this.decoded.get(part);
      if(!clip)return;
      if(!clip.wav && clip.pending)await clip.pending;
      if(this.generation!==generation)return;
      if(clip.error){this.decoded.delete(part);throw clip.error;}
      if(!clip.wav)return;
      const began=this.audio.currentTime;
      // The display-hosted WAV is already decoded and reports its actual start.
      const lead=Math.max(clip.displayVoice ? .04 : .10,this.lastEnd-began);
      const sent=performance.now();
      const ack=await this.post('/api/play',{turn:s.id,part,player:this.client,lead,activity:true,clockHeartbeat:true});
      if(!ack.play || this.generation!==generation)return;
      this.reservedTurn=s.id;
      const now=this.audio.currentTime;
      let target=now+ack.start_in-(now-began)/2;
      if(this.lastEnd && Math.abs(target-this.lastEnd)<.035 && this.lastEnd>now)target=this.lastEnd;
      // Clock-aware motion follows the audio that actually plays, even after a slow reservation.
      const offset=ack.activity?0:Math.max(0,now-target);
      const at=ack.activity?Math.max(target,now,this.lastEnd):Math.max(target,now);
      if(offset<clip.wav.duration)this.schedule(s.id,part,clip,at,offset,ack.activity,(performance.now()-sent)/1000);
      else this.acknowledge.push(part);
      this.decoded.delete(part);this.next++;this.prefetch(s);
    }
  }
}

