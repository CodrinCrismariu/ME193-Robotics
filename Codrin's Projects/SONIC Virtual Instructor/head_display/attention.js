const bounded=(value,min,max)=>Math.max(min,Math.min(max,value));
function ease(value){
  const x=bounded(value,0,1);
  return x*x*(3-2*x);
}

export function chooseFace(detections,width,height,previous){
  const faces=[];
  for(const {boundingBox:box,categories} of detections){
    if(!box || !categories?.length || box.width<12 || box.height<12)continue;
    const size=box.width*box.height/(width*height);
    faces.push({
      // Camera input is unmirrored, while the avatar faces back toward its viewer.
      x:bounded(1-2*(box.originX+box.width/2)/width,-1,1),
      y:bounded(2*(box.originY+box.height*.43)/height-1,-1,1),
      size, quality:categories[0].score
    });
  }
  if(!faces.length)return null;
  return faces.reduce((best,face)=>{
    const score=f=>Math.sqrt(f.size)*f.quality*(previous
      ? 1+2*Math.exp(-Math.hypot(f.x-previous.x,f.y-previous.y)*4)
      : 1);
    return score(face)>score(best)?face:best;
  });
}

export class PortraitAttention {
  constructor(reduced=false){
    this.reduced=reduced;
    this.last=0;
    this.yaw=0;
    this.pitch=0;
    this.eyeYaw=0;
    this.eyePitch=0;
    this.engagedAt=-10000;
    this.engaged=false;
    this.nextBlink=null;
  }

  step(now,target,speaking=false){
    const dt=this.last?bounded((now-this.last)/1000,0,.08):1/60;
    this.last=now;
    if(target && !this.engaged)this.engagedAt=now;
    this.engaged=Boolean(target);
    const t=now/1000;
    const life=this.reduced?0:1;
    if(this.nextBlink===null || now-this.nextBlink>205)this.nextBlink=now+2800+Math.random()*3100;
    const blinkAge=now-this.nextBlink;
    const blink=life*ease(blinkAge/55)*(1-ease((blinkAge-80)/125));
    const engaged=(now-this.engagedAt)/1000;
    const greeting=engaged<.75?.028*Math.sin(Math.PI*engaged/.75)**2:0;
    const drift=life*(target ? .007 : .019);
    const headYaw=(target?.x||0)*.26+drift*Math.sin(t*.59+.4);
    const headPitch=(target?.y||0)*.14+life*(greeting+.010*Math.sin(t*.78));
    const eyeYaw=(target?.x||0)*.36+life*.013*Math.sin(t*.41+.9);
    const eyePitch=(target?.y||0)*.18+life*.008*Math.sin(t*.98);
    const headGain=1-Math.exp(-dt*4.8),eyeGain=1-Math.exp(-dt*14);
    this.yaw+=(headYaw-this.yaw)*headGain;
    this.pitch+=(headPitch-this.pitch)*headGain;
    this.eyeYaw+=(eyeYaw-this.eyeYaw)*eyeGain;
    this.eyePitch+=(eyePitch-this.eyePitch)*eyeGain;
    return {yaw:this.yaw,pitch:this.pitch,
      roll:life*(.011*Math.sin(t*.47)-this.yaw*.085),
      eyeYaw:this.eyeYaw-this.yaw,eyePitch:this.eyePitch-this.pitch,
      blink,
      rise:life*(speaking?.0011:.0022)*Math.sin(t*1.41)};
  }
}

export class AudienceCamera {
  constructor(status){
    this.status=status;
    this.video=document.createElement('video');
    this.video.muted=true;
    this.video.playsInline=true;
    this.generation=0;
    this.next=0;
    this.lastVideoTime=-1;
    this.lastSeen=0;
  }

  async load(){
    const moduleUrl='/display/camera/vision_bundle.mjs';
    const {FilesetResolver,FaceDetector}=await import(moduleUrl);
    const vision=await FilesetResolver.forVisionTasks('/display/camera/wasm');
    return FaceDetector.createFromOptions(vision,{
      baseOptions:{modelAssetPath:'/display/camera/blaze_face_short_range.tflite',delegate:'CPU'},
      runningMode:'VIDEO',minDetectionConfidence:.61
    });
  }

  async start(){
    if(!window.isSecureContext || !navigator.mediaDevices?.getUserMedia)
      throw Error('The camera needs the local display link or trusted HTTPS.');
    const generation=++this.generation;
    const stream=await navigator.mediaDevices.getUserMedia({
      audio:false,video:{facingMode:'user',width:{ideal:320},height:{ideal:240},frameRate:{ideal:15,max:24}}
    });
    if(this.generation!==generation){for(const track of stream.getTracks())track.stop();return;}
    this.stream=stream;
    try{
      this.detector??=await this.load();
      if(this.generation!==generation)return;
      this.video.srcObject=stream;
      await this.video.play();
      if(this.generation!==generation)return;
      this.lastVideoTime=-1;
      stream.getVideoTracks()[0].addEventListener('ended',()=>{if(this.generation===generation)this.stop();});
      this.status(true);
    }catch(error){this.stop();throw error;}
  }

  stop(){
    this.generation++;
    for(const track of this.stream?.getTracks()||[])track.stop();
    this.stream=null;
    this.video.pause();
    this.video.srcObject=null;
    this.target=null;
    this.status(false);
  }

  close(){this.stop();this.detector?.close();this.detector=null;}

  observe(now){
    if(this.stream && this.video.readyState>=2 && now>=this.next && this.video.currentTime!==this.lastVideoTime){
      this.next=now+125;
      this.lastVideoTime=this.video.currentTime;
      try{
        const {detections}=this.detector.detectForVideo(this.video,now);
        const target=chooseFace(detections,this.video.videoWidth,this.video.videoHeight,this.target);
        if(target){this.lastSeen=now;this.target=target;}
      }catch(error){this.stop();this.status(false,error);}
    }
    if(now-this.lastSeen>680)this.target=null;
    return this.target;
  }
}
