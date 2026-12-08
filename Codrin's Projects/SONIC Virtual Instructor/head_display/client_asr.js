class BrowserRecognizer {
  constructor(){
    this.worker=new Worker('/display/asr-worker.js');
    this.calls=new Map();
    this.next=0;
    this.ready=new Promise((resolve,reject)=>{
      this.worker.onmessage=({data})=>{
        if(data.type==='ready'){resolve();return;}
        if(data.type==='failed'){this.fail(data.error);reject(this.failure);return;}
        if(data.type!=='result')return;
        const call=this.calls.get(data.id);
        if(!call)return;
        this.calls.delete(data.id);
        if(data.error)call.reject(Error(data.error));
        else call.resolve(data);
      };
      this.worker.onerror=()=>{
        this.fail('Could not start the on-device speech recognizer.');
        reject(this.failure);
      };
    });
    // Preloading may fail before the user opens the microphone.
    this.ready.catch(()=>{});
  }
  fail(reason){
    this.failure=Error(reason);
    for(const call of this.calls.values())call.reject(this.failure);
    this.calls.clear();
    this.worker.terminate();
  }
  async decode(samples,rate){
    await this.ready;
    if(this.failure)throw this.failure;
    const id=++this.next;
    return new Promise((resolve,reject)=>{
      this.calls.set(id,{resolve,reject});
      try{this.worker.postMessage({type:'decode',id,samples,rate},[samples.buffer]);}
      catch(error){this.calls.delete(id);reject(error);}
    });
  }
  close(){this.fail('Speech recognizer closed.');}
}

export class DisplayRecognizer {
  constructor(){
    this.ready=this.configure();
    this.ready.catch(()=>{});
  }

  get failure(){return this.closed || this.browser?.failure;}

  async configure(){
    const status=await fetch('/display/asr/status',{cache:'no-store'})
      .then(response=>response.ok?response.json():null).catch(()=>null);
    if(this.closed)throw this.closed;
    this.native=status?.native===true;
    if(!this.native)await this.browserRecognizer().ready;
  }

  browserRecognizer(){
    this.browser??=new BrowserRecognizer();
    return this.browser;
  }

  async decode(samples,rate){
    await this.ready;
    if(this.failure)throw this.failure;
    if(this.native){
      try{
        const response=await fetch('/display/asr/recognize',{
          method:'POST',
          headers:{'Content-Type':'application/octet-stream','X-Audio-Sample-Rate':String(rate)},
          body:samples,
          signal:AbortSignal.timeout?.(8000)
        });
        if(response.ok)return await response.json();
      }catch{}
    }
    if(this.closed)throw this.closed;
    const result=await this.browserRecognizer().decode(samples,rate);
    return {...result,backend:'wasm'};
  }

  close(){
    this.closed=Error('Speech recognizer closed.');
    this.browser?.close();
  }
}
