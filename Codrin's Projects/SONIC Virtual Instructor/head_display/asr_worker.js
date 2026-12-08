// This worker owns the microphone samples and the resident Whisper session.
globalThis.module={exports:{}};
importScripts('./asr/path-posix.js');
const browserPath=globalThis.module.exports;
delete globalThis.module;
// Emscripten's pinned build uses the Node path helpers even with a browser MEMFS.
globalThis.require=name=>{
  if(name==='path')return browserPath;
  throw Error('Unavailable browser module: '+name);
};
importScripts('./asr/sherpa-onnx-wasm-browser.js', './asr/sherpa-onnx-asr.js');

const names=['tiny.en-encoder.int8.onnx','tiny.en-decoder.int8.onnx','tiny.en-tokens.txt'];
const base=new URL('./asr/',self.location.href);

async function load(){
  const runtime=await Module({locateFile:name=>new URL(name,base).href});
  await Promise.all(names.map(async name=>{
    const response=await fetch(new URL(name,base),{credentials:'same-origin'});
    if(!response.ok)throw Error('Missing display speech model: '+name);
    runtime.FS.writeFile('/'+name,new Uint8Array(await response.arrayBuffer()),{canOwn:true});
  }));
  const recognizer=new OfflineRecognizer({
    featConfig:{sampleRate:16000,featureDim:80},
    modelConfig:{numThreads:1,provider:'cpu',tokens:'/'+names[2],
      whisper:{encoder:'/'+names[0],decoder:'/'+names[1],language:'en',task:'transcribe',
               enableSegmentTimestamps:1}}
  },runtime);
  if(!recognizer.handle)throw Error('Could not initialize the display speech model.');
  for(const name of names)runtime.FS.unlink('/'+name);
  return recognizer;
}

const resident=load();
resident.then(()=>postMessage({type:'ready'}),error=>postMessage({type:'failed',error:String(error.message||error)}));
onmessage=async ({data})=>{
  if(data.type!=='decode')return;
  const {id,rate,samples}=data;
  let stream;
  try{
    if(!(samples instanceof Float32Array) || rate<8000 || rate>96000 ||
       samples.length<rate*.1 || samples.length>rate*15)
      throw Error('Invalid microphone samples.');
    const recognizer=await resident;
    const started=performance.now();
    stream=recognizer.createStream();
    stream.acceptWaveform(rate,samples);
    recognizer.decode(stream);
    const text=recognizer.getResult(stream).text.trim().replace(/\s+/g,' ');
    postMessage({type:'result',id,text,decodeMs:performance.now()-started});
  }catch(error){
    postMessage({type:'result',id,error:String(error.message||error)});
  }finally{stream?.free();}
};
