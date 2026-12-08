"""Time real pretrained model outputs on the Uno Q. Run one candidate at a time."""
import argparse
import json
import os
from pathlib import Path
import re
import time
import unicodedata
from urllib.request import Request,urlopen

import numpy as np
import soundfile as sf


def peak_mib():
    if os.name=="nt":
        import psutil
        return psutil.Process().memory_info().peak_wset/1048576
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def post(url,obj):
    return urlopen(Request(url,json.dumps(obj).encode(),{"Content-Type":"application/json"}),timeout=300)


def tutor_url():
    for folder in Path('/proc').glob('[0-9]*'):
        try:
            command=(folder/'cmdline').read_bytes().decode().split('\0')
        except (OSError,UnicodeError):continue
        if command and command[0].endswith('llama-server') and any('LFM2.5-1.2B' in arg for arg in command):
            return 'http://127.0.0.1:'+command[command.index('--port')+1]
    raise RuntimeError("The project's tutor is not resident")


def tutor_replies(folder):
    url=tutor_url()
    result=[]
    for row in json.loads((folder/'results/questions.json').read_text())[:5]:
        prompt=row['source']; t=time.monotonic()
        request=dict(messages=[dict(role='system',content="Give the cause in a short opening sentence. Then explain in short spoken sentences. Honor the requested length."),dict(role='user',content=prompt)],temperature=.25,max_tokens=180,stream=True)
        chunks=[];first=None
        with post(url+'/v1/chat/completions',request) as data:
            for line in data:
                if not line.startswith(b'data: ') or b'[DONE]' in line:continue
                frag=json.loads(line[6:])['choices'][0].get('delta',{}).get('content','') or ''
                chunks.append(frag)
                if first is None and re.search(r'[.!?](?:\s|$)',''.join(chunks)):
                    first=time.monotonic()-t
        result.append(dict(id=row['id'],prompt=prompt,reply=''.join(chunks).strip(),text_s=time.monotonic()-t,
                           first_sentence_s=first,asr_s=row['source_asr_s']))
    (folder/'results/tutor-replies.json').write_text(json.dumps(result,indent=2))


def spectrum_wave(z):
    logmag,phase=np.split(z,2,axis=-1)
    spec=np.minimum(np.exp(np.clip(logmag,-20,8)),100)*np.exp(1j*phase)
    win=np.hanning(1281)[:-1]
    frames=np.fft.irfft(spec,n=1280)*win
    out=np.zeros((len(z)-1)*320+1280);den=np.zeros_like(out)
    for i,frame in enumerate(frames):
        a=i*320;out[a:a+1280]+=frame;den[a:a+1280]+=win**2
    return (out[480:-480]/np.maximum(den[480:-480],1e-7)).astype('f4')


def gelina(folder, sampled=False):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    files=folder/'models'; opts=ort.SessionOptions()
    opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    opts.add_session_config_entry("session.intra_op.allow_spinning","0")
    def model(name):return ort.InferenceSession(str(files/name),opts,providers=['CPUExecutionProvider'])
    text,decoder,wave=model('text-int8.onnx'),model('step-int8.onnx'),model('wave.onnx')
    tokenizer=Tokenizer.from_file(str(files/'bpe256.json'))
    with np.load(files/'embeddings.npz') as e: emb={k:e[k].astype('f4') for k in e.files}
    name='gelina-topk' if sampled else 'gelina'
    log=folder/'results'/(name+'.json')
    rng=np.random.default_rng(193)
    rows=json.loads(log.read_text()) if log.is_file() else []
    alphabet={c for c in tokenizer.get_vocab() if len(c)==1}
    for item in json.loads((folder/'results/tutor-replies.json').read_text()):
        if any(r['id']==item['id'] for r in rows):continue
        tick=time.monotonic()
        prompt=unicodedata.normalize('NFKC',item['reply'].lower()).replace('’',"'").replace('—',', ').replace('°',' degrees ')
        digits=['zero','one','two','three','four','five','six','seven','eight','nine']
        prompt=re.sub(r'[0-9]',lambda m:' '+digits[int(m[0])]+' ',prompt)
        prompt=' '.join(''.join(ch if ch in alphabet else ' ' for ch in prompt).split())
        ids=tokenizer.encode('[BOS]'+prompt+'[EOS]').ids
        keys,values,pos=text.run(None,{'ids':np.asarray(ids,'i8')})
        feed=dict(keys=keys,values=values,position=pos,cache=np.zeros((13,8,64,128),'f4'),
                  conv=np.zeros((13,2048,4),'f4'),embedding=emb['speech'][1])
        speech=[]; gestures=[]; first=None; first_steady=None
        limit=int(os.environ.get('GELINA_CAP_SECONDS',24))
        if item['id']!='quantum':limit=int(os.environ.get('GELINA_SHORT_SECONDS',limit))
        for i in range(limit*80):
            h,la,lm,feed['cache'],feed['conv']=decoder.run(None,feed)
            is_motion=i%16==15; logits=lm if is_motion else la
            if sampled:
                logits=logits.reshape(-1)
                count=20 if is_motion else 100
                best=np.argpartition(logits,-count)[-count:]
                prob=np.exp((logits[best]-np.max(logits[best]))/(.8 if is_motion else 1.))
                code=int(rng.choice(best,p=prob/prob.sum()))
            else:code=int(np.argmax(logits))
            feed['embedding']=emb['motion' if is_motion else 'speech'][code]
            if is_motion:
                gestures.append(h)
            elif code==2 and len(speech)>10:
                break
            else:
                speech.append(max(0,code-3))
                if len(speech)==32:
                    z=wave.run(None,{'ids':np.asarray(speech,'i8')})[0]
                    w=spectrum_wave(z)
                    if np.max(np.abs(w))>.003:first=time.monotonic()-tick
                if len(speech)==1500:first_steady=time.monotonic()-tick
            if i==39:
                print(item['id'],'first 40 AR steps',round(time.monotonic()-tick,2),flush=True)
        if not speech:raise ValueError("No audio tokens")
        z=wave.run(None,{'ids':np.asarray(speech,'i8')})[0]
        w=spectrum_wave(z)
        path=folder/'results'/(name+'-'+item['id'])
        sf.write(path.with_suffix('.wav'),w,24000)
        np.save(path.with_suffix('.npy'),np.asarray(gestures,dtype='f2'))
        elapsed=time.monotonic()-tick
        row=dict(**item,capped=bool(i+1==limit*80),requested_cap_s=limit,audio_s=len(w)/24000,synthesis_s=elapsed,rtf=elapsed/(len(w)/24000),
                 first_pcm_s=first,seconds_to_20s_tokens=first_steady,gesture_frames=len(gestures),
                 rss_mib=peak_mib())
        rows.append(row);log.write_text(json.dumps(rows,indent=2))
        print(item['id'],row['rtf'],row['first_pcm_s'],flush=True)


def vibes(folder):
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    decoder=folder/'codecenv/bin/python'
    with (folder/'results/vibes-stream.log').open('w') as errors, subprocess.Popen(
            [str(decoder),'-u',str(folder/'board_codec.py'),'serve-first','--root',str(folder)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=errors,text=True,bufsize=1) as proc:
        try:
            for line in proc.stdout:
                if line.strip()=='VQ_READY':break
            else:raise RuntimeError("Native waveform decoder failed to start; see vibes-stream.log")
            def first_wave(label,codes):
                proc.stdin.write(json.dumps(dict(id=label,codes=codes))+'\n');proc.stdin.flush()
                for line in proc.stdout:
                    if line.startswith("VQ_WAVE "):return time.monotonic(),json.loads(line[8:])
                raise RuntimeError("Native waveform decoder stopped")
            with ThreadPoolExecutor(max_workers=1) as pool:
                return vibes_questions(folder,lambda name,codes:pool.submit(first_wave,name,codes))
        finally:
            proc.stdin.close()
            if proc.poll() is None:proc.terminate()


def vibes_questions(folder,stream_first):
    # /completion returns both the text and all of GLM's acoustic code IDs.
    url="http://127.0.0.1:8119"
    system="User will provide you with a {modality} instruction. Do it step by step. First, think about the instruction and respond in a interleaved manner, with 13 text token followed by 26 audio tokens."
    rows=[]
    for question in json.loads((folder/'results/questions.json').read_text())[:5]:
        q=question['source']; native=folder/'questions'/(question['id']+'-glm.json')
        if native.exists():
            s=''.join(f'<|audio_{i}|>' for i in json.loads(native.read_text())['codes'])
            user='<|begin_of_audio|>'+s+'<|end_of_audio|>'
        else:user=q
        instruction=system.format(modality='speech' if native.exists() else 'text')
        prompt=f'[gMASK]<sop><|system|>\n{instruction}<|user|>\n{user}<|assistant|>streaming_transcription\n'
        tick=time.monotonic(); tokens=[];parts=[];first_text=None;first_audio=None;pending=None;running_codes=[]
        with post(url+'/completion',dict(prompt=prompt,n_predict=640,temperature=.25,seed=193,cache_prompt=False,
                  stream=True,return_tokens=True,special=True,stop=['<|user|>','<|endoftext|>','<|observation|>'])) as data:
            for line in data:
                if not line.startswith(b'data: ') or b'[DONE]' in line:continue
                j=json.loads(line[6:]);part=j.get('content','');parts.append(part)
                now=time.monotonic()-tick
                for token in j.get('tokens',[]):tokens.append([int(token),now])
                parsed=[int(k) for k in re.findall(r'<\|audio_(\d+)\|>',part)]
                if not parsed:parsed=[k-152353 for k in j.get('tokens',[]) if 152353<=k<168737]
                running_codes.extend(parsed)
                if pending is None and len(running_codes)>=26:pending=stream_first(question['id'],running_codes[:26])
                if first_text is None and re.search('[A-Za-z]',re.sub(r'<\|[^|]*\|>','',part)):first_text=now
                if first_audio is None and ('<|audio_' in part or any(152353<=t[0]<=168735 for t in tokens)):first_audio=now
        raw=''.join(parts);codes=[int(x) for x in re.findall(r'<\|audio_(\d+)\|>',raw)]
        if not codes:codes=[a-152353 for a,_ in tokens if 152353<=a<=168735]
        reply=re.sub(r'<\|[^|]*\|>','',raw).strip();elapsed=time.monotonic()-tick
        row=dict(id=question['id'],prompt=q,reply=reply,input='speech tokens' if native.exists() else 'Uno Q Whisper transcript',
                 elapsed_s=elapsed,first_text_s=first_text,first_code_s=first_audio,units=len(codes),audio_duration_s=len(codes)/12.5,
                 rtf_before_waveform=elapsed/max(1e-6,len(codes)/12.5),tokens=tokens,codes=codes)
        if pending is None and codes:pending=stream_first(question['id'],codes[:26])
        if pending is not None:
            ended,decoded=pending.result()
            enc=json.loads(native.read_text()).get('encoder_s',0.) if native.exists() else question['source_asr_s']
            row.update(first_pcm_from_lm_s=ended-tick,stream_block=decoded,input_encoder_s=enc,
                       first_audio_including_input_s=enc+ended-tick+decoded['onset_s'] if decoded['onset_s'] is not None else None)
        rows.append(row);(folder/'results/vibes.json').write_text(json.dumps(rows))
        print(question['id'],repr(reply[:105]),len(codes),round(elapsed,2),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['vibes','gelina','gelina-topk','tutor']);a.add_argument('--root',type=Path,default=Path.home()/'sonic-instructor/checks/action-head')
    args=a.parse_args();{'vibes':vibes,'gelina':gelina,'gelina-topk':lambda f:gelina(f,True),'tutor':tutor_replies}[args.mode](args.root)

