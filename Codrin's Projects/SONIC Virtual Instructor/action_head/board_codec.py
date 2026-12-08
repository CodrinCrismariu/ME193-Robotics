"""Run the native GLM input codec or waveform decoder on the Uno Q's CPU."""
import argparse
import json
from math import gcd
from pathlib import Path
import resource
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def mel(samples, weights):
    n=len(samples)
    y=np.pad(samples,(0,(-n)%1280))
    padded=np.pad(y,200,mode='reflect')
    frames=np.lib.stride_tricks.sliding_window_view(padded,400)[::160][:-1]
    power=np.abs(np.fft.rfft(frames*np.hanning(401)[:-1]))**2
    log=np.log10(np.maximum(power@weights,1.e-10))
    return ((np.maximum(log,log.max()-8)+4)/4).T[None].astype('f4')


def encode(root):
    import onnxruntime as ort
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    m=root/'models/vq'
    def model(path):return ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    front=model(m/'front.onnx');layers=[model(m/f'layers-{i}.onnx') for i in range(0,16,2)]
    book=np.load(m/'codebook.npy').astype('f4');norm=(book**2).sum(1)
    weights=np.load(m/'mel.npy')
    rows=[]
    for name in ('echo','ice','sensor','quantum','circuit'):
        t=time.monotonic()
        samples,sr=sf.read(root/'questions'/(name+'-source.wav'),dtype='float32')
        g=gcd(sr,16000);samples=resample_poly(samples,16000//g,sr//g).astype('f4')
        x=front.run(None,{'mel':mel(samples,weights)})[0];n=x.shape[1]
        ix=np.arange(n);mask=(ix[None,:]//200>ix[:,None]//200)|(ix[None,:]*320>=len(samples))
        mask=np.where(mask,-3e38,0).astype('f4')[None,None]
        for layer in layers:x=layer.run(None,{'values':x,'mask':mask})[0]
        q=x.reshape(-1,4,1280).mean(1)
        codes=np.argmin(norm[None]-2*q@book.T,axis=1)[:(len(samples)+1279)//1280].tolist()
        dest=root/'questions'/(name+'-glm.json')
        old=json.loads(dest.read_text())['codes']
        row=dict(id=name,encoder='Uno Q INT8 GLM speech tokenizer',encoder_s=time.monotonic()-t,
                 codes=codes,publisher_code_agreement=float(np.mean(np.asarray(old)==codes)),
                 rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        dest.write_text(json.dumps(row));rows.append(row);print(name,row['encoder_s'],row['publisher_code_agreement'],flush=True)
    (root/'results/vibes-encoder.json').write_text(json.dumps(rows,indent=2))


def load_decoder(root):
    import torch
    m=root/'models';src=m/'glm-src'
    sys.path[:0]=[str(src),str(src/'third_party/Matcha-TTS')]
    # Matcha's package initializer imports experiment managers. Its inference
    # flow only asks for a logger, so keep the model code and skip training UI.
    import logging,types
    utils=types.ModuleType('matcha.utils')
    utils.__path__=[str(src/'third_party/Matcha-TTS/matcha/utils')]
    logger=types.ModuleType('matcha.utils.pylogger')
    logger.get_pylogger=logging.getLogger
    sys.modules['matcha.utils']=utils;sys.modules['matcha.utils.pylogger']=logger
    from flow_inference import AudioDecoder
    torch.set_num_threads(3);torch.manual_seed(193)
    decoder=AudioDecoder(str(m/'decode-only.yaml'),str(m/'flow.pt'),str(m/'hift.pt'),device='cpu')
    decoder.flow.eval();decoder.hift.eval()
    return decoder


def serve_first(root):
    import torch
    decoder=load_decoder(root)
    print("VQ_READY",flush=True)
    with torch.inference_mode():
        for line in sys.stdin:
            sample=json.loads(line)
            codes=torch.tensor(sample["codes"],dtype=torch.int32)[None]
            before=time.monotonic()
            y=decoder.offline_inference(codes).reshape(-1).numpy()
            sf.write(root/"results"/("vibes-"+sample["id"]+"-stream.wav"),y,22050)
            rms=np.sqrt(np.mean(np.lib.stride_tricks.sliding_window_view(y,441)[::220]**2,axis=1))
            spoken=np.flatnonzero(rms>.009)
            print("VQ_WAVE "+json.dumps(dict(inference_s=time.monotonic()-before,
                  onset_s=float(spoken[0]*220/22050) if len(spoken) else None)),flush=True)


def decode(root):
    import torch
    decoder=load_decoder(root)
    rows=[]
    with torch.inference_mode():
        for row in json.loads((root/'results/vibes.json').read_text()):
            tokens=torch.tensor(row['codes'],dtype=torch.int32)[None]
            if not tokens.numel():continue
            k=min(tokens.shape[1],26)
            t=time.monotonic();wave=decoder.offline_inference(tokens[:,:k]).reshape(-1).numpy()
            elapsed=time.monotonic()-t
            sf.write(root/'results'/('vibes-'+row['id']+'-first.wav'),wave,22050)
            t=time.monotonic();wave=decoder.offline_inference(tokens).reshape(-1).numpy()
            sf.write(root/'results'/('vibes-'+row['id']+'.wav'),wave,22050)
            onset=np.flatnonzero(np.abs(wave)>.012)
            rows.append(dict(id=row['id'],first_block_codes=k,first_block_cpu_s=elapsed,
                decode_complete_s=time.monotonic()-t,seconds=len(wave)/22050,
                acoustic_onset_s=float(onset[0]/22050) if len(onset) else None,
                decoder_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
            (root/'results/vibes-decoder.json').write_text(json.dumps(rows,indent=2))
            print(row['id'],rows[-1],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=('encode','decode','serve-first'));a.add_argument('--root',type=Path,default=Path.home()/'sonic-instructor/checks/action-head')
    o=a.parse_args();{'encode':encode,'decode':decode,'serve-first':serve_first}[o.mode](o.root)

