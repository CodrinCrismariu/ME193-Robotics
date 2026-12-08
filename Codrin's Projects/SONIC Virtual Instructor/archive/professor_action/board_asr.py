"""Compare the board's warm recognizers on digital, unseen microphone inputs."""
import argparse
from pathlib import Path
import json
import time
from math import gcd

import numpy as np
import sherpa_onnx as sherpa
import soundfile as sf
from scipy.signal import resample_poly
from head_display.voice import recognizer

def transducer(root):
    folder=root/"models/zipformer20"
    return sherpa.OnlineRecognizer.from_transducer(tokens=str(folder/"tokens.txt"),num_threads=3,
        encoder=str(folder/"encoder-epoch-99-avg-1.int8.onnx"),decoder=str(folder/"decoder-epoch-99-avg-1.int8.onnx"),
        joiner=str(folder/"joiner-epoch-99-avg-1.int8.onnx"), sample_rate=16000,decoding_method="greedy_search")
def online_read(model,samples,rate):
    stream=model.create_stream()
    stream.accept_waveform(rate,samples)
    stream.accept_waveform(16000,np.zeros(6400,"f4"))
    stream.input_finished()
    while model.is_ready(stream):model.decode_stream(stream)
    return model.get_result(stream).strip()

def moonshine(root,variant="tiny"):
    d=root/("models/moonshine-"+variant)
    return sherpa.OfflineRecognizer.from_moonshine(preprocessor=str(d/"preprocess.onnx"),
        encoder=str(d/"encode.int8.onnx"),uncached_decoder=str(d/"uncached_decode.int8.onnx"),
        cached_decoder=str(d/"cached_decode.int8.onnx"),tokens=str(d/"tokens.txt"),num_threads=3)

def benchmark(a):
    lines=json.loads(a.prompts.read_text());result=[]
    choices={"whisper":recognizer,"zipformer":transducer,"moonshine":moonshine,"moonshine-base":lambda root:moonshine(root,"base")}
    for mode in a.modes.split(","):
        model=choices[mode](a.home)
        for k,text in lines.items():
            y,sr=sf.read(a.folder/(k+"-source.wav"),dtype="float32")
            g=gcd(sr,16000);y=resample_poly(y,16000//g,sr//g).astype("f4")
            start=time.monotonic()
            if mode!="zipformer":
                s=model.create_stream();s.accept_waveform(16000,y);model.decode_stream(s);heard=s.result.text.strip()
            else:heard=online_read(model,y,16000)
            row=dict(asr=mode,key=k,text=text,heard=heard,seconds=round(time.monotonic()-start,3));result.append(row);print(row,flush=True)
    a.out.write_text(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--home",type=Path,default=Path("."))
    p.add_argument("--prompts",type=Path,required=True);p.add_argument("--folder",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--modes",default="whisper,zipformer")
    benchmark(p.parse_args())

