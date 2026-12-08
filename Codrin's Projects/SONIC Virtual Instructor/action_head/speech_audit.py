"""Check actual audible words with a separate local wav2vec2 English recognizer."""
import os
os.environ['USE_TF']='0'
os.environ['USE_FLAX']='0'
import argparse
import json
from math import gcd
from pathlib import Path
import re
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from action_head.evaluation_weights import load_evaluator
from transformers import Wav2Vec2Processor,Wav2Vec2ForCTC

ROOT=Path(__file__).resolve().parents[1]
def audit(folder,kind):
    reader=ROOT/'assets/echo_g/models/wav2vec2-large-xlsr-53-english'
    pack=Wav2Vec2Processor.from_pretrained(reader,local_files_only=True)
    net=load_evaluator(Wav2Vec2ForCTC,reader)
    rows=json.loads((folder/(kind+'.json')).read_text());torch.set_num_threads(4)
    with torch.inference_mode():
        for row in rows:
            p=folder/(kind+'-'+row['id']+'.wav')
            if not p.is_file():continue
            y,sr=sf.read(p,dtype='float32');g=gcd(sr,16000)
            x=resample_poly(y,16000//g,sr//g)
            inp=pack(x,sampling_rate=16000,return_tensors='pt').input_values
            pred=net(inp).logits[0].argmax(-1)
            heard=pack.decode(pred).lower()
            row['waveform_transcript']=heard
            print(row['id'],heard[:190],flush=True)
    (folder/(kind+'-audit.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder',type=Path);a.add_argument('kind');o=a.parse_args();audit(o.folder,o.kind)

