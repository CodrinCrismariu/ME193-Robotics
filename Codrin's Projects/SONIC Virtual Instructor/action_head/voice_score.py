"""Compare generated voices against the same held-out real interview excerpt."""
import os
os.environ["USE_TF"]="0"
os.environ["USE_FLAX"]="0"
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
import torch
from action_head.evaluation_weights import load_evaluator
from transformers import Wav2Vec2FeatureExtractor,WavLMForXVector

ROOT=Path(__file__).resolve().parents[1]
def evaluate(session):
    paths={'real_reference':ROOT/'assets/voice/private/reference.wav','earlier_qwen':ROOT/'runs/mouth-speech-review/stereo/voice.wav',
           'command':session/'command/voice.wav','definition':session/'definition/voice.wav','real_heldout':ROOT/'assets/voice/private/held-out.wav'}
    model_dir=ROOT/'assets/voice/evaluation/wavlm'
    proc=Wav2Vec2FeatureExtractor.from_pretrained(model_dir,local_files_only=True)
    model=load_evaluator(WavLMForXVector,model_dir)
    torch.set_num_threads(3);vectors={}
    with torch.inference_mode():
        for label,file in paths.items():
            y,sr=sf.read(file,always_2d=True,dtype='float32');g=gcd(16000,sr)
            x=resample_poly(y.mean(1),16000//g,sr//g)
            val=proc(x,sampling_rate=16000,return_tensors='pt').input_values
            vectors[label]=torch.nn.functional.normalize(model(val).embeddings,dim=-1)[0]
    score={k:round(float(v@vectors['real_heldout']),4) for k,v in vectors.items() if k!='real_heldout'}
    (session/'voice-likeness.json').write_text(json.dumps(dict(metric='WavLM x-vector cosine to held-out real professor excerpt',scores=score),indent=2))
    print(score)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('session',type=Path);evaluate(a.parse_args().session)

