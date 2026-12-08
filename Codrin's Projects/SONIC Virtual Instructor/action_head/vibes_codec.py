"""Prepare spoken inputs with the publisher's Whisper VQ encoder. Does not open audio devices."""
import argparse
import json
from math import gcd
from pathlib import Path
import sys
import os
os.environ["USE_TF"]="0"
os.environ["USE_FLAX"]="0"
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT=Path(__file__).resolve().parents[1]
TRIALS=ROOT/'assets/backbone-trials'


def speech_inputs(out):
    for path in sorted(out.glob('*-source.wav')):
        data,rate=sf.read(path,dtype='float32')
        g=gcd(rate,16000)
        yield path.name.split('-')[0],resample_poly(data,16000//g,rate//g).astype('f4')


def encode(out):
    sys.path[:0]=[str(TRIALS/p) for p in ('hf44','codec-py','glm-src')]
    import torch
    from transformers import WhisperFeatureExtractor
    from speech_tokenizer.modeling_whisper import WhisperVQEncoder
    torch.set_num_threads(4)
    model=WhisperVQEncoder.from_pretrained(TRIALS/'glm-codec',attn_implementation='eager').eval()
    extractor=WhisperFeatureExtractor(feature_size=128)
    with torch.inference_mode():
        for name,wav in speech_inputs(out):
            start=time.monotonic()
            features=extractor(wav,sampling_rate=16000,return_attention_mask=True,return_tensors="pt",
                               padding='longest',pad_to_multiple_of=1280)
            codes=model(**features).quantized_token_ids[0][features.attention_mask[0,::8].bool()].tolist()
            (out/(name+'-glm.json')).write_text(json.dumps(dict(codes=codes,encoder='publisher CPU',
                        encoder_s=time.monotonic()-start)))
            print(name,len(codes),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('folder',type=Path)
    encode(args.parse_args().folder)

