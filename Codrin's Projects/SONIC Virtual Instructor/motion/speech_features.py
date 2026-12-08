"""Aligned word meaning and acoustic features at the action generator's 12.5 Hz."""
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path
import re
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from scipy.signal import resample_poly
from math import gcd
ASSETS = Path(__file__).resolve().parents[1] / 'assets'

RATE=12.5
PROSODY=10
SEMANTIC=384
BASE="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"


@lru_cache(maxsize=1)
def semantic_encoder_key():
    """Identify the weights and tokenizer used for motion words."""
    fingerprints = []
    for name in ("model.onnx", "tokenizer.json"):
        with (ASSETS / "semantics" / name).open("rb") as source:
            fingerprints.append(file_digest(source, "sha256").digest())
    return sha256(b"".join(fingerprints)).hexdigest()


def interpolate_semantics(seconds, centers, vectors):
    """Interpolate every semantic channel using the same adjacent word times."""
    next_word = np.searchsorted(centers, seconds, side="right")
    left = np.maximum(next_word - 1, 0)
    right = np.minimum(next_word, len(centers) - 1)
    lower = vectors[left].astype("f8")
    upper = vectors[right].astype("f8")
    interval = (centers[right] - centers[left])[:, None]
    slopes = np.divide(upper - lower, interval, out=np.zeros_like(lower), where=interval != 0)
    return (lower + slopes * (seconds - centers[left])[:, None]).astype("f4")


class Meaning:
    def __init__(self, threads=2):
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=threads
        opts.add_session_config_entry("session.intra_op.allow_spinning","0")
        opts.inter_op_num_threads=1
        self.model=ort.InferenceSession(str(ASSETS/"semantics/model.onnx"),opts,providers=["CPUExecutionProvider"])
        self.tokenizer=Tokenizer.from_file(str(ASSETS/"semantics/tokenizer.json"))
        self.tokenizer.no_truncation()

    def encode(self,words):
        aligned=np.zeros((len(words),SEMANTIC),np.float32)
        for start in range(0,len(words),32):
            part=words[start:start+32]
            encoded=self.tokenizer.encode([w[2] for w in part],is_pretokenized=True)
            ids=np.asarray(encoded.ids,dtype=np.int64)[None]
            feeds={"input_ids":ids,"attention_mask":np.ones_like(ids),"token_type_ids":np.zeros_like(ids)}
            h=self.model.run(None,{i.name:feeds[i.name] for i in self.model.get_inputs()})[0][0]
            word_ids=np.array([-1 if w is None else w for w in encoded.word_ids])
            for j in range(len(part)):
                if (word_ids==j).any():
                    aligned[start+j]=h[word_ids==j].mean(axis=0)
        aligned/=np.maximum(.001,np.linalg.norm(aligned,axis=1,keepdims=True))
        return aligned

    def frames(self,words,times):
        if not words:
            return np.zeros((len(times), SEMANTIC), np.float32)
        aligned = self.encode(words)
        centers = np.array([.5*(start+end) for start,end,_ in words])
        return interpolate_semantics(times, centers, aligned)


def waveform(path):
    from scipy.io.wavfile import read
    rate,x=read(path)
    if x.ndim==2:
        x=x.mean(axis=1)
    x=x.astype(np.float32)
    if rate!=16000:
        d=gcd(int(rate),16000)
        x=resample_poly(x,16000//d,int(rate)//d).astype(np.float32)
    x/=max(1.,np.quantile(np.abs(x),.985))
    return x


def acoustic(x,times,words):
    centers=np.rint(times*16000).astype(int)
    clipped=np.clip(centers[:,None]+np.arange(-320,320),0,len(x)-1)
    frames=x[clipped]*np.hanning(640)
    spec=np.abs(np.fft.rfft(frames,axis=1))
    freq=np.fft.rfftfreq(640,1/16000)
    rms=np.sqrt((frames**2).mean(axis=1))
    bands=[np.log1p(spec[:,(freq>=lo)&(freq<hi)].mean(axis=1)) for lo,hi in [(70,260),(260,750),(750,1800),(1800,4800)]]
    pitch_band=(freq>=75)&(freq<=325)
    pitch=freq[pitch_band][spec[:,pitch_band].argmax(axis=1)]/300
    onset=np.maximum(0,np.diff(rms,prepend=rms[:1]))
    return np.column_stack((rms,onset,*bands,pitch*(rms>.018),word_timing(times,words))).astype(np.float32)


def word_timing(times,words):
    phase=np.zeros(len(times))
    active=np.zeros(len(times))
    boundary=np.zeros(len(times))
    for start,end,_ in words:
        mask=(times>=start)&(times<end)
        phase[mask]=(times[mask]-start)/max(.02,end-start)
        active[mask]=1
        boundary=np.maximum(boundary,np.exp(-((times-start)/.10)**2))
    return np.column_stack((phase,active,boundary)).astype(np.float32)


def word_grid(path):
    text=path.read_text(encoding="utf-8-sig")
    tier=text.split('name = "words"',1)[1].split("item [",1)[0]
    found=re.findall(r'intervals\s*\[\d+\]:\s*xmin\s*=\s*([\d.]+)\s*xmax\s*=\s*([\d.]+)\s*text\s*=\s*"([^"]*)"',tier)
    return [(float(a),float(b),w.lower()) for a,b,w in found if w.strip() and w not in ("sp","sil","<unk>")]


def estimate_words(text,secs):
    words=re.findall(r"[\w'-]+",text)
    if not words:
        return []
    lengths=np.array([max(2,len(w))**.63 for w in words])
    edges=.08+np.r_[0,np.cumsum(lengths)/lengths.sum()]*max(.1,secs-.18)
    return [(float(edges[i]),float(edges[i+1]),w.lower()) for i,w in enumerate(words)]

