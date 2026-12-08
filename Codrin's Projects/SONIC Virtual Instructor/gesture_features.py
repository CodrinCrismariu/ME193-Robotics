"""Extract verified ECHO-G acoustic and timed language features in its own environment."""
from pathlib import Path
import gc
import json
import os
import sys
import numpy as np
import torch
import soundfile as sf
import soxr

ROOT=Path(__file__).resolve().parent
BASE=Path(os.environ.get("INSTRUCTOR_ECHO_ROOT", str(ROOT)))/"assets/echo_g"
sys.path.insert(0,str(BASE/"source/src"))
from echo_g.conditions import interpolate_features
from echo_g.condition_provenance import token_time_spans


def speech_encoder(device):
    os.environ.setdefault("USE_TF", "0")
    from safetensors.torch import load_file
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC, Wav2Vec2Processor

    path = BASE / "models/wav2vec2-large-xlsr-53-english"
    processor = Wav2Vec2Processor.from_pretrained(path, local_files_only=True)
    config = Wav2Vec2Config.from_pretrained(path, local_files_only=True)
    encoder = Wav2Vec2ForCTC(config)
    state = load_file(path / "model.safetensors", device="cpu")
    prefix = "wav2vec2.encoder.pos_conv_embed.conv."
    expected = encoder.state_dict()
    # The pinned checkpoint predates the Torch parametrization API rename.
    for legacy, current in (("weight_g", "original0"), ("weight_v", "original1")):
        legacy_key = prefix + legacy
        current_key = prefix + "parametrizations.weight." + current
        if legacy_key in state and current_key in expected:
            state[current_key] = state.pop(legacy_key)
    encoder.load_state_dict(state, strict=True)
    return processor, encoder.to(device).eval()


def text_encoder(device):
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    path=BASE/"models/Qwen3.5-4B"
    return (AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True),
            Qwen3_5ForConditionalGeneration.from_pretrained(path,dtype=torch.bfloat16,
                                                           local_files_only=True).eval().to(device))


def warm_encoders(device):
    return speech_encoder(device),text_encoder(device)


@torch.inference_mode()
def extract(jobs,encoders=None,device=None):
    torch.set_num_threads(min(4,os.cpu_count() or 2))
    device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    proc,audio_net=encoders[0] if encoders else speech_encoder(device)
    from word_alignment import align
    vocab=proc.tokenizer.get_vocab()
    records={}
    for job in jobs:
        source=(job["voice"],job["reply"])
        if source in records:
            continue
        samples,hz=sf.read(job["voice"],dtype="float32",always_2d=True)
        x=samples.mean(axis=1)
        if hz!=16000:
            x=soxr.resample(x,hz,16000,quality="HQ")
        duration=len(x)/16000
        signals=proc(x,sampling_rate=16000,return_tensors="pt").input_values.to(device)
        last=audio_net.wav2vec2(signals).last_hidden_state
        probs=audio_net.lm_head(last)[0].float().log_softmax(-1).cpu().numpy()
        words=align(job["reply"],probs,vocab,duration) if np.max(abs(x))>.0001 else None
        timing="waveform-aligned CTC word boundaries"
        if words is None:
            timing="estimated word boundaries"
            surfaces=job["reply"].split() or ["."]
            lengths=np.array([max(1,len(q.strip(",.!?"))) for q in surfaces])
            edges=np.r_[0,lengths.cumsum()]*duration/lengths.sum()
            words=[dict(start=float(edges[i]),end=float(edges[i+1]),text=q) for i,q in enumerate(surfaces)]
        records[source]=(last.float().cpu(),duration,words,timing)
    audio=[]
    for job in jobs:
        last,duration,words,timing=records[(job["voice"],job["reply"])]
        start,end=job["interval"]
        n=max(2,round((end-start)*30))
        i0=round(start/duration*last.size(1))
        i1=max(i0+1,round(end/duration*last.size(1)))
        audio.append(interpolate_features(last[:,i0:i1],n).cpu().half().numpy())
        job["aligned"]=words
        job["timing"]=timing
        job["words"]=[dict(start=max(0,w["start"]-start),end=min(end,w["end"])-start,text=w["text"])
                      for w in words if w["end"]>start and w["start"]<end]
        if not job["words"]:
            job["words"]=[dict(start=0,end=end-start,text=".")]
    del audio_net,proc
    if not encoders:
        gc.collect()
        if device.type=="cuda":
            torch.cuda.empty_cache()
    tok,net=encoders[1] if encoders else text_encoder(device)
    for job,acoustic in zip(jobs,audio):
        words=job["words"]
        text=" ".join(w["text"] for w in words)
        encoded=tok(text,return_tensors="pt",return_offsets_mapping=True,truncation=False)
        ids=encoded.input_ids.to(device)
        if not 1<=ids.shape[1]<=256:
            raise ValueError("Gesture condition exceeds the 256-subword context.")
        spans=token_time_spans(text,encoded.offset_mapping[0].tolist(),words)
        outputs=net(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                    output_hidden_states=True,logits_to_keep=1)
        meaning=outputs.hidden_states[-2][0].float().cpu()
        if meaning.shape!=(ids.size(1),2560) or not torch.isfinite(meaning).all() or not np.isfinite(acoustic).all():
            raise ValueError("Unexpected frozen condition dimensions or nonfinite values.")
        np.savez(job["output"],audio=acoustic,text=meaning.half().numpy(),spans=spans.half().numpy(),
                 word_json=json.dumps(job["aligned"]),timing=job["timing"])


if __name__=="__main__":
    extract(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
