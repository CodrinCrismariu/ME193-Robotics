"""Native ONNX inference for the single-speaker voice distilled from Qwen."""
from functools import lru_cache
import hashlib
import json
import os
import re
from pathlib import Path
import sys

import numpy as np

LEADING_PAD_SECONDS = .045


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=3)
def _signature(model, config, stamps):
    checkpoint, settings = _sha(model), _sha(config)
    manifest = model.parent/"streaming.json"
    if manifest.is_file():
        graph = json.loads(manifest.read_text())
        if checkpoint != graph["source_sha256"]:
            raise ValueError("The streaming graphs belong to a different professor checkpoint")
        for name in ("acoustic","vocoder"):
            if _sha(model.parent/(name+".onnx")) != graph[name+"_sha256"]:
                raise ValueError(f"The {name} graph differs from its export")
        settings = hashlib.sha256((settings+_sha(manifest)).encode()).hexdigest()
    return checkpoint, settings


def signature(home, bundle=None):
    name = bundle or os.environ.get("INSTRUCTOR_VITS_BUNDLE")
    if not name:
        return None
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("The professor voice bundle must be a model directory name")
    folder = Path(home).resolve()/"models"/name
    model, config = folder/"professor.onnx", folder/"professor.onnx.json"
    files=[model,config]
    if (folder/"streaming.json").is_file():
        files.extend(folder/name for name in ("streaming.json","acoustic.onnx","vocoder.onnx"))
    stamps = tuple((f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    checkpoint, settings = _signature(model, config, stamps)
    return folder, checkpoint, settings


class DistilledVits:
    def __init__(self, home, folder, threads=2):
        import onnxruntime as ort

        vendor = Path(home)/"vendor/piper-1.8.0"
        if vendor.is_dir() and str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        from piper import PiperVoice
        from piper.config import PiperConfig, SynthesisConfig

        config = json.loads((folder/"professor.onnx.json").read_text(encoding="utf8"))
        self.rate = config["audio"]["sample_rate"]
        self.settings = SynthesisConfig(normalize_audio=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        def session(name):
            return ort.InferenceSession(str(folder/name), sess_options=options, providers=["CPUExecutionProvider"])
        manifest=folder/"streaming.json"
        self.stream=json.loads(manifest.read_text()) if manifest.is_file() else None
        self.engine=PiperVoice(config=PiperConfig.from_dict(config),
                               session=session("acoustic.onnx" if self.stream else "professor.onnx"))
        if self.stream:
            self.vocoder=session("vocoder.onnx")

    def word_samples(self,text,ids,durations,frames,hop):
        # These are the actual durations that expanded the VITS phoneme sequence.
        # Fall back to waveform alignment for pronunciations with a different word count.
        token_ids=ids.ravel()
        lengths=durations.ravel().astype("int64")
        if len(lengths)!=len(token_ids) or lengths.sum()!=frames:return None
        words=re.findall("[a-z]+(?:'[a-z]+)*",text.lower())
        if re.search("[0-9]",text):return None
        symbols=self.engine.config.phoneme_id_map
        letter_ids={v for k,vs in symbols.items() if any(c.isalpha() for c in k) for v in vs}
        spaces=set(symbols.get(" ",[]))
        groups=[];group=[]
        for i,value in enumerate(token_ids):
            if value in spaces:
                if group:groups.append(group);group=[]
            elif value in letter_ids and lengths[i]>0:group.append(i)
        if group:groups.append(group)
        if len(groups)!=len(words):return None
        edges=np.r_[0,lengths.cumsum()]*hop
        return [(int(edges[g[0]]),int(edges[g[-1]+1]),w) for g,w in zip(groups,words)]

    def pcm(self,text,clock=None,*,first_pcm_seconds=None,trim_start=False):
        if not self.stream:
            for piece in self.engine.synthesize(text,self.settings):
                yield piece.audio_int16_array
            return
        config=self.engine.config
        scales=np.array([config.noise_scale,config.length_scale,config.noise_w_scale],dtype="f4")
        hop,first,context=(self.stream[x] for x in ("hop_length","first_frames","context_frames"))
        key=self.vocoder.get_inputs()[0].name
        sentences=self.engine.phonemize(text)
        for i,sentence in enumerate(sentences):
            ids=np.array([self.engine.phonemes_to_ids(sentence)],dtype="int64")
            outputs=self.engine.session.run(None,{"input":ids,"input_lengths":np.array([ids.shape[1]],dtype="int64"),"scales":scales})
            latent=outputs[0]
            if clock is not None and len(sentences)==1 and len(outputs)==2:
                clock.extend(self.word_samples(text,ids,outputs[1],latent.shape[-1],hop) or [])
            frames=latent.shape[-1]
            start=0
            onset=None
            target=round(first_pcm_seconds*self.rate) if first_pcm_seconds is not None and i==0 else None
            if first_pcm_seconds is not None and i>0:
                target=0  # The first sentence already got the consumer's head start.
            keep=round(LEADING_PAD_SECONDS*self.rate)
            while start<frames:
                if target is None:
                    buffered=0 if onset is None else start*hop-onset
                    stop=frames if buffered>=round(.25*self.rate) else min(frames,start+first)
                else:
                    drop=0
                    if target and trim_start:
                        guess=clock[0][0] if clock else keep
                        drop=max(0,(onset if onset is not None else guess)-keep)
                    required=(target+drop+hop-1)//hop
                    if target==0 or (start>=required and (not trim_start or onset is not None)):
                        stop=frames
                    else:
                        stop=min(frames,max(start+first,required))
                left,right=max(0,start-context),min(frames,stop+context)
                wave=self.vocoder.run(None,{key:np.ascontiguousarray(latent[:,:,left:right])})[0].reshape(-1)
                samples=wave[(start-left)*hop:(stop-left)*hop]
                pcm=np.clip(samples*32767,-32767,32767).astype("<i2")
                if onset is None:
                    index=np.flatnonzero(np.abs(pcm.astype("int32"))>250)
                    if len(index):onset=start*hop+int(index[0])
                yield pcm
                start=stop

    def synthesize(self, text, on_pcm=None, trim_start=False, on_words=None, *, first_pcm_seconds=None):
        parts = []
        leading=np.empty(0,"<i2")
        clock=[]; discarded=0;reported=False
        for samples in self.pcm(text,clock,first_pcm_seconds=first_pcm_seconds,trim_start=trim_start):
            if trim_start and not parts:
                samples=np.concatenate((leading,samples))
                audible=np.flatnonzero(np.abs(samples.astype("int32"))>250)
                keep=round(LEADING_PAD_SECONDS*self.rate)
                if not len(audible):
                    discarded+=max(0,len(samples)-keep)
                    leading=samples[-keep:]
                    continue
                drop=max(0,int(audible[0])-keep)
                discarded+=drop
                samples=samples[drop:]
            if len(samples):
                if clock and not reported and on_words is not None:
                    on_words([(max(0,a-discarded)/self.rate,max(0,b-discarded)/self.rate,w) for a,b,w in clock])
                    reported=True
                parts.append(samples)
                if on_pcm:
                    on_pcm(self.rate, samples.astype("<i2", copy=False).tobytes())
        if not parts:
            raise ValueError("The distilled Piper model returned empty audio")
        return np.concatenate(parts), self.rate


@lru_cache(maxsize=1)
def _resident(home, folder, model_sha, config_sha, threads):
    return DistilledVits(home, folder, threads)


def resident(home, bundle=None):
    spec = signature(home, bundle)
    if spec is None:
        raise ValueError("Select a distilled Piper voice bundle")
    threads = int(os.environ.get("INSTRUCTOR_VOICE_THREADS", "2"))
    if not 1 <= threads <= 4:
        raise ValueError("Select between one and four professor voice threads")
    return _resident(Path(home).resolve(), *spec, threads)

