"""Resident on-board Whisper, reference-conditioned ZipVoice, and optional stock Piper."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import soundfile as sf


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()

def fast_voice_info(home):
    from head_display.vits_voice import signature
    vits = signature(home)
    if vits:
        return dict(backend="Piper VITS Qwen student", checkpoint_sha256=vits[1], config_sha256=vits[2])
    from head_display.pocket import choice
    pocket = choice(home)
    if pocket:
        return dict(backend=f"Pocket TTS {pocket[0]}M REFL", checkpoint_sha256=pocket[3], color_filter_sha256=pocket[4])
    return None


def fast_voice_worker(home):
    if os.environ.get("INSTRUCTOR_VITS_BUNDLE"):
        from head_display.vits_voice import resident
        return resident(home)
    from head_display.pocket import configured, resident
    return resident(home, configured(home))


def cache_directory(home, text, voice):
    root=Path(home)
    key=hashlib.sha256(text.strip().encode()).hexdigest()
    if voice != "professor":
        return root/"piper-cache"/key
    current=fast_voice_info(root)
    stamp="zipvoice"
    if current:
        extra=current.get("config_sha256") or current.get("color_filter_sha256")
        stamp=current["checkpoint_sha256"]+("-"+extra if extra else "")
    return root/"voice-cache"/stamp/digest(root/"private/reference.wav")/key


def cached(home, text, voice):
    root = Path(home)
    cache = cache_directory(root,text,voice)
    try:
        info = json.loads((cache/"voice.json").read_text())
        if info.get("spoken_text") != text or digest(cache/"voice.wav") != info.get("output_sha256"):
            return None
        if voice == "professor" and info.get("reference_sha256") != digest(root/"private/reference.wav"):
            return None
        if voice=="professor":
            current=fast_voice_info(root)
            if current and any(info.get(k)!=v for k,v in current.items() if k!="backend"):return None
        return cache
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=2)
def engine(home, voice):
    import sherpa_onnx as s
    base = Path(home)/"models"
    if voice == "piper":
        m = base/"vits-piper-en_US-lessac-medium"
        config = s.OfflineTtsModelConfig(vits=s.OfflineTtsVitsModelConfig(
            model=str(m/"en_US-lessac-medium.onnx"), tokens=str(m/"tokens.txt"),
            data_dir=str(m/"espeak-ng-data")), num_threads=2)
    else:
        m = base/"sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
        config = s.OfflineTtsModelConfig(zipvoice=s.OfflineTtsZipvoiceModelConfig(
            encoder=str(m/"encoder.int8.onnx"), decoder=str(m/"decoder.int8.onnx"),
            tokens=str(m/"tokens.txt"), lexicon=str(m/"lexicon.txt"),
            data_dir=str(m/"espeak-ng-data"), vocoder=str(base/"vocos_24khz.onnx")), num_threads=2)
    return s.OfflineTts(s.OfflineTtsConfig(model=config))


def make_voice(home, text, folder, voice, progressive=False, fresh=False, opening=False, *, first_pcm_seconds=.34):
    home, folder = Path(home), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    hit = None if fresh else cached(home, text, voice)
    if hit:
        for name in ("voice.wav", "voice.json"):
            shutil.copyfile(hit/name, folder/name)
        return {**json.loads((hit/"voice.json").read_text()), "cached": True}
    start = time.monotonic()
    fast=fast_voice_info(home) if voice=="professor" else None
    if voice == "professor":
        profile=json.loads((home/"private/profile.json").read_text())
        ref=home/"private/reference.wav"
        if fast:
            worker=fast_voice_worker(home)
            if progressive:
                rate_file=folder/"voice-stream.rate"
                with (folder/"voice-stream.raw").open("wb",buffering=0) as spool:
                    def publish(rate,data):
                        if spool.tell()==0:
                            tmp=rate_file.with_suffix(".tmp")
                            tmp.write_text(str(rate))
                            tmp.replace(rate_file)
                        spool.write(data)
                    if hasattr(worker,"word_samples"):
                        def publish_words(words):
                            temp=folder/"voice-words.tmp"
                            temp.write_text(json.dumps(words))
                            temp.replace(folder/"voice-words.json")
                        samples,rate=worker.synthesize(text,publish,trim_start=opening,on_words=publish_words,
                                                       first_pcm_seconds=first_pcm_seconds)
                    else:
                        samples,rate=worker.synthesize(text,publish,trim_start=opening)
            elif hasattr(worker,"word_samples"):
                samples,rate=worker.synthesize(text,trim_start=opening,first_pcm_seconds=0)
            else:
                samples,rate=worker.synthesize(text)
            backend=fast["backend"]
        else:
            tts=engine(home,voice)
            prompt, rate=sf.read(ref,dtype="float32")
            audio=tts.generate(text, profile["transcript"], prompt, rate, 1., 4)
            samples,rate=audio.samples,audio.sample_rate
            backend="ZipVoice-Distill INT8"
        info=dict(backend=backend,voice_label=profile["label"],reference_sha256=digest(ref))
    else:
        audio=engine(home,voice).generate(text)
        samples,rate=audio.samples,audio.sample_rate
        info=dict(backend="Piper VITS",voice_label="Lessac (stock synthetic voice)")
    if fast:
        info.update(fast)
    path=folder/"voice.wav"
    if not len(samples):
        raise ValueError("The speech model returned empty audio.")
    sf.write(path,samples,rate,subtype="PCM_16")
    elapsed = time.monotonic()-start
    seconds = sf.info(path).duration
    info.update(synthetic=True, spoken_text=text, output_sha256=digest(path), seconds=seconds,
                wall_s=elapsed, rtf=elapsed/seconds)
    (folder/"voice.json").write_text(json.dumps(info, indent=2))
    if opening and fast:
        # The assembled take is cached with its exact playback timeline by archive_take.
        # A trimmed first chunk has a different timeline from the same text mid-sentence.
        return {**info,"cached": False}
    cache=cache_directory(home,text,voice)
    parent=cache.parent
    parent.mkdir(exist_ok=True,parents=True)
    if not cache.exists():
        with tempfile.TemporaryDirectory(dir=parent) as staging:
            staged = Path(staging)/"take"
            staged.mkdir()
            for name in ("voice.wav", "voice.json"):
                shutil.copyfile(folder/name, staged/name)
            try:
                staged.rename(cache)
            except FileExistsError:
                pass
    return {**info, "cached": False}


def synthesize_with_words(home, text, folder, voice):
    """Generate a fresh cue and recover the words' times in the generated audio."""
    info = make_voice(home, text, folder, voice, progressive=True, fresh=True)
    words_path = folder/"voice-words.json"
    words = json.loads(words_path.read_text()) if words_path.is_file() else []
    if not words:
        from head_display.articulation import aligned_spoken_words
        words = aligned_spoken_words(folder/"voice.wav")
    return info, words


def synthesize(home, text, folder):
    return make_voice(home, text, folder, "professor")


def synthesize_piper(home, text, folder):
    return make_voice(home, text, folder, "piper")


@lru_cache(maxsize=1)
def recognizer(home):
    import sherpa_onnx as s
    mode=os.environ.get("INSTRUCTOR_ASR","whisper")
    if mode in ("moonshine-base","moonshine-tiny"):
        model=Path(home)/"models"/mode
        return s.OfflineRecognizer.from_moonshine(preprocessor=str(model/"preprocess.onnx"),
            encoder=str(model/"encode.int8.onnx"),uncached_decoder=str(model/"uncached_decode.int8.onnx"),
            cached_decoder=str(model/"cached_decode.int8.onnx"),tokens=str(model/"tokens.txt"),num_threads=3)
    if mode!="whisper":raise ValueError(f"Unknown speech recognizer {mode}")
    m = Path(home)/"models/sherpa-onnx-whisper-tiny.en"
    return s.OfflineRecognizer.from_whisper(encoder=str(m/"tiny.en-encoder.int8.onnx"),
        decoder=str(m/"tiny.en-decoder.int8.onnx"), tokens=str(m/"tiny.en-tokens.txt"),
        language="en", num_threads=3)


def recognize(home, wav):
    model = recognizer(home)
    stream = model.create_stream()
    samples, rate = sf.read(wav, dtype="float32")
    stream.accept_waveform(rate, samples)
    model.decode_stream(stream)
    text = stream.result.text.strip()
    if not text:
        raise ValueError("The speech recognizer returned no transcript.")
    return text


def recognizer_ready(home,prepare_asr=True):
    if prepare_asr:
        recognizer(home)
    if fast_voice_info(home):
        worker=fast_voice_worker(home)
        if os.environ.get("INSTRUCTOR_VITS_BUNDLE"):
            worker.synthesize("The first measurement gives us a reference.",first_pcm_seconds=0)
        else:
            worker.start()
    return True

def archive_take(home, folder, voice):
    """Persist a completed local performance with its calibrated face and exact phrase boundaries."""
    meta=json.loads((folder/"voice.json").read_text())
    target=cache_directory(home,meta["spoken_text"],voice)
    parent=target.parent
    parent.mkdir(parents=True,exist_ok=True)
    if target.is_dir():
        if (target/"face.json").is_file() or digest(target/"voice.wav")!=meta["output_sha256"]:
            return
        with tempfile.NamedTemporaryFile(dir=target,suffix=".json",delete=False) as handle:
            face=Path(handle.name)
        shutil.copyfile(folder/"face.json",face)
        face.replace(target/"face.json")
        return
    with tempfile.TemporaryDirectory(dir=parent) as staging:
        take=Path(staging)/"take"
        take.mkdir()
        for name in ("voice.wav","voice.json","face.json"):
            shutil.copyfile(folder/name,take/name)
        try:
            take.rename(target)
        except FileExistsError:
            pass
