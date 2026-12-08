"""Synthesize local teaching replies using a private reference voice or a portable Piper model."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import wave

from filelock import FileLock
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VOICE = ROOT / "assets/voice"
CACHE = ROOT / "runs/.voice-cache"
VERSION = "teaching-voice-v1"
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def cardinal(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ((" " + ONES[n % 10]) if n % 10 else "")
    for limit, label in ((1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand"), (100, "hundred")):
        if n >= limit:
            return cardinal(n // limit) + " " + label + ((" " + cardinal(n % limit)) if n % limit else "")


def spoken_form(text):
    def number(match):
        sign, whole, fraction = match.groups()
        digits = whole.replace(",", "")
        if len(digits) > 12 or (len(digits) > 1 and digits.startswith("0")):
            value = " ".join(ONES[int(ch)] for ch in digits)
        else:
            value = cardinal(int(digits))
        if fraction:
            value += " point " + " ".join(ONES[int(ch)] for ch in fraction[1:])
        return ("minus " if sign == "-" else "plus " if sign == "+" else "") + value

    # Keep the original reply for display and command payloads.
    surface = re.sub(r"(?<![\w.])([+-]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?!\w)", number, text)
    for token, words in {"IMU": "I M U", "MQTT": "M Q T T", "PWM": "P W M",
                         "PID": "P I D", "LED": "L E D", "LLM": "L L M", "RPM": "R P M",
                         "I2C": "I squared C", "USB": "U S B"}.items():
        surface = re.sub(r"\b" + re.escape(token) + r"\b", words, surface)
    return surface


@lru_cache(maxsize=192)
def _digest(path, size, modified):
    with open(path, "rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def fingerprint(path):
    path = Path(path)
    stat = path.stat()
    return _digest(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def model_digest(folder):
    files = sorted(p for p in folder.rglob("*") if p.is_file() and
                   (p.suffix in {".safetensors", ".json", ".model", ".txt"}) and p.name != "README.md")
    if not any(p.suffix == ".safetensors" for p in files):
        raise FileNotFoundError(f"Missing Qwen speech model in {folder}. Run python -m voice.setup_voice.")
    state = hashlib.sha256()
    for path in files:
        state.update(path.relative_to(folder).as_posix().encode() + b"\0")
        state.update(bytes.fromhex(fingerprint(path)))
    return state.hexdigest()


def voice_choice():
    mode = os.environ.get("INSTRUCTOR_TTS", "auto").lower()
    profile_path = Path(os.environ.get("INSTRUCTOR_VOICE_PROFILE", VOICE / "private/profile.json"))
    piper_model = Path(os.environ.get("INSTRUCTOR_VOICE_MODEL", VOICE / "en_US-hifi_tts_92-medium.onnx"))
    if mode == "auto":
        if "INSTRUCTOR_VOICE_MODEL" in os.environ:
            mode = "piper"
        elif profile_path.is_file() or "INSTRUCTOR_VOICE_PROFILE" in os.environ:
            mode = "qwen-reference"
        elif piper_model.is_file():
            mode = "piper"
        else:
            mode = "system"
    if mode == "system":
        return mode, {}, {}
    if mode == "piper":
        config = Path(str(piper_model) + ".json")
        info = dict(model_sha256=fingerprint(piper_model), config_sha256=fingerprint(config),
                    voice_label=piper_model.stem, conditioning="Piper ONNX voice")
        return mode, info, dict(model=piper_model, config=config)
    if mode not in {"qwen-reference", "qwen-finetuned"}:
        raise ValueError("INSTRUCTOR_TTS accepts auto, qwen-reference, qwen-finetuned, piper, or system.")
    directory = Path(os.environ.get("INSTRUCTOR_QWEN_MODEL", VOICE / "qwen-base")).resolve()
    device = os.environ.get("INSTRUCTOR_VOICE_DEVICE", "cpu")
    dtype = os.environ.get("INSTRUCTOR_VOICE_DTYPE", "float32" if device == "cpu" else "bfloat16")
    threads = max(1, min(8, int(os.environ.get("INSTRUCTOR_VOICE_THREADS", "4"))))
    info = dict(model_sha256=model_digest(directory), seed=193, device=device, dtype=dtype, threads=threads)
    params = dict(backend=mode, model_dir=str(directory), seed=193, device=device, dtype=dtype, threads=threads)
    if mode == "qwen-reference":
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        reference = (profile_path.parent / profile["reference"]).resolve()
        info.update(reference_sha256=fingerprint(reference), voice_label=profile["label"],
                    transcript_sha256=hashlib.sha256(profile["transcript"].encode()).hexdigest(),
                    conditioning="zero-shot audio and transcript", weights_updated=False)
        params.update(reference=str(reference), transcript=profile["transcript"])
    else:
        speaker = os.environ["INSTRUCTOR_VOICE_SPEAKER"]
        info.update(voice_label=speaker, conditioning="fine-tuned named speaker")
        params["speaker"] = speaker
    return mode, info, params


def run_system(text, folder):
    source, dest = folder / "reply.txt", folder / "voice.wav"
    if sys.platform == "win32":
        env = {**os.environ, "INSTRUCTOR_TEXT": str(source.resolve()), "INSTRUCTOR_AUDIO": str(dest.resolve()),
               "INSTRUCTOR_TIMES": str((folder / "word-times.tsv").resolve())}
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                        "-File", str(ROOT / "voice/speak.ps1")], check=True, env=env, capture_output=True, timeout=40)
    else:
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not exe:
            return None
        subprocess.run([exe, "-v", "en", "-s", "162", "-w", str(dest), "-f", str(source)], check=True, timeout=35)
    return dest


@lru_cache(maxsize=2)
def piper_model(model, config, stamp):
    import onnxruntime as ort
    from piper import PiperVoice
    from piper.config import PiperConfig
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    return PiperVoice(session, PiperConfig.from_dict(json.loads(config.read_text(encoding="utf-8"))))


def synthesize(text, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "reply.txt").write_text(text, encoding="utf-8")
    if not text.strip():
        raise ValueError("Enter words to synthesize.")
    mode, info, params = voice_choice()
    (folder / "word-times.tsv").unlink(missing_ok=True)
    if mode == "system":
        out = run_system(text, folder)
        if out:
            (folder / "voice.json").write_text(json.dumps(dict(backend=mode, synthetic=True)), encoding="utf-8")
        return out
    spoken = spoken_form(text)
    descriptor = dict(version=VERSION, backend=mode, synthetic=True, spoken_text=spoken, **info)
    key = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()
    CACHE.mkdir(parents=True, exist_ok=True)
    cached = CACHE / (key + ".wav")
    with FileLock(str(cached) + ".lock"):
        if not cached.exists():
            with tempfile.TemporaryDirectory(dir=CACHE) as work:
                tmp = Path(work) / "voice.wav"
                if mode == "piper":
                    voice = piper_model(params["model"], params["config"], (info["model_sha256"], info["config_sha256"]))
                    with wave.open(str(tmp), "wb") as stream:
                        voice.synthesize_wav(spoken, stream)
                else:
                    executable = Path(os.environ.get("INSTRUCTOR_VOICE_PYTHON", ROOT / ".voice-env" /
                                                     ("Scripts/python.exe" if os.name == "nt" else "bin/python")))
                    if not executable.exists():
                        raise RuntimeError("Install the separate Qwen speech environment with python -m voice.setup_voice.")
                    job = Path(work) / "job.json"
                    job.write_text(json.dumps(dict(**params, spoken_text=spoken, output=str(tmp))), encoding="utf-8")
                    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUTF8="1")
                    with FileLock(str(CACHE / "qwen-worker.lock")):
                        result = subprocess.run([str(executable), str(ROOT / "voice/voice_qwen.py"), str(job)],
                                                env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
                    if result.returncode:
                        raise RuntimeError("Qwen speech synthesis failed. " + result.stderr[-2800:])
                with wave.open(str(tmp), "rb") as stream:
                    if stream.getnframes() == 0 or stream.getsampwidth() != 2 or stream.getnchannels() != 1:
                        raise ValueError("The synthesizer returned an invalid mono PCM waveform.")
                tmp.replace(cached)
    dest = folder / "voice.wav"
    with tempfile.TemporaryDirectory(dir=folder) as work:
        temp = Path(work) / "voice.wav"
        shutil.copyfile(cached, temp)
        temp.replace(dest)
    descriptor.update(cache_key=key, output_sha256=fingerprint(dest))
    (folder / "voice.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
    return dest


def mouth_envelope(path, fps):
    if path is None:
        return np.zeros(0)
    with wave.open(str(path),"rb") as audio:
        rate=audio.getframerate()
        channels=audio.getnchannels()
        if audio.getsampwidth()!=2:
            raise ValueError("Expected 16-bit PCM speech.")
        samples=np.frombuffer(audio.readframes(audio.getnframes()),dtype="<i2").astype(np.float32)
    mono=samples.reshape(-1,channels).mean(axis=1)
    cuts=np.arange(0,len(mono),max(1,round(rate/fps)))
    rms=np.array([np.sqrt(np.mean(mono[a:min(len(mono),a+round(rate/fps))]**2)) for a in cuts])
    return np.clip(rms/max(1,np.quantile(rms,.85)),0,1)


