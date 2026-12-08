"""Decode microphone audio locally before sending text to the tutor."""
from math import gcd
from pathlib import Path
from threading import Lock
import re
import time

import numpy as np


SMALL_REPOSITORY = "Systran/faster-whisper-small.en"
ROBOTICS_VOCABULARY = "Unitree, SONIC, yaw, bow, LED matrix, MQTT, IMU, gyroscope, encoders, stereo disparity"


def collapse_repeats(text):
    """Drop a sentence that immediately repeats the previous one (a Whisper decoding loop)."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = []
    for part in parts:
        key = re.sub(r"[^a-z0-9 ]", "", part.lower()).strip()
        if kept and key and key == re.sub(r"[^a-z0-9 ]", "", kept[-1].lower()).strip():
            continue
        kept.append(part)
    return " ".join(kept)


class LocalWhisper:
    def __init__(self, web, *, threads=3, model_dir=None):
        if type(threads) is not int or threads < 1:
            raise ValueError("Whisper thread count must be a positive integer")
        self.threads = threads
        self.lock = Lock()

        if model_dir is not None:
            from faster_whisper import WhisperModel

            class ShortClipWhisper(WhisperModel):
                def encode(self, features):
                    if features.ndim == 2:
                        # Faster Whisper pads segments to 30 s. Keep a second of
                        # context after the actual features for short requests.
                        occupied = np.flatnonzero(features.any(axis=0))
                        if occupied.size:
                            frames = int(occupied[-1]) + 101
                            frames += frames % 2
                            features = np.ascontiguousarray(features[:, :frames])
                    return super().encode(features)

            directory = Path(model_dir).resolve(strict=True)
            files = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
            if not all((directory / name).is_file() for name in files):
                raise FileNotFoundError("The cached Whisper small.en files are incomplete.")
            self.model_name = "Whisper small.en"
            self.model = ShortClipWhisper(str(directory), device="cpu", compute_type="int8",
                                          cpu_threads=self.threads, local_files_only=True)
            self.transcribe = self.transcribe_small
        else:
            from sherpa_onnx import OfflineRecognizer

            directory = Path(web).resolve() / "display/asr"
            files = [directory / ("tiny.en-" + name) for name in
                     ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt")]
            if not all(path.is_file() for path in files):
                raise FileNotFoundError("The laptop display's Whisper assets are missing.")
            self.model_name = "Whisper tiny.en"
            self.model = OfflineRecognizer.from_whisper(
                encoder=str(files[0]), decoder=str(files[1]), tokens=str(files[2]),
                language="en", task="transcribe", num_threads=self.threads,
                enable_segment_timestamps=True,
            )
            self.transcribe = self.transcribe_tiny

    @classmethod
    def for_laptop(cls, web, *, threads=4):
        try:
            from huggingface_hub import try_to_load_from_cache

            weights = try_to_load_from_cache(SMALL_REPOSITORY, "model.bin")
            if isinstance(weights, str):
                return cls(web, threads=threads, model_dir=Path(weights).parent)
        except (ImportError, OSError, RuntimeError) as error:
            print(f"Whisper small.en is unavailable: {error}", flush=True)
        return cls(web, threads=threads)

    def transcribe_small(self, samples, rate):
        if rate != 16000:
            from scipy.signal import resample_poly

            common = gcd(rate, 16000)
            samples = resample_poly(samples, 16000 // common, rate // common)
        segments, _ = self.model.transcribe(
            samples, language="en", task="transcribe", beam_size=3, temperature=0.0,
            condition_on_previous_text=False, without_timestamps=True,
        )
        # No hotwords: the injected vocabulary prompt made small.en loop ("Hey Chris, X? Hey Chris, X? ...")
        # and did not improve the domain words in a 20-clip check.
        return " ".join(segment.text for segment in segments)

    def transcribe_tiny(self, samples, rate):
        stream = self.model.create_stream()
        stream.accept_waveform(rate, samples)
        self.model.decode_stream(stream)
        return stream.result.text

    def decode(self, pcm, rate):
        samples = np.frombuffer(pcm, dtype="<f4")
        if not np.isfinite(samples).all():
            raise ValueError("Invalid microphone samples.")
        with self.lock:
            start = time.monotonic()
            text = collapse_repeats(" ".join(self.transcribe(samples, rate).split()))
        return dict(text=text, decodeMs=1000 * (time.monotonic() - start), backend="native",
                    model=self.model_name)
