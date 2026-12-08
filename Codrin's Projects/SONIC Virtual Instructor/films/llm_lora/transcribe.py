"""Word timestamps for the voiceover: python -m films.llm_lora.transcribe  (repo .venv, HF_HUB_OFFLINE=1)."""
import json
from pathlib import Path

import soundfile as sf
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

VOICE = Path(__file__).resolve().parent / "voice"
audio, rate = sf.read(VOICE / "voiceover.wav", dtype="float32")
asr = WhisperModel("small.en", device="cpu", compute_type="int8")
segments, _ = asr.transcribe(resample_poly(audio, 16000, rate).astype("float32"), beam_size=5, word_timestamps=True,
                             condition_on_previous_text=False, initial_prompt="LoRA, LFM 2.5, Uno Q, Qwen3 32B, softmax.")
words = []
for seg in segments:
    print(f"[{seg.start:7.2f} {seg.end:7.2f}] {seg.text}", flush=True)
    for w in seg.words:
        raw = w.word.strip()
        words.append([raw.lower().strip(".,:;!?\"'"), round(w.start, 3), round(w.end, 3), raw])
(VOICE / "timing.json").write_text(json.dumps(dict(seconds=round(len(audio) / rate, 3), words=words), indent=0))
print(len(words), "words")
