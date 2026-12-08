"""Generate a PCM file in the isolated Qwen3-TTS environment."""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def utterances(text, limit=52):
    # Keep natural sentence context. Split long replies at sentence/clause boundaries.
    groups = []
    current = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        if len(sentence.split()) > limit:
            clauses = re.split(r"(?<=[,;:])\s+", sentence)
        else:
            clauses = [sentence]
        for clause in clauses:
            words = clause.split()
            if len(current) + len(words) > limit and current:
                groups.append(" ".join(current))
                current = []
            while len(words) > limit:
                groups.append(" ".join(words[:limit]))
                words = words[limit:]
            current.extend(words)
    if current:
        groups.append(" ".join(current))
    return groups


def generate(job):
    torch.set_num_threads(job["threads"])
    torch.set_num_interop_threads(1)
    device = job["device"]
    dtype = getattr(torch, job["dtype"])
    model = Qwen3TTSModel.from_pretrained(job["model_dir"], device_map=device, dtype=dtype,
                                           local_files_only=True, attn_implementation="sdpa")
    if job["backend"] == "qwen-reference":
        prompt = model.create_voice_clone_prompt(ref_audio=job["reference"],
                                                ref_text=job["transcript"], x_vector_only_mode=False)
    chunks = []
    for index, sentence in enumerate(utterances(job["spoken_text"])):
        torch.manual_seed(job["seed"] + index)
        # 12.5 acoustic frames per second. The generous cap covers slow speakers.
        max_tokens = max(64, math.ceil((len(sentence.split()) * .9 + 3) * 12.5))
        options = dict(language="English", text=sentence, max_new_tokens=max_tokens,
                       do_sample=True, temperature=.8, top_p=.95,
                       subtalker_dosample=True, subtalker_temperature=.8)
        if job["backend"] == "qwen-reference":
            waves, hz = model.generate_voice_clone(**options, voice_clone_prompt=prompt)
        else:
            waves, hz = model.generate_custom_voice(**options, speaker=job["speaker"])
        audio = np.asarray(waves[0], dtype=np.float32).reshape(-1)
        if not len(audio) or not np.isfinite(audio).all() or np.max(abs(audio)) < .001:
            raise RuntimeError("Qwen-TTS returned empty or invalid speech.")
        if len(audio) / hz > (max_tokens - 1) / 12.5:
            raise RuntimeError("Qwen-TTS reached the generation cap before the reply was complete.")
        if index:
            chunks.append(np.zeros(int(.16 * hz), np.float32))
        chunks.append(audio)
    if not chunks:
        raise ValueError("Enter words to synthesize.")
    speech = np.concatenate(chunks)
    peak = max(float(np.max(abs(speech))), .95)
    sf.write(job["output"], speech * (.95 / peak), hz, subtype="PCM_16")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    with torch.inference_mode():
        generate(json.loads(args.job.read_text(encoding="utf-8")))

