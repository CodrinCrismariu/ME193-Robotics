"""Encode a real utterance on its own clock for the published SemTalk networks."""
import argparse
import gc
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import soxr
import torch
from transformers import CLIPTextModelWithProjection, CLIPTokenizer, HubertForCTC, Wav2Vec2FeatureExtractor

from motion.word_alignment import align

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "semtalk"
FPS = 30
PRE = 4
STRIDE = 60


def rhythm(wave, count):
    hop, width = 512, 1024
    padded = np.pad(wave, (0, width))
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop][:max(1, int(np.ceil(len(wave) / hop)))]
    energy = (windows ** 2).sum(axis=1)
    peaks = abs(windows).max(axis=1)
    onset = np.zeros(len(windows))
    detected = librosa.onset.onset_detect(y=wave, sr=16000, hop_length=hop, units="frames")
    onset[detected[detected < len(onset)]] = 1.
    sample_time = np.arange(count) / FPS
    measured_time = np.arange(len(windows)) * hop / 16000
    return np.stack([np.interp(sample_time, measured_time, v) for v in (peaks, energy, onset)], axis=-1)


def padded_text(words, total):
    frames = np.full(total, "", dtype=object)
    for item in words:
        start = max(0, int(np.ceil(item["start"] * FPS)))
        end = min(total, int(np.floor(item["end"] * FPS)) + 1)
        frames[start:end] = item["text"].lower().strip(" \t\r\n\"“”‘’.,?!:;()[]{}")
    sentences = []
    for start in range(0, total - PRE, STRIDE):
        end = (start + STRIDE + PRE) / FPS
        sentences.append(" ".join(w["text"] for w in words if w["end"] >= start / FPS and w["start"] < end))
    return frames.astype(str), sentences


@torch.inference_mode()
def encode(manifest):
    torch.set_num_threads(4)
    jobs = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))
    hubert_dir = ASSETS / "hubert"
    model = HubertForCTC.from_pretrained(hubert_dir, local_files_only=True).eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(hubert_dir, local_files_only=True)
    vocab = {k.lower(): v for k, v in json.loads((hubert_dir / "vocab.json").read_text()).items()}
    surfaces = []
    for job in jobs:
        wave, rate = sf.read(job["voice"], dtype="float32", always_2d=True)
        wave = wave.mean(axis=1)
        if rate != 16000:
            wave = soxr.resample(wave, rate, 16000, quality="HQ")
        seconds = len(wave) / 16000
        if seconds <= 0:
            raise ValueError("The utterance contains no audio samples.")
        count = max(2, round(seconds * FPS))
        total = PRE + STRIDE * max(1, int(np.ceil((count - PRE) / STRIDE)))
        values = processor(np.pad(wave, (0, max(0, 400 - len(wave)))), sampling_rate=16000, return_tensors="pt").input_values
        chunks = []
        for start in range(0, values.shape[-1], 320000):
            # The feature extractor uses a 400-sample receptive field at a 320-sample stride.
            part = values[:, start:start + 320080]
            if part.shape[1] >= 400:
                chunks.append(model.hubert(part).last_hidden_state)
        hidden = torch.cat(chunks, dim=1)
        logits = model.lm_head(hidden)[0].log_softmax(-1).numpy()
        words = align(job["reply"], logits, vocab, seconds) if np.max(abs(wave)) > .0001 else None
        timing = "HuBERT CTC on the playback waveform"
        if words is None:
            timing = "estimated word boundaries"
            words = []
            tokens = job["reply"].split()
            edges = np.linspace(0, seconds, len(tokens) + 1)
            for i, token in enumerate(tokens):
                words.append(dict(start=float(edges[i]), end=float(edges[i + 1]), text=token))
        tokens, sentences = padded_text(words, total)
        speech = torch.nn.functional.interpolate(hidden.transpose(1, 2), size=count, mode="linear", align_corners=True)[0].T.numpy()
        beat = rhythm(wave, count)
        features = dict(hubert=np.pad(speech, ((0, total-count), (0, 0)), mode="edge").astype(np.float16),
                        rhythm=np.pad(beat, ((0, total-count), (0, 0))).astype(np.float32),
                        tokens=tokens, count=count, seconds=seconds, words=json.dumps(words), timing=timing)
        surfaces.append((job, features, sentences))
    del model, processor
    gc.collect()
    clip_dir = ASSETS / "clip"
    tokenizer = CLIPTokenizer.from_pretrained(clip_dir, local_files_only=True)
    clip = CLIPTextModelWithProjection.from_pretrained(clip_dir, local_files_only=True).eval()
    neutral = "中立/neutral"
    for job, features, sentences in surfaces:
        batch = tokenizer(sentences + [neutral], padding=True, max_length=77, truncation=True, return_tensors="pt")
        embeddings = clip(**batch).text_embeds.numpy()
        np.savez_compressed(job["output"], **features, clip=embeddings[:-1], emotion=embeddings[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests")
    encode(parser.parse_args().requests)

