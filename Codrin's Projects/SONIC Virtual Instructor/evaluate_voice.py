"""Score a held-out interview excerpt and generated replies with separate ASR/speaker models."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import soundfile as sf
import soxr
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, Wav2Vec2FeatureExtractor, WavLMForXVector

from speech import spoken_form

ROOT = Path(__file__).resolve().parent


def read(path):
    wav, hz = sf.read(path, always_2d=True, dtype="float32")
    return soxr.resample(wav.mean(axis=1), hz, 16000, quality="HQ")


def normalized(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", spoken_form(text.replace("°", " degrees")).lower())


def distance(words, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, word in enumerate(words, 1):
        row = [i]
        for j, candidate in enumerate(hypothesis, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j-1] + (word != candidate)))
        previous = row
    return previous[-1]


def whisper_scores(model_path, jobs):
    from faster_whisper import WhisperModel
    model = WhisperModel(str(model_path), device="cpu", compute_type="int8", cpu_threads=3,
                         local_files_only=True)
    results = {}
    for label, (wav, target_text) in jobs.items():
        segments, _ = model.transcribe(wav, language="en", beam_size=5, temperature=0,
                                       condition_on_previous_text=False)
        transcript = " ".join(segment.text.strip() for segment in segments)
        words = normalized(target_text)
        results[label] = dict(decoded=transcript, word_edits=distance(words, normalized(transcript)),
                              target_words=len(words))
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-text", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--candidate", action="append", nargs=2, metavar=("LABEL", "WAV"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sv-model", default=str(ROOT / "assets/voice/evaluation/wavlm"))
    parser.add_argument("--asr-model", default=str(ROOT / "assets/echo_g/models/wav2vec2-large-xlsr-53-english"))
    parser.add_argument("--whisper-model", type=Path, help="Optional local faster-whisper English model for an independent second transcript.")
    args = parser.parse_args()
    torch.set_num_threads(3)
    files = {"reference": args.reference, "held_out": args.held_out, **{k: Path(v) for k, v in args.candidate}}
    waves = {k: read(path) for k, path in files.items()}
    proc = Wav2Vec2FeatureExtractor.from_pretrained(args.sv_model, local_files_only=True)
    model = WavLMForXVector.from_pretrained(args.sv_model, local_files_only=True).eval()
    vectors = {}
    for key, wav in waves.items():
        X = proc(wav, sampling_rate=16000, return_tensors="pt").input_values
        vectors[key] = torch.nn.functional.normalize(model(X).embeddings, dim=-1)[0]
    del model
    expected = args.target_text.read_text(encoding="utf-8").strip()
    report = {"target_text": expected, "reference_and_held_out_session": "same interview, disjoint time intervals",
              "speaker_metric": "cosine similarity against the held-out excerpt using microsoft/wavlm-base-plus-sv",
              "asr": "greedy wav2vec2-large-xlsr-53-english, with no target transcript supplied to the decoder",
              "clips": {}}
    proc = Wav2Vec2Processor.from_pretrained(args.asr_model, local_files_only=True)
    asr = Wav2Vec2ForCTC.from_pretrained(args.asr_model, local_files_only=True).eval()
    for key, wav in waves.items():
        X = proc(wav, sampling_rate=16000, return_tensors="pt").input_values
        transcript = proc.decode(asr(X).logits.argmax(-1)[0])
        record = {"seconds": round(len(wav) / 16000, 3),
                  "sha256": hashlib.sha256(files[key].read_bytes()).hexdigest(),
                  "heldout_speaker_cosine": round(float(vectors[key] @ vectors["held_out"]), 4),
                  "decoded": transcript}
        if key not in {"reference", "held_out"}:
            target = normalized(expected)
            edits = distance(target, normalized(transcript))
            record.update(word_edits=edits, target_words=len(target), word_error_rate=round(edits / len(target), 3))
        report["clips"][key] = record
    if args.whisper_model:
        jobs = {k: (waves[k], expected) for k, _ in args.candidate}
        report["whisper_check"] = whisper_scores(args.whisper_model, jobs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

