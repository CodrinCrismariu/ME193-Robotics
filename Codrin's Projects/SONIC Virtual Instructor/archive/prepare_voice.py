"""Create a private Qwen reference profile from a time-coded recording and its transcript."""
import argparse
import hashlib
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent


def resample(audio, source_hz, target_hz):
    factor = gcd(source_hz, target_hz)
    return resample_poly(audio, target_hz // factor, source_hz // factor, axis=0).astype(np.float32)


def isolate_vocals(audio, hz):
    import torch
    import torchaudio

    torch.set_num_threads(3)
    pipeline = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
    model = pipeline.get_model().eval()
    if hz != pipeline.sample_rate:
        audio = resample(audio, hz, pipeline.sample_rate)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    stereo = torch.from_numpy(audio[:, :2].copy().T)
    mean = stereo.mean(dim=0)
    center, scale = mean.mean(), mean.std().clamp_min(1e-6)
    rate = pipeline.sample_rate
    length, stride = rate * 8, rate * 6
    isolated = torch.zeros_like(stereo)
    weights = torch.zeros(stereo.shape[1])
    with torch.inference_mode():
        for start in range(0, stereo.shape[1], stride):
            cropped = stereo[:, start:start + length]
            size = cropped.shape[-1]
            block = torch.nn.functional.pad((cropped - center) / scale, (0, length - size))
            voice = model(block[None])[0, model.sources.index("vocals"), :, :size] * scale
            window = torch.ones(size)
            fade = min(rate, size // 2)
            if start and fade:
                window[:fade] = torch.linspace(.001, 1, fade)
            if start + size < stereo.shape[1] and fade:
                window[-fade:] = torch.linspace(1, .001, fade)
            isolated[:, start:start + size] += voice * window
            weights[start:start + size] += window
    return (isolated / weights).T.numpy(), rate


def save_crop(audio, hz, start, end, dest):
    if not 0 <= start < end <= len(audio) / hz + .001:
        raise ValueError("The excerpt must fall inside the source recording.")
    mono = audio[round(start * hz):round(end * hz)].mean(axis=1)
    x = resample(mono, hz, 24000) if hz != 24000 else mono.copy()
    x -= x.mean()
    peak = float(np.max(abs(x)))
    if peak < .002:
        raise ValueError("The selected excerpt is silent.")
    x *= .85 / peak
    fade = min(120, len(x) // 2)
    if fade:
        x[:fade] *= np.linspace(0, 1, fade)
        x[-fade:] *= np.linspace(1, 0, fade)
    sf.write(dest, x, 24000, subtype="PCM_16")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--source-url")
    parser.add_argument("--held-out", type=float, nargs=2, metavar=("START", "END"))
    parser.add_argument("--separate", action="store_true", help="Separate interview speech from background music.")
    parser.add_argument("--output", type=Path, default=ROOT / "assets/voice/private")
    args = parser.parse_args()
    if not args.transcript.strip():
        parser.error("A transcript of the reference excerpt is required.")
    if args.held_out and max(args.start, args.held_out[0]) < min(args.end, args.held_out[1]):
        parser.error("The evaluation excerpt must be disjoint from the voice prompt.")
    audio, hz = sf.read(args.recording, dtype="float32", always_2d=True)
    if args.separate:
        audio, hz = isolate_vocals(audio, hz)
    args.output.mkdir(parents=True, exist_ok=True)
    save_crop(audio, hz, args.start, args.end, args.output / "reference.wav")
    if args.held_out:
        save_crop(audio, hz, *args.held_out, args.output / "held-out.wav")
    meta = dict(label=args.label, reference="reference.wav", transcript=args.transcript.strip(),
                source_url=args.source_url, reference_seconds=[args.start, args.end],
                held_out_seconds=args.held_out, separated=bool(args.separate),
                input_sha256=hashlib.sha256(args.recording.read_bytes()).hexdigest())
    (args.output / "profile.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

