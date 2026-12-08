"""Benchmark a resident Pocket voice on private matched texts."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import re
import statistics
import time

import numpy as np
import soundfile as sf
import torch
import yaml

from pocket_tts import TTSModel


def render(model, state, text, *, context=False):
    rate = model.sample_rate
    started = time.perf_counter()
    parts = []
    first_packet = first_voice = playback_end = None
    underrun = 0.
    frames = 0
    for chunk in model.generate_audio_stream(state, text, teacher_force_previous_chunk=context):
        elapsed = time.perf_counter() - started
        pcm = chunk.detach().cpu().numpy().reshape(-1)
        if not len(pcm):
            continue
        if first_packet is None:
            first_packet = elapsed
            playback_end = elapsed + .25
        if first_voice is None:
            step = rate // 100
            blocks = pcm[:len(pcm)//step*step].reshape(-1, step)
            audible = np.flatnonzero(np.sqrt(np.mean(blocks*blocks, axis=1)) > .003)
            if len(audible):
                first_voice = elapsed + int(audible[0]) * step/rate
        underrun = max(underrun, elapsed-playback_end)
        playback_end = max(elapsed, playback_end) + len(pcm)/rate
        parts.append(pcm)
        frames += len(pcm)

    synthesis = time.perf_counter() - started
    if first_voice is None:
        raise ValueError("Pocket did not generate audible speech")
    audio = np.concatenate(parts)
    if not np.isfinite(audio).all():
        raise ValueError("Pocket returned invalid PCM")
    result = dict(seconds=frames/rate, first_packet_s=first_packet, first_voice_s=first_voice,
                  synthesis_s=synthesis, real_time_factor=synthesis/(frames/rate),
                  max_underrun_s=underrun, chunks=len(parts))
    return audio, result


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text(encoding="utf8"))
    config["weights_path"] = str(args.weights.resolve(strict=True))
    config["flow_lm"]["lookup_table"]["tokenizer_path"] = str(args.tokenizer.resolve(strict=True))
    installed = args.out/"inference.yaml"
    installed.write_text(yaml.safe_dump(config), encoding="utf8")
    started = time.perf_counter()
    model = TTSModel.load_model(config=installed, quantize=args.int8).eval()
    load_s = time.perf_counter() - started
    started = time.perf_counter()
    state = model.get_state_for_audio_prompt(args.reference.resolve(strict=True))
    condition_s = time.perf_counter() - started
    torch.manual_seed(571)
    render(model, state, "The encoder measures the joint angle.")
    print(f"{args.out.name}: ready after {load_s:.2f} s of model loading and {condition_s:.2f} s of conditioning",
          flush=True)

    def take(row, filename, *, context=False):
        seed = int.from_bytes(hashlib.sha256(row["text"].encode()).digest()[:4], "big")
        torch.manual_seed(seed)
        audio, result = render(model, state, row["text"], context=context)
        sf.write(filename, audio, model.sample_rate, subtype="PCM_16")
        return dict(id=row["id"], **result)

    rows = [json.loads(line) for line in args.lines.read_text(encoding="utf8").splitlines()]
    results = []
    for row in rows:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", row["id"]):
            raise ValueError("Invalid evaluation line ID")
        results.append(take(row, args.out/(row["id"]+".wav")))
        if len(results) % 6 == 0:
            print(args.out.name, "recorded", len(results), flush=True)

    long_reply = {}
    if args.long_reply:
        row = dict(id="long", text=args.long_reply.read_text(encoding="utf8").strip())
        for context in (False, True):
            mode = "context" if context else "independent"
            long_reply[mode] = take(row, args.out/("long-"+mode+".wav"), context=context)

    metrics = ("first_packet_s", "first_voice_s", "synthesis_s", "real_time_factor", "max_underrun_s")
    summary = {name:statistics.median(r[name] for r in results) for name in metrics}
    report = dict(threads=args.threads, int8=args.int8, sample_rate=model.sample_rate,
                  load_s=load_s, conditioning_s=condition_s, rows=results, medians=summary, long=long_reply)
    (args.out/"timings.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(args.out.name, summary, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("config", "weights", "tokenizer", "lines", "reference", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--long-reply", type=Path)
    run(parser.parse_args())
