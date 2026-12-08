"""Render the film narration with Qwen3-TTS (voice-cloned from the professor reference), several takes per line.

Runs on the Tufts GPU job (cluster/film-qwen.sbatch). Reads a JSONL of {"id", "text"} rows and writes ID.wav per row.
films.explainer.narrate --qwen DIR then picks the best take of each sentence with Whisper and assembles the beats.
"""
import argparse
import json
import math
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--ref", type=Path, required=True, help="folder with reference.wav and profile.json")
    a.add_argument("--lines", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--batch", type=int, default=8)
    args = a.parse_args()
    model = Qwen3TTSModel.from_pretrained(str(args.model), device_map="cuda", dtype=torch.bfloat16,
                                          local_files_only=True, attn_implementation="sdpa")
    profile = json.loads((args.ref / "profile.json").read_text(encoding="utf-8-sig"))
    prompt = model.create_voice_clone_prompt(ref_audio=str(args.ref / "reference.wav"), ref_text=profile["transcript"],
                                             x_vector_only_mode=False)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in args.lines.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if not (args.out / f"{r['id']}.wav").exists()]
    for i in range(0, len(rows), args.batch):
        batch = rows[i:i + args.batch]
        texts = [r["text"] for r in batch]
        torch.manual_seed(zlib.crc32(batch[0]["id"].encode()))
        caps = [max(90, math.ceil((len(t.split()) * .9 + 3) * 12.5)) for t in texts]
        with torch.inference_mode():
            waves, sr = model.generate_voice_clone(
                text=texts, language="English", voice_clone_prompt=prompt, max_new_tokens=max(caps), do_sample=True,
                temperature=.8, top_p=.95, subtalker_dosample=True, subtalker_temperature=.8)
        for row, wave, cap in zip(batch, waves, caps):
            audio = np.asarray(wave, dtype=np.float32).reshape(-1)
            secs = len(audio) / sr
            if not len(audio) or not np.isfinite(audio).all() or np.abs(audio).max() < .005 or secs >= (cap - 1) / 12.5:
                print("rejected", row["id"], round(secs, 2), flush=True)
                continue
            sf.write(args.out / f"{row['id']}.wav", audio, sr, subtype="FLOAT")
            print(row["id"], round(secs, 2), flush=True)


if __name__ == "__main__":
    main()
