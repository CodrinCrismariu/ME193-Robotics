"""Synthesize the film narration in the professor's voice (the live demo's Pocket bundle), one WAV per beat.

    .venv/Scripts/python -m films.explainer.narrate            # from the repo root; writes films/explainer/audio/
    .venv/Scripts/python -m films.explainer.narrate 3 5        # only beats 3 and 5
    .venv/Scripts/python -m films.explainer.narrate --lines F  # Qwen job input: TAKES takes of every sentence spelling
    .venv/Scripts/python -m films.explainer.narrate --qwen DIR # assemble the beats from the Qwen takes in DIR

Each sentence is rendered separately and joined with a short pause, the way the live page streams phrases.
Writes films/explainer/audio/beatN.wav and films/explainer/audio/timing.json (seconds per beat and per sentence).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from professor_action.display_voice import DisplayVoice
from professor_action.wave_demo import VOICE

OUT = Path(__file__).resolve().parent / "audio"
GAP = 0.24  # seconds of silence between sentences

# Spelled for the speech model (acronyms written out so they are read, not guessed).
BEATS = [
    ["This is Chris's Retirement Plan.",
     "A robot teacher built from a laptop, an Arduino Uno Q, and a simulated Unitree G one humanoid."],
    ["A student near the camera says: Hey Chris, bough, and then explain torque.",
     "Whisper, on the laptop, turns the speech into text, and sends it to the Uno Q.",
     "Commands can also arrive over the network, through M. Q. T. T."],
    ["On the Uno Q runs a language model with one point two billion parameters.",
     "We fine-tuned it with Lora on about twelve hundred example replies.",
     "Now its replies are much shorter, and it calls a tool when needed twenty four times out of twenty five."],
    ["Its skills are tools.",
     "Display writes on the L E D matrix, read yaw reports the heading from the simulated I M U, and this request uses move."],
    ["On the laptop, a diffusion model turns noise into ten candidate motions.",
     "Each is checked for the action and for balance, and the best one wins.",
     "Then Sonic, a learned whole body controller, makes the simulated robot follow it without falling."],
    ["The voice is a clone.",
     "Qwen three T T S, a large speech model, heard five seconds of my voice and read hundreds of new lines.",
     "Then we fine-tuned Pocket T T S, a small, fast model, on six hundred forty of them, with Lora.",
     "It also trained with partly generated audio history, to cope with its own mistakes.",
     "Now it runs live on the laptop, and the audio drives the lips."],
    ["The face is a 3D model, drawn live in the browser.",
     "It started from a premade Blender model, reshaped to match an original picture of me.",
     "Ten blend shapes move the jaw, lips and eyelids, and a speech model drives them straight from the audio.",
     "With the webcam on, the eyes follow the viewer."],
    ["The timing follows the request.",
     "Bough, and then explain: speech waits until the bough is nearly done.",
     "Bough while explaining: speech and motion overlap."],
    ["Over M. Q. T. T., the Uno Q also reports its status, and when asked, replies with I am done, or the robot's yaw.",
     "And that is Chris's Retirement Plan."],
]

# Qwen reads acronyms differently from Pocket; each spelling here is rendered and Whisper keeps the best take.
ALTS = {"M. Q. T. T.": ["MQTT", "M Q T T", "M-Q-T-T"]}
TAKES = 3
QWEN = "Qwen3-TTS-12Hz-1.7B-Base"


def spellings(text):
    for key, options in ALTS.items():
        if key in text:
            return [text.replace(key + ",", o + ",").replace(key, o + ".") for o in options]
    return [text]


def merge_words(words):
    """Join Whisper's split hyphenations ("pre", "-made") back into one word ("premade")."""
    out = []
    for w in words:
        if w[0].startswith("-") and out:
            out[-1] = [out[-1][0] + w[0].lstrip("-"), out[-1][1], w[2]]
        else:
            out.append(w)
    return out


def write_lines(path):
    rows = [dict(id=f"b{b}s{s}a{a}t{t}", text=text)
            for b, sentences in enumerate(BEATS) for s, sentence in enumerate(sentences)
            for a, text in enumerate(spellings(sentence)) for t in range(TAKES)]
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "lines")


def squash(text):
    """Lowercase letters and digits only, so spelled acronyms (M Q T T) and written ones (MQTT) compare equal."""
    import re
    return re.sub(r"[^a-z0-9]", "", text.lower())


def heard(asr, audio, rate):
    from scipy.signal import resample_poly
    segments, _ = asr.transcribe(resample_poly(audio, 16000, rate).astype("float32"), beam_size=5,
                                 word_timestamps=True, condition_on_previous_text=False)
    return [w for seg in segments for w in seg.words]


def assemble_qwen(folder, asr):
    """Best take per sentence: closest Whisper transcript to the script, then closest to the median take length."""
    from difflib import SequenceMatcher
    folder, picks, timing = Path(folder), {}, {}
    for b, sentences in enumerate(BEATS):
        parts, rate, lengths = [], None, []
        for s, sentence in enumerate(sentences):
            target = squash(spellings(sentence)[0])
            takes = []
            for wav in sorted(folder.glob(f"b{b}s{s}a*t*.wav")):
                audio, rate = sf.read(wav, dtype="float32")
                # Trim near-silent lead-in and tail so the sentence gap stays GAP.
                loud = np.flatnonzero(np.abs(audio) > .02)
                audio = audio[max(0, loud[0] - round(.05 * rate)):loud[-1] + round(.12 * rate)]
                text = " ".join(w.word.strip() for w in heard(asr, audio, rate))
                takes.append([SequenceMatcher(None, target, squash(text)).ratio(), wav.stem, text, audio])
            median = float(np.median([len(t[3]) for t in takes]))
            takes.sort(key=lambda t: (-round(t[0], 2), abs(len(t[3]) - median)))
            for score, stem, text, _ in takes:
                print(f"  {stem} {score:.3f} | {text}")
            score, stem, text, audio = takes[0]
            print(f"b{b}s{s} -> {stem}", flush=True)
            picks[f"{b}.{s}"] = dict(take=stem, score=round(score, 3), heard=text)
            # Even loudness across takes (RMS of the voiced part), peak-limited.
            audio = audio * (.08 / max(float(np.sqrt(np.mean(audio[np.abs(audio) > .02] ** 2))), 1e-4))
            audio = audio / max(1.0, float(np.abs(audio).max()) / .95)
            if parts:
                parts.append(np.zeros(round(GAP * rate), "float32"))
            parts.append(audio.astype("float32"))
            lengths.append(round(len(audio) / rate, 3))
        full = np.concatenate(parts)
        sf.write(OUT / f"beat{b}.wav", full, rate)
        words = [[w.word.strip().lower().strip(".,:;!?\"'"), round(w.start, 3), round(w.end, 3)]
                 for w in heard(asr, full, rate)]
        words = merge_words(words)
        timing[str(b)] = dict(seconds=round(len(full) / rate, 3), sentences=lengths, text=sentences, words=words,
                              heard=" ".join(w[0] for w in words), voice=QWEN)
        print(b, timing[str(b)]["seconds"], "|", timing[str(b)]["heard"], flush=True)
    (OUT / "timing.json").write_text(json.dumps(timing, indent=1))
    (OUT / "qwen_picks.json").write_text(json.dumps(picks, indent=1))
    print("total", round(sum(v["seconds"] for v in timing.values()), 2))


def main():
    if sys.argv[1:2] == ["--lines"]:
        return write_lines(sys.argv[2])
    if sys.argv[1:2] == ["--qwen"]:
        from faster_whisper import WhisperModel
        return assemble_qwen(sys.argv[2], WhisperModel("small.en", device="cpu", compute_type="int8"))
    only = {int(a) for a in sys.argv[1:]}
    OUT.mkdir(exist_ok=True)
    timing_path = OUT / "timing.json"
    timing = json.loads(timing_path.read_text()) if only and timing_path.is_file() else {}
    voice = DisplayVoice(VOICE)
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    asr = WhisperModel("small.en", device="cpu", compute_type="int8")
    try:
        for b, sentences in enumerate(BEATS):
            if only and b not in only:
                continue
            parts, rate, lengths = [], None, []
            for s, text in enumerate(sentences):
                turn = f"{b:02d}{s:02d}".ljust(32, "a")
                voice.synthesize(turn, 0, text, opening=(s == 0))
                audio, rate = sf.read(voice.clip(turn, 0) / "voice.wav", dtype="float32")
                if parts:
                    parts.append(np.zeros(round(GAP * rate), "float32"))
                parts.append(audio)
                lengths.append(round(len(audio) / rate, 3))
            full = np.concatenate(parts)
            sf.write(OUT / f"beat{b}.wav", full, rate)
            segments, _ = asr.transcribe(resample_poly(full, 16000, rate).astype("float32"), beam_size=5,
                                         word_timestamps=True, condition_on_previous_text=False)
            words = merge_words([[w.word.strip().lower().strip(".,:;!?\"'"), round(w.start, 3), round(w.end, 3)]
                                 for seg in segments for w in seg.words])
            timing[str(b)] = dict(seconds=round(len(full) / rate, 3), sentences=lengths, text=sentences, words=words,
                                  heard=" ".join(w[0] for w in words))
            print(b, timing[str(b)]["seconds"], lengths, "|", timing[str(b)]["heard"], flush=True)
    finally:
        voice.close()
    timing_path.write_text(json.dumps(timing, indent=1))
    print("total", round(sum(v["seconds"] for v in timing.values()), 2))


if __name__ == "__main__":
    main()
