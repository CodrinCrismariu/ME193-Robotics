"""Pre-synthesize short thinking fillers in the professor's voice for instant playback after "Hey Chris, ...".

    python -m professor_action.make_fillers      # writes runs/uno-face/web/display/fillers/*.wav + fillers.json
"""
import json
import shutil
from pathlib import Path

import soundfile as sf

from head_display.articulation import timeline
from professor_action.display_voice import CALIBRATION, DisplayVoice
from professor_action.wave_demo import VOICE, WEB

FILLERS = ["Hmm.", "Okay.", "Oh, good one.", "Ah, okay.", "Mm, let me think.", "Oh, nice."]


def main():
    out = Path(WEB) / "display/fillers"
    out.mkdir(parents=True, exist_ok=True)
    voice = DisplayVoice(VOICE)
    manifest = []
    try:
        for i, text in enumerate(FILLERS):
            voice.synthesize("f" * 32, i, text, opening=True)
            clip = voice.clip("f" * 32, i)
            name = f"filler-{i}.wav"
            shutil.copyfile(clip / "voice.wav", out / name)
            shutil.copyfile(clip / "face.json", out / f"filler-{i}.json")  # mouth animation for the clip
            audio, rate = sf.read(out / name)
            manifest.append(dict(file=name, face=f"filler-{i}.json", text=text, seconds=round(len(audio) / rate, 3)))
            print(manifest[-1], flush=True)
    finally:
        voice.close()
    (out / "fillers.json").write_text(json.dumps(manifest, indent=1))


def add_faces():
    """Write mouth animation for already synthesized fillers (no voice model needed)."""
    out = Path(WEB) / "display/fillers"
    manifest = json.loads((out / "fillers.json").read_text())
    for row in manifest:
        row["face"] = row["file"].replace(".wav", ".json")
        (out / row["face"]).write_text(json.dumps(timeline(out / row["file"], CALIBRATION / "calibration.npz"),
                                                  separators=(",", ":")))
    (out / "fillers.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
