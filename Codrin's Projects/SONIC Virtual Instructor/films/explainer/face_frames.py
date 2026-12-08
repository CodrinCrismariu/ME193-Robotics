"""Render the professor's 3D face (runs/uno-face/web/professor.glb) lip-syncing each narration beat, as JPEG frames.

Uses the same portrait scene, camera, lights and audio-driven mouth timeline as the live page and record_simulation.
Run from the repo root after films.explainer.narrate:

    .venv/Scripts/python -m films.explainer.face_frames OUT_DIR [beat ...]     # per-beat mouth frames (first pass)
    .venv/Scripts/python -m films.explainer.face_frames OUT_DIR --track        # whole-film track, needs audio/film_clock.json

Per-beat mode writes OUT_DIR/neutral.jpg and OUT_DIR/bN/0000.jpg ... at FPS frames per second of beat N's audio.
Track mode writes OUT_DIR/track/00000.jpg ... on the film clock logged by the final-quality render: the mouth follows
whichever beat is speaking, and the live page's PortraitAttention adds blinks and idle head and eye drift throughout,
plus a small nod that follows the jaw while speaking.
"""
import base64
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import head_display.record_simulation as rec
from head_display.articulation import timeline
from character.human_base.mouth_profile import PROFILE
import numpy as np
from professor_action.display_voice import CALIBRATION

AUDIO = Path(__file__).resolve().parent / "audio"
FPS = 30
rec.PANE, rec.VIEW_HEIGHT = 800, 500  # 16:10, the laptop screen's aspect
TRACK_CAPTURE = """
import {createPortrait} from './portrait_scene.js';
import {PortraitAttention} from './attention.js';
const canvas=document.querySelector('canvas');
createPortrait(canvas).then(p=>{
  let seed=20261207;  // deterministic blink times
  Math.random=()=>{seed=(seed*16807)%2147483647;return (seed-1)/2147483646;};
  const attention=new PortraitAttention(false);
  let jaw=0;
  window.setTake=async url=>{window.take=await (await fetch(url)).json();};
  window.captureFrame=(film,seconds)=>{
    const speaking=seconds>=0 && window.take && seconds<take.seconds;
    if(!speaking)p.neutral();
    const a=attention.step(film*1000,null,speaking);
    const open=speaking ? Math.max(0,take.weights[Math.min(Math.floor(seconds*take.fps),take.weights.length-1)][0]) : 0;
    jaw+=(open-jaw)*.18;
    // A little more life than the mounted display's idle: wider drift and a nod that follows the jaw.
    a.yaw*=1.6; a.roll*=1.6; a.pitch=a.pitch*1.4+.05*jaw;
    p.render(speaking ? take : null,seconds,a);
    return canvas.toDataURL('image/jpeg',.96).split(',')[1];
  };
  window.ready=true;
}).catch(e=>window.captureError=String(e));
"""


def main():
    out = Path(sys.argv[1]).resolve()
    timing = json.loads((AUDIO / "timing.json").read_text())
    track = "--track" in sys.argv[2:]
    if track:
        rec.CAPTURE = TRACK_CAPTURE
        clock = json.loads((AUDIO / "film_clock.json").read_text())
    beats = sorted(int(b) for b in timing) if track else ([int(b) for b in sys.argv[2:]] or sorted(int(b) for b in timing))
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        turns = []
        for b in beats:
            turn = scratch / f"turn{b}"
            turn.mkdir()
            # The narration was synthesized from the registered professor reference (films.explainer.narrate), so it is
            # tagged with that reference, as DisplayVoice does for live clips; the mouth model then accepts it.
            wav = turn / "voice.wav"
            shutil.copyfile(AUDIO / f"beat{b}.wav", wav)
            with np.load(PROFILE, allow_pickle=False) as model:
                reference = str(model["reference_sha256"])
            (turn / "voice.json").write_text(json.dumps(dict(
                reference_sha256=reference, output_sha256=hashlib.sha256(wav.read_bytes()).hexdigest())))
            take = timeline(wav, CALIBRATION / "calibration.npz")
            (turn / "face.json").write_text(json.dumps(take))
            turns.append(turn)
            print("timeline", b, round(take["seconds"], 2), flush=True)
        web = scratch / "web"
        web.mkdir()
        with rec.portrait_server(web, turns) as browser:
            def grab(seconds, path, film=None):
                if film is None:
                    jpg = browser.execute_script("return captureFrame(arguments[0])", seconds)
                else:
                    jpg = browser.execute_script("return captureFrame(arguments[0], arguments[1])", film, seconds)
                path.write_bytes(base64.b64decode(jpg))
            if track:
                folder = out / "track"
                folder.mkdir(parents=True, exist_ok=True)
                starts = {int(b): t for b, t in clock["starts"].items()}
                loaded_beat = None
                for n in range(int(clock["seconds"] * FPS) + 2):
                    t = n / FPS
                    # The latest beat that has started; its local time runs past its audio into the following gap.
                    beat = max((b for b, t0 in starts.items() if t0 <= t), key=lambda b: starts[b], default=None)
                    if beat is not None and beat != loaded_beat:
                        loaded = browser.execute_async_script(
                            "const done=arguments[arguments.length-1];setTake(arguments[0]).then(()=>done(true)).catch(e=>done(String(e)))",
                            f"/take-{beats.index(beat)}.json")
                        if loaded is not True:
                            raise RuntimeError(loaded)
                        loaded_beat = beat
                    grab(t - starts[beat] if beat is not None else -1.0, folder / f"{n:05d}.jpg", film=t)
                    if n % 300 == 0:
                        print("track", n, flush=True)
                return
            for j, b in enumerate(beats):
                loaded = browser.execute_async_script(
                    "const done=arguments[arguments.length-1];setTake(arguments[0]).then(()=>done(true)).catch(e=>done(String(e)))",
                    f"/take-{j}.json")
                if loaded is not True:
                    raise RuntimeError(loaded)
                if j == 0:
                    out.mkdir(parents=True, exist_ok=True)
                    grab(-1.0, out / "neutral.jpg")
                folder = out / f"b{b}"
                folder.mkdir(exist_ok=True)
                count = int(timing[str(b)]["seconds"] * FPS) + 1
                for i in range(count):
                    grab(i / FPS, folder / f"{i:04d}.jpg")
                print("frames", b, count, flush=True)


if __name__ == "__main__":
    main()
