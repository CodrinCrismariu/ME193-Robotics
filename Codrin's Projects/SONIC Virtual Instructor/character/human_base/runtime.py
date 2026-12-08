"""Render the current instructor take on the edited Blender Studio Vincent character."""
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from character.human_base.film_vincent import CREDIT, blender_bin


ROOT = Path(__file__).resolve().parents[2]
CHARACTERS = {
    "Vincent / clay professor": "vincent",
    "Realistic": "realistic",
    "Animated": "animated",
    "Generic": "generic",
}
QUALITIES = {
    # Every frame is rendered. The lighter setting reduces sampling and image size.
    "quick": (15, 320, 352, 3),
    "full": (25, 640, 704, 16),
}
WEIGHTS = ("facial-readout.npz", "portrait-acoustic-face.npz",
           "portrait-phoneme-shapes.npz", "portrait-cmudict.dict.gz")


def installation():
    override = os.environ.get("INSTRUCTOR_VINCENT_SCENE")
    candidates = ([Path(override).expanduser()] if override else [
        ROOT / "assets/likeness/private/human-base/vincent/Vincent-professor-neutral.blend",
        ROOT / "runs/phrasing-review/human-base/Vincent-professor-neutral.blend",
    ])
    scene = next((p.resolve() for p in candidates if p.is_file()), None)
    if scene is None:
        raise FileNotFoundError("Set INSTRUCTOR_VINCENT_SCENE to the edited Vincent neutral .blend.")
    missing = [name for name in WEIGHTS if not (ROOT / "checkpoints" / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing Vincent speech checkpoints: " + ", ".join(missing))
    if find_spec("soundfile") is None:
        raise FileNotFoundError("Install the project's soundfile dependency to render Vincent speech.")
    if os.name == "nt":
        executable = blender_bin(None)
    else:
        executable = shutil.which(os.environ.get("BLENDER_EXE") or "blender")
        if not executable:
            raise FileNotFoundError("Set BLENDER_EXE to an executable local Blender installation.")
    return scene, Path(executable)


def installed():
    try:
        installation()
    except FileNotFoundError:
        return False
    return True


def selected_character(requested=None):
    choice = (requested or os.environ.get("INSTRUCTOR_AVATAR") or "auto").lower()
    if choice == "vincent" and requested is not None:
        installation()
        return choice
    if choice in ("auto", "vincent"):
        if installed():
            return "vincent"
        choice = "auto"
    from character.avatar import selected_style
    return selected_style(choice)


def _run(command, stage):
    result = subprocess.run([str(v) for v in command], cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{stage} failed (exit {result.returncode}).\n{result.stdout[-3600:]}")


def render_character(plan, poses, directory, voice, include_audio, quality, word_spans, progress):
    """Bake and photograph this exact trajectory and narration, keeping an editable scene."""
    from character.human_base.prepare_take import prepare
    from motion.sonic import FPS

    scene, blender = installation()
    fps, width, height, samples = QUALITIES[quality]
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".vincent-", dir=directory) as temp:
        work = Path(temp)
        take = work / "input" / (directory.name or "take")
        take.mkdir(parents=True)
        archive = directory / "trajectory.npz"
        control_rate = float(FPS)
        if archive.is_file():
            with np.load(archive, allow_pickle=False) as z:
                if not np.array_equal(z["qpos"], poses):
                    raise ValueError("The supplied poses differ from this take's trajectory.npz.")
                control_rate = float(z["fps"])
            shutil.copyfile(archive, take / archive.name)
        else:
            np.savez_compressed(take / "trajectory.npz", qpos=poses, fps=FPS)

        # Supply this run's transcript and spans before demo.py writes its final result.
        (take / "reply.txt").write_text(plan["reply"], encoding="utf-8")
        spans = [] if word_spans is None else word_spans
        (take / "result.json").write_text(json.dumps({**plan, "metrics": {"word_spans": spans}}),
                                          encoding="utf-8")
        audio_digest = None
        if voice is not None:
            voice = Path(voice)
            shutil.copyfile(voice, take / "voice.wav")
            audio_digest = hashlib.sha256(voice.read_bytes()).hexdigest()
            metadata = voice.with_name("voice.json")
            if metadata.is_file():
                info = json.loads(metadata.read_text(encoding="utf-8"))
                if info.get("output_sha256") == audio_digest:
                    shutil.copyfile(metadata, take / "voice.json")
        if progress:
            progress("Fitting Vincent to this G1 trajectory and speech")
        controls = work / "controls.npz"
        prepare(take, controls, fps=fps)
        blend = work / "Vincent.blend"
        animator = ROOT / "character/human_base/animate_vincent.py"
        animator_digest = hashlib.sha256(animator.read_bytes()).hexdigest()
        scene_digest = hashlib.sha256(scene.read_bytes()).hexdigest()
        _run([blender, "-b", "--disable-autoexec", "-t", "2", scene, "--python-exit-code", "1",
              "-P", animator, "--", take, controls, blend],
             "Vincent native animation")
        performance = blend.with_suffix(".performance.json")
        report = json.loads(performance.read_text(encoding="utf-8"))
        if progress:
            progress(f"Rendering {report['frames']} Vincent frames in Blender Cycles")
        film = work / "vincent.mp4"
        command = [sys.executable, ROOT / "character/human_base/film_vincent.py", blend, film,
                   "--camera", "Full character", "--quality", quality, "--size", width, height,
                   "--stride", 1, "--samples", samples, "--threads", 2, "--blender", blender]
        if not include_audio or voice is None:
            command.append("--mute")
        _run(command, "Vincent Cycles render")
        report.update(prompt=plan["prompt"], reply=plan["reply"], voice_sha256=audio_digest, character_credit=CREDIT,
                      neutral_scene_sha256=scene_digest, animator_sha256=animator_digest,
                      qpos_sha256=hashlib.sha256(np.ascontiguousarray(poses).tobytes()).hexdigest())
        if report.get("speaker_mouth"):
            from character.human_base.mouth_profile import PROFILE
            report["mouth_profile_sha256"] = hashlib.sha256(PROFILE.read_bytes()).hexdigest()
        performance.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for path in (film, blend, performance):
            path.replace(directory / path.name)
        return {"native_scene": blend.name, "character_video": film.name, "character_credit": CREDIT,
                "native_performance": performance.name, "render_quality": quality,
                "character_camera": "Full character", "character_frame_size": [width, height],
                "video_frames": int(report["frames"]), "video_fps": fps, "control_hz": control_rate,
                "voice_sha256": audio_digest}
