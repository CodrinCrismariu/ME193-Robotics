"""Render a continuous laptop-only SONIC demo from archived digital prompts and speech."""
import argparse
from concurrent.futures import Future
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from base64 import b64decode

import imageio_ffmpeg
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
import soundfile as sf

from head_display.proprioception import state as proprioception
from head_display.listening_control import ListeningControl
from head_display.speech_activity import samples_mask
from head_display.record_simulation import (
    AUDIO_RATE, FPS, HEIGHT, PANE, VIEW_HEIGHT, WIDTH, caption, font,
    portrait_server, sample_audio, studio_lighting,
)
from head_display.token_runtime import TokenPolicy
from motion.sonic import ASSETS, FPS as CONTROL_RATE, G1Simulation, session, summarize
from motion.speech_features import Meaning

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "runs/professor-action/final-validation"
BUNDLE = ROOT / "checkpoints/professor-action/state-native"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthesize_references(policy, meaning, rng, turns, scratch, prompts=None):
    history = None
    for index, turn in enumerate(turns):
        face = read_json(turn / "face.json")
        voice = read_json(turn / "voice.json")
        capture = read_json(turn / "presentation.json")
        digest = sha256(turn / "voice.wav")
        if digest != face["source_sha256"] or digest != voice["output_sha256"]:
            raise ValueError(f"Face and voice receipts must match the archived audio in {turn}")
        motion = policy.start(rng)
        if history is not None:
            motion.resume(history)
        prompt = capture["heard"] if prompts is None else prompts[index]
        motion.condition(prompt, meaning)
        completed = Future()
        completed.set_result(None)
        pieces = []
        for part, (line, _, _) in enumerate(face["phrase_cuts"]):
            source = turn / str(part)
            dest = scratch / f"turn-{index}-part-{part}"
            dest.mkdir()
            for name in ("voice.wav", "voice.json", "voice-words.json"):
                if (source / name).is_file():
                    shutil.copyfile(source / name, dest / name)
            part_voice = read_json(dest / "voice.json")
            if sha256(dest / "voice.wav") != part_voice["output_sha256"]:
                raise ValueError(f"Archived phrase audio hash mismatch in {source}")
            pieces.append(motion.phrase(line, meaning, dest, completed, lambda: None, Event()))
        pieces[-1] = np.concatenate((pieces[-1], motion.settle()))
        history = motion.snapshot()
        yield dict(source=turn, face=face, voice=voice, prompt=prompt, pieces=pieces,
                   guided_stages=motion.onsets, plan_generated=motion.plan is not None)


def simulate(takes, bundle, model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    feedback = ort.InferenceSession(str(bundle / "state-decoder.onnx"), options, providers=["CPUExecutionProvider"])
    control = ListeningControl(bundle)
    sim = G1Simulation(model, session("model_decoder"))
    poses = [sim.data.qpos.copy()]
    outputs = []
    previous = np.zeros(64, "f4")
    velocity = np.zeros_like(previous)

    def step(goal, activity):
        nonlocal previous, velocity
        expires = 0
        for tick, speaking in enumerate(activity):
            qpos, qvel = sim.data.qpos, sim.data.qvel
            body = proprioception(qpos[7:], qvel[6:], qpos[3:7], qvel[3:6])
            candidate = control.rest
            if speaking:
                if tick >= expires:
                    proposal = goal[tick:tick + 4]
                    proposal = np.pad(proposal, ((0, 4 - len(proposal)), (0, 0)), mode="edge")
                    refs = feedback.run(["frames"], dict(body=body[None], previous=previous[None],
                                        velocity=velocity[None], proposal=proposal[None].astype("f4"),
                                        quiet=np.zeros((1,1), "f4"), available=np.array([[bool(outputs)]], "f4")))[0][0]
                    refs = np.clip(np.rint(refs*16), -16, 15).astype("f4")/16
                    expires = tick + 4
                candidate = refs[tick - expires + 4]
            else:
                expires = tick + 1
            ref = control.apply(candidate, speaking, body)
            sim.step(ref)
            velocity = ref - previous if outputs else np.zeros_like(ref)
            previous = ref
            outputs.append(ref)
            poses.append(sim.data.qpos.copy())

    for take in takes:
        take["prompt_start_tick"] = len(outputs)
        take["prompt_audio"] = sample_audio(take["source"] / "microphone.wav")
        take["reply_audio"] = sample_audio(take["source"] / "voice.wav")
        prompt_duration = len(take["prompt_audio"]) / AUDIO_RATE
        step(None, np.zeros(math.ceil((prompt_duration + .6) * CONTROL_RATE), bool))
        take["reply_start_tick"] = len(outputs)
        waveform = samples_mask(take["reply_audio"], AUDIO_RATE)
        refs = np.concatenate(take["pieces"])
        length = max(len(refs), len(waveform))
        refs = np.pad(refs, ((0, length - len(refs)), (0, 0)), mode="edge")
        step(refs, np.pad(waveform, (0, length - len(waveform))))
        take["movement_end_tick"] = len(outputs)
        step(None, np.zeros(CONTROL_RATE, bool))
        take["end_tick"] = len(outputs)
    return np.asarray(poses), np.asarray(outputs)


def render(takes, poses, model, scratch, output):
    studio_lighting(model)
    visible = mujoco.MjvOption()
    visible.sitegroup[:] = 0
    model.vis.global_.offwidth = max(PANE, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(VIEW_HEIGHT, model.vis.global_.offheight)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 156, -7, 2.23
    data = mujoco.MjData(model)
    backdrop = Image.new("RGB", (WIDTH, HEIGHT), "#152323")
    pane_label = ImageDraw.Draw(backdrop)
    pane_label.text((30, 18), "Professor face", font=font(27, True), fill="#f4f3ed")
    pane_label.text((609, 26), "RECORDED PROFESSOR VOICE", font=font(15, True), fill="#bedbd1", anchor="ra")
    pane_label.text((671, 18), "Unitree G1", font=font(27, True), fill="#f4f3ed")
    pane_label.text((1250, 26), "LOCAL SONIC  /  MUJOCO", font=font(15, True), fill="#bedbd1", anchor="ra")
    end = len(poses) - 1
    count = math.ceil(end * FPS / CONTROL_RATE)
    mix = np.zeros(count * AUDIO_RATE // FPS, "f4")
    for take in takes:
        for start, audio in ((take["prompt_start_tick"], take["prompt_audio"]),
                             (take["reply_start_tick"], take["reply_audio"])):
            offset = start * AUDIO_RATE // CONTROL_RATE
            mix[offset:offset + len(audio)] = audio
    pictures = scratch / "pictures.mp4"
    with ExitStack() as stack:
        browser = stack.enter_context(portrait_server(scratch, [take["source"] for take in takes]))
        renderer = stack.enter_context(mujoco.Renderer(model, height=VIEW_HEIGHT, width=PANE))
        writer = imageio_ffmpeg.write_frames(str(pictures), (WIDTH, HEIGHT), fps=FPS,
                    codec="libx264", quality=None, macro_block_size=2, ffmpeg_log_level="error",
                    output_params=["-crf", "20", "-preset", "veryfast", "-threads", "3"])
        writer.send(None)
        stack.callback(writer.close)
        for index, take in enumerate(takes):
            loaded = browser.execute_async_script(
                "const done=arguments[1];setTake(arguments[0]).then(()=>done(true)).catch(e=>done(String(e)))",
                f"/take-{index}.json")
            if loaded is not True:
                raise RuntimeError(loaded)
            idle_panel = None
            begin = math.ceil(take["prompt_start_tick"] * FPS / CONTROL_RATE)
            finish = math.ceil(take["end_tick"] * FPS / CONTROL_RATE)
            for frame in range(begin, finish):
                tick = frame * CONTROL_RATE // FPS
                speech = (tick - take["reply_start_tick"]) / CONTROL_RATE
                speaking = 0 <= speech < take["face"]["seconds"]
                if speaking or idle_panel is None:
                    encoded = browser.execute_script("return captureFrame(arguments[0])", speech)
                    panel = Image.open(BytesIO(b64decode(encoded))).convert("RGB")
                    if not speaking:
                        idle_panel = panel
                else:
                    panel = idle_panel
                data.qpos[:] = poses[tick]
                mujoco.mj_forward(model, data)
                camera.lookat[:] = [.4 * poses[tick, 0], .4 * poses[tick, 1], .70]
                renderer.update_scene(data, camera=camera, scene_option=visible)
                image = backdrop.copy()
                image.paste(panel, (0, 62))
                image.paste(Image.fromarray(renderer.render()), (WIDTH - PANE, 62))
                labels = ImageDraw.Draw(image)
                labels.text((WIDTH / 2, 623), f"Digital prompt  ·  {take['prompt']}",
                            font=font(17), fill="#a9c9bf", anchor="ma")
                if speech < 0:
                    elapsed = (tick - take["prompt_start_tick"]) / CONTROL_RATE
                    line = "Playing the digital prompt" if elapsed < len(take["prompt_audio"]) / AUDIO_RATE else "Demo playback pause"
                elif speaking:
                    line = next((line for line, a, b in take["face"]["phrase_cuts"] if a <= speech < b), "")
                else:
                    line = "Settling" if tick < take["movement_end_tick"] else "Listening stance"
                caption(labels, line, 651)
                writer.send(np.asarray(image))
                if frame % 100 == 0:
                    print(f"Rendered {frame + 1}/{count} frames", flush=True)
    sf.write(scratch / "mix.wav", mix, AUDIO_RATE, subtype="PCM_16")
    muxed = scratch / "demo.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", str(pictures),
                    "-i", str(scratch / "mix.wav"), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(muxed)], check=True)
    muxed.replace(output)
    return count


def build(output, bundle, seed):
    output.parent.mkdir(parents=True, exist_ok=True)
    frozen = read_json(VALIDATION / "frozen.json")
    hashes = {name: sha256(bundle / name) for name in frozen}
    turns = [VALIDATION / "board" / name for name in ("handshake", "sequence")]
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    with TemporaryDirectory(prefix="offline-demo-", dir=output.parent) as directory:
        scratch = Path(directory)
        takes = list(synthesize_references(TokenPolicy(bundle), Meaning(threads=1), np.random.default_rng(seed), turns, scratch))
        for take in takes:
            voice = take["voice"]
            if voice["phrase_backends"] != ["Piper VITS Qwen student"] * voice["parts"]:
                raise ValueError(f"Unexpected deployed voice backend in {take['source']}")
        poses, references = simulate(takes, bundle, model)
        if not np.isfinite(poses).all() or poses[:, 2].min() < .45:
            raise ValueError("The local SONIC rollout became unstable")
        rows = []
        for take in takes:
            a, b = take["prompt_start_tick"], take["end_tick"]
            row = dict(source=take["source"].name, prompt=take["prompt"],
                       spoken_text=take["voice"]["spoken_text"], voice_sha256=take["voice"]["output_sha256"],
                       prompt_sha256=sha256(take["source"] / "microphone.wav"),
                       prompt_at_s=a / CONTROL_RATE, reply_at_s=take["reply_start_tick"] / CONTROL_RATE,
                       active_motion_end_s=take["movement_end_tick"] / CONTROL_RATE,
                       end_s=b / CONTROL_RATE, plan_generated=take["plan_generated"],
                       guided_stages=take["guided_stages"], **summarize(model, poses[a:b + 1]))
            rows.append(row)
            print(json.dumps(row), flush=True)
        count = render(takes, poses, model, scratch, output)
        np.savez_compressed(output.with_suffix(".npz"), poses=poses, references=references, fps=CONTROL_RATE)
    receipt = dict(mode="fresh laptop action inference, state feedback and MuJoCo rollout",
                   audio_source="archived scripted digital prompts and deployed professor voice WAVs",
                   timing="offline playback timeline with a 0.6 s pause after each prompt and 1 s of listening after each turn",
                   board_connected=False, seed=seed, motion_bundle_sha256=hashes,
                   matches_final_validation_bundle=hashes == frozen, video_fps=FPS, video_frames=count,
                   controller_hz=CONTROL_RATE, controller_ticks=len(references), audio_rate=AUDIO_RATE, takes=rows)
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--seed", type=int, default=193)
    args = parser.parse_args()
    print(build(args.output.resolve(), args.bundle.resolve(), args.seed))
