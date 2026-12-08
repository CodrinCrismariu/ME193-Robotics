"""Render an audio-matched, shared-camera co-speech motion comparison."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import resample_poly
import soundfile as sf

from professor_action.kimodo_cospeech import digest, read
from sonic import ASSETS


FPS = 25
RATE = 48000
PANE, VIEW = 352, 368
HEIGHT = 466
MODELS = {"standing": "Steady standing", "diffusion": "Archived full-body diffusion",
          "kimodo": "Kimodo", "semtalk": "SemTalk", "echo": "ECHO-G", "gesturelsm": "GestureLSM"}


def font(size):
    return ImageFont.truetype("DejaVuSans.ttf", size)


def load_clip(case, trace_root, audio_root, variants):
    path = audio_root / case["source"] / "voice.wav"
    if digest(path) != case["voice_sha256"]:
        raise ValueError("The review waveform differs from the simulation input")
    pcm, rate = sf.read(path, dtype="float32")
    traces = []
    for name in variants:
        with np.load(trace_root / f"{case['id']}-{name}.npz", allow_pickle=False) as trace:
            physics_ticks, voiced = trace["time"], trace["voiced"]
            poses = trace["poses"]
            if (int(trace["fps"]) != 50 or len(poses) != len(physics_ticks) + 1 or
                    abs(float(trace["audio_duration_s"]) - len(pcm)/rate) > 1e-8):
                raise ValueError("The review pose and waveform clocks do not match")
            traces.append(poses)
    if any(len(row) != len(traces[0]) for row in traces) or not all(
            np.array_equal(row[0], traces[0][0]) for row in traces):
        raise ValueError("Review variants require matching clocks and physical starts")
    samples_per_frame = RATE // FPS
    frames = (len(physics_ticks) + 1) // 2
    factor = math.gcd(rate, RATE)
    waveform = resample_poly(pcm, RATE // factor, rate // factor).astype("f4")
    return np.stack(traces), voiced, np.pad(waveform, (0, frames*samples_per_frame-len(waveform))), frames


def excerpt(poses, voiced, frames, seconds, strategy):
    if not seconds:
        return 0, frames
    count = min(frames, round(FPS * seconds))
    if strategy == "pause":
        quiet = ~voiced
        edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
        ranges = [(a, b) for a, b in zip(edges[::2], edges[1::2])
                  if a > 25 and b < len(quiet) - 25]
        a, b = max(ranges, key=lambda pair: pair[1] - pair[0])
        center = (a + b) // 4
    else:
        displacement = np.linalg.norm(poses[1:, :, :2] - poses[:1, :, :2], axis=-1).max(axis=0)
        center = int(np.argmax(displacement >= .60 * displacement.max())) // 2
    start = int(np.clip(center - count//2, 0, frames-count))
    return start, start + count


def render(args):
    variants = args.models.split(",")
    width = PANE * len(variants)
    manifest = {item["id"]: item for item in read(args.manifest)["cases"]}
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    model.vis.global_.offwidth, model.vis.global_.offheight = PANE, VIEW
    model.vis.quality.offsamples = 0
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth = 147
    camera.elevation = -10
    painter = {"heading": font(17), "small": font(15), "detail": font(16)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="cospeech-mux-", dir=args.output.parent) as scratch:
        work = Path(scratch)
        video = work / "panels.mp4"
        combine = []
        writer = imageio_ffmpeg.write_frames(str(video), (width, HEIGHT), fps=FPS, codec="libx264",
            quality=None, macro_block_size=2, output_params=["-crf", "23", "-preset", "veryfast", "-threads", "2"])
        writer.send(None)
        try:
            with mujoco.Renderer(model, height=VIEW, width=PANE) as scene:
                for index, ident in enumerate(args.cases):
                    case = manifest[ident]
                    poses, voiced, audio, frames = load_clip(case, args.traces, args.audio, variants)
                    first, stop = excerpt(poses, voiced, frames, args.excerpt_seconds,
                                          "pause" if index == 0 else "migration")
                    combine.append(audio[first*RATE//FPS:stop*RATE//FPS])
                    for frame in range(first, stop):
                        tick = 2 * frame
                        at = tick / 50
                        point = poses[:, tick, :2]
                        center = (point.min(0) + point.max(0)) / 2
                        span = float(np.linalg.norm(np.ptp(point, axis=0)))
                        camera.lookat[:] = [*center, .71]
                        camera.distance = 2.36 + span * 1.33
                        panel = Image.new("RGB", (width, HEIGHT), "#12222a")
                        draw = ImageDraw.Draw(panel)
                        title = "Co-speech motion · matched SONIC simulation · " + ident.replace("-", " ")
                        draw.text((12, 8), title, font=painter["heading"], fill="#d7e6ea")
                        draw.text((12, 32), case["prompt"], font=painter["detail"], fill="#eaf3f2")
                        for j, (name, trace) in enumerate(zip(variants, poses)):
                            x = PANE * j
                            draw.text((x + 12, 56), MODELS[name], font=painter["heading"], fill="#ade0da")
                            data.qpos[:] = trace[tick]
                            mujoco.mj_forward(model, data)
                            scene.update_scene(data, camera=camera)
                            scene.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                            scene.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                            panel.paste(Image.fromarray(scene.render()), (x, 78))
                        phase = ("Professor speaking" if voiced[tick] else "Pause in the reply") if tick < len(voiced) else "Post-reply listening"
                        draw.text((12, 449), f"{phase}   ·   {at:05.2f} s", font=painter["small"], fill="#c2e2df")
                        writer.send(np.asarray(panel))
                    print(ident, f"source {first/FPS:.2f}–{stop/FPS:.2f}s", stop-first, flush=True)
        finally:
            writer.close()
        signal = np.concatenate(combine)
        wav = work / "same-pcm.wav"
        sf.write(wav, signal, RATE, subtype="PCM_16")
        movie = work / "review.mp4"
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ffmpeg, "-v", "error", "-i", str(video), "-i", str(wav), "-map", "0:v",
                        "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                        "-movflags", "+faststart", str(movie)], check=True)
        subprocess.run([ffmpeg, "-v", "error", "-i", str(movie), "-f", "null", os.devnull], check=True)
        raw = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(movie), "-vn", "-ac", "1",
                                       "-f", "f32le", "-"])
        decoded = np.frombuffer(raw, "<f4")[:len(signal)]
        score = float(np.dot(decoded, signal) / (np.linalg.norm(signal) * np.linalg.norm(decoded)))
        if score < .995:
            raise ValueError(f"Decoded AAC differs from the matched waveform ({score:.6f})")
        movie.replace(args.output)
        print(f"{width}x{HEIGHT} {len(signal)/RATE:.2f}s decoded PCM correlation {score:.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("manifest", "traces", "audio", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--models", default="standing,diffusion,kimodo")
    parser.add_argument("--excerpt-seconds", type=float, default=0.0)
    render(parser.parse_args())
