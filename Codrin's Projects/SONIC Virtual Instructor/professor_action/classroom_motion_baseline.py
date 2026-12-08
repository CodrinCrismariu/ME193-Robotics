"""Matched offline classroom baseline for the compact generator and retained SONIC tokens."""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from functools import partial
from unittest.mock import patch

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from professor_action.hybrid_motion import CoSpeech, stabilize_support, stance_reference
from professor_action.kimodo_cospeech import physical_metrics, read, write
from reference_track import to_control_rate, track_reference
from speech_features import estimate_words
from sonic import ASSETS, FPS, ROOT, G1Simulation, session

SOURCE = ROOT / "runs/phrasing-review"
BUNDLE = ROOT / "checkpoints/professor-action/hybrid-cospeech"
OUTPUT = ROOT / "runs/professor-action/classroom-baseline/motion"


def replay_tokens(model, decoder, tape):
    sim = G1Simulation(model, decoder)
    for token in tape["warmup_tokens"]:
        sim.step(token)
    poses = [sim.data.qpos.copy()]
    for token in tape["sonic_tokens"]:
        sim.step(token)
        poses.append(sim.data.qpos.copy())
    return np.stack(poses)


def describe(model, poses, audible):
    result = physical_metrics(model, poses, audible)
    angles = np.rad2deg(poses[:, 7:])
    result["median_knee_deg"] = float(np.median(angles[:, [3, 9]]))
    result["shoulder_pitch_span_p90_deg"] = np.ptp(
        np.percentile(angles[:, [15, 22]], [5, 95], axis=0), axis=0).tolist()
    return result


def matched_case(name, model, encoder, decoder, generator):
    previous = SOURCE / "previous" / name
    matched = SOURCE / "matched" / name
    wave = (previous / "voice.wav").read_bytes()
    if wave != (matched / "voice.wav").read_bytes():
        raise ValueError(f"Mismatched recordings for {name}")
    reply = read(previous / "result.json")["reply"]
    aligned = read(matched / "result.json")
    if reply != aligned["reply"]:
        raise ValueError("Different spoken replies")
    words = [(s["start"], s["end"], s["text"]) for s in aligned["metrics"]["word_spans"]]
    track = generator.prepare(wave, words, model.jnt_range[1:], model, reply=reply)
    with np.load(previous / "trajectory.npz", allow_pickle=False) as tape:
        echo = replay_tokens(model, decoder, tape)
        cached_error = np.max(np.abs(tape["qpos"] - echo))
    n = min(len(track.joints), len(echo)-1, len(track.audible))
    if abs(n/FPS-track.seconds) > .04 or cached_error > .005:
        raise ValueError(f"Replay clock or cached provenance error ({n}, {cached_error})")
    _, compact = track_reference(track.joints[:n], track.rotations[:n], model, encoder, decoder)
    reference = np.column_stack((np.tile([0., 0., .789], (n, 1)),
        Rotation.from_matrix(track.rotations[:n]).as_quat()[:, [3, 0, 1, 2]], track.joints[:n]))
    # Metrics take a pose before the first simulation step. Duplicate frame zero for the kinematic path.
    reference = np.vstack((reference[0], reference))
    echoes = echo[:n+1]
    active = track.audible[:n]
    panels = [reference, compact, echoes]
    report = dict(reply=reply, audio_sha256=hashlib.sha256(wave).hexdigest(), ticks=n,
                  archive_max_abs_qpos_error=float(cached_error), models={})
    for label, poses in zip(("compact_reference", "compact_sonic", "echo_beat2_sonic"), panels):
        report["models"][label] = describe(model, poses, active)
    raw = generator.prepare(wave, words, model.jnt_range[1:], model=None, reply=reply)
    _, raw_tracked = track_reference(raw.joints[:n], raw.rotations[:n], model, encoder, decoder)
    report["support_ablation"] = {
        "median_knee_before_support_deg": float(np.median(np.rad2deg(raw.joints[:n, [3, 9]]))),
        "median_knee_after_support_deg": report["models"]["compact_reference"]["median_knee_deg"],
        "max_upper_body_change_rad": float(np.abs(raw.joints[:n,12:]-track.joints[:n,12:]).max()),
        "sonic_without_support": describe(model, raw_tracked, active),
    }
    return panels, previous / "voice.wav", report


def movie(model, panels, audio, destination, captions, title="Feedback control"):
    from head_display.record_simulation import studio_lighting
    width, height = 336, 340
    studio_lighting(model)
    view = mujoco.MjvOption()
    view.sitegroup[:] = 0
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    model.vis.quality.offsamples = 0
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 136, -5, 2.30
    family = "segoeui.ttf" if os.name == "nt" else "DejaVuSans.ttf"
    font = ImageFont.truetype(family, 17)
    small = ImageFont.truetype(family, 15)
    with TemporaryDirectory(dir=destination.parent) as temp:
        silent = Path(temp) / "frames.mp4"
        writer = imageio_ffmpeg.write_frames(str(silent), (len(panels)*width, height+62), fps=25,
            codec="libx264", macro_block_size=2, output_params=["-crf", "22", "-threads", "2"])
        writer.send(None)
        try:
            with mujoco.Renderer(model, height=height, width=width) as scene:
                for t in range(1, len(panels[0]), 2):
                    frame = Image.new("RGB", (len(panels)*width, height+62), "#152a31")
                    draw = ImageDraw.Draw(frame)
                    for i, (caption, poses) in enumerate(zip(captions, panels)):
                        pose = poses[t]
                        data.qpos[:] = pose
                        mujoco.mj_forward(model, data)
                        camera.lookat[:] = [.30*pose[0], .30*pose[1], .75]
                        scene.update_scene(data, camera=camera, scene_option=view)
                        frame.paste(Image.fromarray(scene.render()), (i*width, 35))
                        draw.text((i*width+10, 7), caption, font=font, fill="#f2f4ed")
                    draw.text((12, height+39), f"{title}    |    Same recorded speech    |    {(t-1)/FPS:.2f} s",
                              fill="#c6e7df", font=small)
                    writer.send(np.asarray(frame))
        finally:
            writer.close()
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        out = Path(temp)/"mux.mp4"
        subprocess.run([ff,"-v","error","-i",str(silent),"-i",str(audio),"-c:v","copy","-c:a","aac",
                        "-map","0:v","-map","1:a","-shortest","-movflags","+faststart",str(out)],check=True)
        subprocess.run([ff,"-v","error","-i",str(out),"-f","null",os.devnull],check=True)
        out.replace(destination)


def compare_native(model, generator, encoder, decoder, output, cluster):
    source = cluster/"feedback-long-echo-native.npz"
    audio = cluster/"feedback-long.wav"
    receipt = read(cluster/"feedback-long-echo-origin.json")
    wav = audio.read_bytes()
    case = next(c for c in read(ROOT/"runs/professor-action/cospeech-comparison/manifest.json")["cases"]
                if c["id"] == "feedback-long")
    if hashlib.sha256(wav).hexdigest() != receipt["voice_sha256"] or receipt["voice_sha256"] != case["voice_sha256"]:
        raise ValueError("Echo-G and compact comparison need the identical waveform")
    if hashlib.sha256(source.read_bytes()).hexdigest() != receipt["qpos_sha256"]:
        raise ValueError("Echo-G reference checksum mismatch")
    words = [(a+lo, min(b+lo,hi), word) for phrase,lo,hi in case["phrases"]
             for a,b,word in estimate_words(phrase,hi-lo) if a+lo < hi]
    compact = generator.prepare(wav, words, model.jnt_range[1:], model)
    with np.load(source) as tape:
        raw = tape["qpos"]
        joints, rotations = to_control_rate(raw[:,7:], raw[:,3:7], float(tape["fps"]))
    n = min(len(joints), len(compact.joints))
    assert abs(n/FPS-case["duration_s"]) < .04
    panels, stats = [], {}
    for name, target, attitude in (("Compact", compact.joints, compact.rotations), ("Echo-G", joints, rotations)):
        _, actual = track_reference(target[:n], attitude[:n], model, encoder, decoder)
        qpos = np.column_stack((np.tile([0.,0.,.789],(n,1)),
                               Rotation.from_matrix(attitude[:n]).as_quat()[:,[3,0,1,2]],target[:n]))
        ref = np.vstack((qpos[0],qpos))
        for kind,poses in (("reference",ref),("SONIC",actual)):
            panels.append(poses)
            stats[f"{name} {kind}"] = describe(model,poses,compact.audible[:n])
    write(output/"native-report.json",dict(audio_sha256=receipt["voice_sha256"],ticks=n,models=stats,
          scope="Continuous 50 Hz tracking with the same 55-tick approach for each reference. "
                "Kinematic display fixes root position; simulation integrates the actual root. "
                "Compact word times estimated inside recorded phrase boundaries. Echo-G used its archived aligned audio/text."))
    movie(model,panels,audio,output/"compact-vs-echo.mp4",list(stats))


def compare_anchor(model, generator, encoder, decoder, output):
    """Change only the foot solver's target stance for this isolated replay."""
    path = ROOT/"checkpoints/professor-action/semtalk-speaking-stance/stance.npy"
    neutral = stance_reference(path)
    results = dict(stance_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), cases={})
    for case in ("feedback","imu","attention","drift"):
        folder = SOURCE/"matched"/case
        take = read(folder/"result.json")
        wav = (folder/"voice.wav").read_bytes()
        words = [(s["start"],s["end"],s["text"]) for s in take["metrics"]["word_spans"]]
        with patch("professor_action.hybrid_motion.stabilize_support", partial(stabilize_support,anchor=neutral)):
            track = generator.prepare(wav,words,model.jnt_range[1:],model,reply=take["reply"])
        n = min(len(track.joints), round(FPS*track.seconds))
        _, actual = track_reference(track.joints[:n],track.rotations[:n],model,encoder,decoder)
        results["cases"][case] = dict(audio_sha256=hashlib.sha256(wav).hexdigest(),
            target_knee_deg=float(np.median(np.rad2deg(track.joints[:n,[3,9]]))),
            sonic=describe(model,actual,track.audible[:n]))
        write(output/"alternate-stance.json",results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--echo-cluster", type=Path)
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--alternate-stance", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    encoder, decoder = session("model_encoder"), session("model_decoder")
    generator = CoSpeech(BUNDLE)
    if args.alternate_stance:
        compare_anchor(model,generator,encoder,decoder,args.output)
        return
    if args.echo_cluster:
        compare_native(model,generator,encoder,decoder,args.output,args.echo_cluster)
        return
    results = dict(scope="Offline continuous-reference test without live listening gates. "
                   "Reference panel has a fixed root position; compare torso-relative arm metrics. "
                   "Echo-G + BEAT2 is an archived hybrid token stream replayed with its own original warmup.",
                   cases={})
    for name in ["feedback","imu","attention","drift"]:
        panels, audio, report = matched_case(name, model, encoder, decoder, generator)
        results["cases"][name] = report
        write(args.output/"matched-report.json",results)
        print(name, report["archive_max_abs_qpos_error"],flush=True)
        if name == "feedback" and not args.metrics_only:
            movie(model, panels, audio, args.output/"feedback-matched.mp4",
                  ["Compact model reference","Compact model through SONIC","Echo-G + BEAT2 through SONIC"])


if __name__ == "__main__":
    main()

