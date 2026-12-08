"""Replay one retained Uno narration and its Kimodo bow through one laptop SONIC simulation."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import mujoco
import numpy as np
import soundfile as sf

from head_display.speech_activity import cue_time
from professor_action.kimodo_bridge import Simulation
from sonic import ASSETS, ROOT, body_metrics


BASELINE = ROOT / "runs/professor-action/kimodo-baseline/uno-kimodo-final.json"
DEFAULT_OUTPUT = ROOT / "runs/professor-action/hybrid-review"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RetainedKimodo:
    """Supply the exact original selected candidate to the regular bridge preflight."""

    def __init__(self, folder, original):
        self.receipt = read(folder / "receipt.json")
        self.selected = original["motion"]["selected_qpos_sha256"]
        if self.receipt["id"] != original["motion_turn"] or self.receipt["status"] != "ok":
            raise ValueError("The retained Kimodo receipt does not match the recorded turn")
        entry = next(sample for sample in self.receipt["samples"] if sample["sha256"] == self.selected)
        path = folder / entry["file"]
        if digest(path) != self.selected:
            raise ValueError("The retained Kimodo candidate checksum changed")
        with np.load(path, allow_pickle=False) as track:
            self.track = (np.asarray(track["qpos"], "f8"), float(track["fps"]), self.selected)

    def generate(self, texts, seconds, start, final, *, job_id, **kwargs):
        if self.receipt["id"] != job_id:
            raise ValueError("The replay requested a different Kimodo turn")
        return [self.track], self.receipt


def wait_until(deadline):
    while True:
        delay = deadline - time.monotonic()
        if delay <= 0:
            return
        time.sleep(min(.025, delay))


def load_take(folder, turn):
    wav = folder / "voice.wav"
    voice_sha = digest(wav)
    voice = read(folder / "voice.json")
    if voice_sha != voice["output_sha256"]:
        raise ValueError("The retained waveform checksum changed")
    if voice["spoken_text"] != turn["result"]["reply"]:
        raise ValueError("The retained narration does not match the logged reply")
    timing=folder/"words.json"
    if timing.is_file():
        words=read(timing)
    else:
        from head_display.articulation import aligned_spoken_words
        words=aligned_spoken_words(wav)
    return wav, voice_sha, sf.info(wav).duration, words


def play(sim, ident, start, seconds):
    sim.audio(ident, delay=max(0., start - time.monotonic()), playing=True, seconds=seconds)
    for block in np.arange(.20, seconds, .20):
        wait_until(start + block)
        sim.audio(ident, offset=time.monotonic() - start, playing=True, seconds=seconds)
    wait_until(start + seconds)
    sim.finish(ident)


def capture(args):
    from professor_action.hybrid_motion import CoSpeech

    turns = {turn["case"]: turn for turn in read(args.baseline)["turns"]}
    turn = turns["narrated-bow"]
    original = turn["result"]
    ident = original["motion_turn"]
    cue = args.cue or original["spoken_cue"]["phrase"]
    wav, voice_sha, seconds, words = load_take(args.inputs, turn)
    cue_at = cue_time(words, cue)
    if args.cue is None and abs(cue_at - original["spoken_cue"]["seconds"]) > .02:
        raise ValueError("The retained narration does not reproduce the original spoken cue")
    spool = RetainedKimodo(args.inputs, original)
    if args.human_tracks:
        from professor_action.human_cospeech import HumanCoSpeech
        speaker=HumanCoSpeech(args.stance,tracks=args.human_tracks,arm_style=args.speech_arm_style)
    else:
        speaker=CoSpeech(args.bundle)
    sim = Simulation(spool, args.out, cospeech=speaker, speech_arm_tracking=args.speech_arm_tracking)
    continuation = None
    try:
        movement = original["raw_tools"][0]["arguments"]
        wait_until(time.monotonic() + 1.)
        plan = sim.prepare(dict(turn=ident, **movement))
        if plan["unconfirmed"]:
            raise ValueError(f"The retained Kimodo bow failed SONIC preflight: {plan['unconfirmed']}")
        offset = cue_at - plan["event_s"]
        if offset <= 0 or offset + plan["seconds"] >= seconds:
            raise ValueError("The retained narration has no room for motion both before and after the bow")
        speech = sim.prepare_speech(ident, wav.read_bytes(), words)
        if not speech["ready"]:
            raise RuntimeError("The co-speech reference was not prepared")
        if args.continuation:
            explanation = turns["explanation"]
            extra, extra_sha, extra_seconds, extra_words = load_take(args.continuation, explanation)
            extra_ident = explanation["result"]["speech_turn"]
            extra_reference = sim.prepare_speech(extra_ident, extra.read_bytes(), extra_words)
            if not extra_reference["ready"]:
                raise RuntimeError("The continuation speech reference was not prepared")
            continuation = dict(ident=extra_ident, start_s=seconds + .35, seconds=extra_seconds,
                                prompt=explanation["prompt"], reply=explanation["result"]["reply"],
                                wav_sha256=extra_sha, speech_reference=extra_reference)
        if not sim.arm(ident, start_offset=offset, speech=True):
            raise RuntimeError("The replay was not armed")
        start = time.monotonic() + .20
        play(sim, ident, start, seconds)
        end = start + seconds
        if continuation:
            if not sim.arm(extra_ident, speech=True):
                raise RuntimeError("The continuation was not armed")
            extra_start = start + continuation["start_s"]
            play(sim, extra_ident, extra_start, extra_seconds)
            end = extra_start + extra_seconds
        wait_until(end + 2.20)
        status = sim.status(ident)
    finally:
        sim.close()
    events = read(args.out / "events.json")
    audio_event = next(event for event in events if event[1:3] == ["voice", ident])
    # The first update is scheduled 200 ms ahead. The physics clock and media both use that epoch.
    report = dict(source_turn=turn["id"], motion_turn=ident, prompt=turn["prompt"], reply=original["reply"],
                  wav_sha256=voice_sha, seconds=seconds, cue=dict(phrase=cue, seconds=cue_at),
                  playback_epoch=start, first_clock_update=audio_event[0], motion_offset_s=offset,
                  kimodo_model=spool.receipt["model"], selected_kimodo_sha256=spool.selected,
                  speaking_model="SemTalk" if args.human_tracks else "Archived full-body diffusion",
                  speech_arm_tracking=args.speech_arm_tracking,
                  speech_arm_style_sha256=digest(args.speech_arm_style) if args.speech_arm_style else None,
                  bundle_sha256={file.name: digest(file) for file in sorted(args.bundle.iterdir()) if file.is_file()} if args.bundle else {},
                  stance_sha256=digest(args.stance) if args.stance else None,
                  original_cue_error_ms=original["spoken_cue"]["alignment_error_ms"], preflight=plan,
                  speech_reference=speech, status=status, continuation=continuation, elapsed_s=end - start)
    return report


def support(model, poses):
    """Measure the four floor collision spheres of each G1 foot from its executed pose."""
    data = mujoco.MjData(model)
    foot_ids = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    feet = np.stack([np.flatnonzero((model.geom_bodyid == body) & (model.geom_group == 3)) for body in foot_ids])
    radii = model.geom_size[feet, 0]
    rows = []
    for qpos in poses:
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        rows.append(data.geom_xpos[feet].copy())
    soles = np.asarray(rows)
    return soles[:, :, :, :2].mean(axis=2), (soles[:, :, :, 2] - radii).min(axis=2)


def analyze(archive, report):
    with np.load(archive, allow_pickle=False) as tape:
        clock, owners, ticks, poses = (tape[k] for k in ("clock", "owners", "ticks", "poses"))
    clock = clock - report["playback_epoch"]
    valid = (clock >= -.65) & (clock < report["elapsed_s"] + 2.)
    clock, owners, ticks, poses = (value[valid] for value in (clock, owners, ticks, poses))
    gaps = np.diff(clock)
    if len(clock) < 2 or np.any(gaps < 0) or not np.isfinite(poses).all():
        raise ValueError("The continuous SONIC recording has invalid timestamps or poses")
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    kinematics = body_metrics(model, poses)
    wrists = kinematics["local"][:, 4:6]
    foot_xy, sole = support(model, poses)
    switches = np.flatnonzero(owners[1:] != owners[:-1]) + 1
    bounds = np.r_[0, switches, len(clock)]
    segments = [dict(owner=str(owners[a]), start_s=float(clock[a]), end_s=float(clock[b-1]), frames=int(b-a))
                for a, b in zip(bounds, bounds[1:])]
    step = np.rad2deg(np.abs(np.diff(poses[:, 7:], axis=0))).max(axis=1)
    handoffs = [dict(from_owner=str(owners[i-1]), to_owner=str(owners[i]), seconds=float(clock[i]),
                     joint_step_deg=float(step[i-1]), largest_joint_step_within_100ms_deg=float(
                         step[np.abs(clock[1:] - clock[i]) <= .1].max()),
                     root_step_mm=float(1000*np.linalg.norm(poses[i, :3] - poses[i-1, :3]))) for i in switches]
    speech_before = (owners == "speech") & (clock < report["motion_offset_s"]) & (clock >= 0.)
    speech_after = (owners == "speech") & (clock >= report["motion_offset_s"]) & (clock < report["seconds"])
    listening = (clock >= report["elapsed_s"] + .8) & (clock < report["elapsed_s"] + 2.)

    def window(mask):
        if not mask.any():
            return None
        w = wrists[mask]
        centered = w - w.mean(axis=0)
        mirror = centered[:, 1] * [1, -1, 1]
        return dict(frames=int(mask.sum()), wrist_excursion_cm=(100*np.linalg.norm(w - w[0], axis=2).max(axis=0)).tolist(),
                    wrist_motion_rms_cm=(100*np.sqrt(np.mean(np.sum(centered**2, axis=2), axis=0))).tolist(),
                    mirrored_wrist_difference_rms_cm=float(100*np.sqrt(np.mean(np.sum((centered[:, 0]-mirror)**2, axis=1)))),
                    foot_xy_max_from_window_start_cm=(100*np.linalg.norm(foot_xy[mask]-foot_xy[mask][0], axis=2).max(axis=0)).tolist(),
                    feet_within_1cm_of_floor_pct=(100*np.mean(sole[mask] <= .01, axis=0)).tolist())

    actual = report["status"].get("actual") or {}
    cue_s = actual.get("event_from_playback_s")
    cue_error = 1000*(cue_s-report["cue"]["seconds"]) if cue_s is not None else None
    report["cue"].update(observed_s=cue_s, error_ms=cue_error)
    before, after, quiet = (window(mask) for mask in (speech_before, speech_after, listening))
    bow = window(ticks >= 0)
    report.update(owners=segments, handoffs=handoffs, speech_before=before, speech_after=after, bow=bow,
                  settled_listening=quiet, min_pelvis_m=float(poses[:, 2].min()), max_joint_step_deg=float(step.max()),
                  largest_physics_clock_gap_ms=float(1000*gaps.max()), repeated_clock_samples=int(np.count_nonzero(gaps == 0)))
    report["checks"] = dict(speech_before=before is not None, speech_after=after is not None,
                            listening=bool(listening.any() and np.all(np.isin(owners[listening], ("listen", "listening")))),
                            uninterrupted_bow=bool(bow and sum(s["owner"] == "kimodo" for s in segments) == 1),
                            motion_verified=bool(report["status"].get("complete") and actual and not actual["unconfirmed"]),
                            cue_within_350ms=cue_error is not None and abs(cue_error) <= 350,
                            no_fall=report["min_pelvis_m"] >= .54 and report["max_joint_step_deg"] <= 18)
    if continuation := report["continuation"]:
        extra = window((owners == "speech") & (clock >= continuation["start_s"]))
        report["continuation"]["speech"] = extra
        report["checks"]["continuation_speech"] = extra is not None
    return report


def render(args, report):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw

    from head_display.record_simulation import (AUDIO_RATE, FPS, HEIGHT, PANE, VIEW_HEIGHT, WIDTH,
                                                font, portrait_server, sample_audio, studio_lighting)
    from professor_action.silence_review import encode_and_check, load_face, portrait, trusted_caption

    with np.load(args.out / "session.npz", allow_pickle=False) as tape:
        clock, poses, owners = (tape[k] for k in ("clock", "poses", "owners"))
    clock = clock - report["playback_epoch"]
    lead = .60
    frames = int(np.ceil((lead + report.get("elapsed_s", report["seconds"]) + 2.) * FPS))
    mix = np.zeros(frames * AUDIO_RATE // FPS, dtype="f4")
    takes = [(args.inputs, dict(report, start_s=0.))]
    if continuation := report.get("continuation"):
        if not args.continuation:
            raise ValueError("Specify the retained continuation location to render this replay")
        takes.append((args.continuation, continuation))
    for folder, take in takes:
        wav = folder / "voice.wav"
        if digest(wav) != take["wav_sha256"] or read(folder / "face.json")["source_sha256"] != take["wav_sha256"]:
            raise ValueError("The retained video inputs do not match the captured replay")
        audio = sample_audio(wav)
        onset = round((lead + take["start_s"]) * AUDIO_RATE)
        mix[onset:onset+len(audio)] = audio
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    studio_lighting(model)
    model.vis.global_.offwidth = max(PANE, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(VIEW_HEIGHT, model.vis.global_.offheight)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 135, -4, 2.25
    view = mujoco.MjvOption()
    view.sitegroup[:] = 0
    base = Image.new("RGB", (WIDTH, HEIGHT), "#152323")
    labels = ImageDraw.Draw(base)
    labels.text((25, 13), "Uno Q professor", font=font(27, True), fill="#eef5ef")
    labels.text((PANE+28, 13), "Unitree G1 · SONIC simulation", font=font(27, True), fill="#eef5ef")
    with TemporaryDirectory(dir=args.out, prefix="render-") as scratch:
        staging = Path(scratch)
        with ExitStack() as stack:
            browser = stack.enter_context(portrait_server(staging, [folder for folder, _ in takes]))
            renderer = stack.enter_context(mujoco.Renderer(model, width=PANE, height=VIEW_HEIGHT))
            writer = imageio_ffmpeg.write_frames(str(staging/"pictures.mp4"), (WIDTH, HEIGHT), fps=FPS,
                         codec="libx264", quality=None, macro_block_size=2, ffmpeg_log_level="error",
                         output_params=["-crf", "20", "-preset", "veryfast", "-threads", "3"])
            writer.send(None)
            stack.callback(writer.close)
            load_face(browser, 0)
            neutral = portrait(browser, -1.)
            loaded = 0
            for i in range(frames):
                seconds = i/FPS - lead
                take_index = int(len(takes) == 2 and seconds >= takes[-1][1]["start_s"])
                if take_index != loaded:
                    load_face(browser, take_index)
                    loaded = take_index
                take = takes[take_index][1]
                voice_at = seconds - take["start_s"]
                idx = np.clip(np.searchsorted(clock, seconds, side="right") - 1, 0, len(poses)-1)
                pose = poses[idx]
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                camera.lookat[:] = [.3*pose[0], .3*pose[1], .70]
                renderer.update_scene(data, camera=camera, scene_option=view)
                image = base.copy()
                face = portrait(browser, voice_at) if 0 <= voice_at < take["seconds"] else neutral
                image.paste(face, (0, 55))
                image.paste(Image.fromarray(renderer.render()), (WIDTH-PANE, 55))
                labels = ImageDraw.Draw(image)
                owner = {"speech": "Speech gesture", "kimodo": "Kimodo bow", "listening": "Listening",
                         "listen": "Listening"}.get(owners[idx], str(owners[idx]).replace("_", " ").title())
                if abs(seconds - report["cue"]["seconds"]) <= .40:
                    owner += f'  ·  “{report["cue"]["phrase"]}”'
                labels.text((WIDTH/2, 629), owner, font=font(18, True), fill="#b9dcce", anchor="mm")
                trusted_caption(labels, take["prompt"])
                writer.send(np.asarray(image))
        return encode_and_check(staging, args.out / "hybrid.mp4", mix, frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources=parser.add_mutually_exclusive_group()
    sources.add_argument("--bundle",type=Path)
    sources.add_argument("--human-tracks",type=Path)
    parser.add_argument("--stance",type=Path)
    parser.add_argument("--speech-arm-style",type=Path)
    parser.add_argument("--speech-arm-tracking", action="store_true")
    parser.add_argument("--inputs", type=Path, default=DEFAULT_OUTPUT / "inputs")
    parser.add_argument("--continuation", type=Path, help="Retained exact feedback explanation to replay after the cue take")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--cue", help="Alternate cue verified against retained audio word timings")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metrics-only", action="store_true")
    mode.add_argument("--video-only", action="store_true")
    args = parser.parse_args()
    if not args.video_only and not (args.bundle or args.human_tracks):
        parser.error("Provide a co-speech bundle or exact human-motion references")
    if (args.speech_arm_tracking or args.speech_arm_style) and not args.human_tracks:
        parser.error("Speech arm options require --human-tracks")
    if args.human_tracks and args.stance is None:
        parser.error("--human-tracks requires --stance")
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = args.out / "hybrid.json"
    if args.video_only:
        report = read(metrics)
    else:
        report = capture(args)
        metrics.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report = analyze(args.out / "session.npz", report)
        metrics.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not args.metrics_only:
        report["media"] = render(args, report)
        metrics.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["checks"], indent=2), flush=True)
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
