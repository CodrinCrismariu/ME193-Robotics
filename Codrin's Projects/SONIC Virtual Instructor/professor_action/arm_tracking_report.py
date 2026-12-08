"""Measure and render arm tracking on matching speech and Kimodo replays."""
from argparse import ArgumentParser
from pathlib import Path
import json

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from professor_action.human_cospeech import HumanCoSpeech
from professor_action.hybrid_motion import FPS
from professor_action.speech_quality import ASSETS, metrics, read_run, render


def arm_geometry(model, poses):
    data = mujoco.MjData(model)
    torso = model.body("torso_link").id
    wrists = [model.body(side + "_wrist_yaw_link").id for side in ("left", "right")]
    points, orientations = [], []
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        chest = data.xmat[torso].reshape(3, 3)
        points.append((data.xpos[wrists] - data.xpos[torso]) @ chest)
        orientations.append(chest.T @ data.xmat[wrists].reshape(2, 3, 3))
    return np.array(points), np.array(orientations)


def matched_frames(run, start, ticks):
    _, clock, poses, owners = run
    # Nearest recorded tick on the audio clock from the original controller.
    clock = clock - start
    frame = np.searchsorted(clock, ticks)
    frame = np.clip(frame, 1, len(clock)-1)
    earlier = np.abs(clock[frame-1]-ticks) < np.abs(clock[frame]-ticks)
    frame -= earlier
    first_owned = np.maximum.accumulate(np.where(owners == "speech", 0., clock))
    stable = (owners[frame] == "speech") & (clock[frame] - first_owned[frame] >= .54)
    return poses[frame], stable


def arm_numbers(model, reference, reached, common):
    expected, expected_palm = arm_geometry(model, reference)
    pos, palm = arm_geometry(model, reached)
    distance = np.linalg.norm(pos[common] - expected[common], axis=2)
    delta = palm[common] @ np.swapaxes(expected_palm[common], -1, -2)
    angle = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude().reshape(-1, 2)
    smooth = gaussian_filter1d(pos, 2., axis=0)
    speed = np.linalg.norm(np.diff(smooth, axis=0), axis=2) * FPS
    speed = speed[common[1:] & common[:-1]]
    single = ((speed[:, 0] > .15) & (speed[:, 1] < .08)) | ((speed[:, 1] > .15) & (speed[:, 0] < .08))
    joint_span = np.rad2deg(np.ptp(np.quantile(reached[common], [.05, .95], axis=0), axis=0))
    return dict(wrist_position_median_cm=(100 * np.median(distance, axis=0)).round(2).tolist(),
                palm_direction_median_deg=np.rad2deg(np.median(angle, axis=0)).round(2).tolist(),
                palm_direction_p90_deg=np.rad2deg(np.quantile(angle, .90, axis=0)).round(2).tolist(),
                shoulder_yaw_range_deg=joint_span[[24, 31]].round(2).tolist(),
                wrist_yaw_range_deg=joint_span[[28, 35]].round(2).tolist(),
                single_arm_stroke_fraction=float(single.mean()), frames=int(common.sum()))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("before", "after", "narration", "continuation", "tracks", "stance", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    before, after = read_run(args.before), read_run(args.after)
    meta, candidate = before[0], after[0]
    for key in ("wav_sha256", "selected_kimodo_sha256", "stance_sha256"):
        if meta[key] != candidate[key]:
            raise ValueError("The comparison requires the same speech, stance and Kimodo action")
    if meta["continuation"]["wav_sha256"] != candidate["continuation"]["wav_sha256"]:
        raise ValueError("The comparison requires identical continuation audio")
    if meta["speech_arm_tracking"] or not candidate["speech_arm_tracking"]:
        raise ValueError("Use the baseline first and the tracking replay second")
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot" / "scene.xml"))
    if model.nq != 36:
        raise ValueError("The comparison requires the stock 29-joint G1")
    for side in ("left", "right"):
        if model.mesh(side + "_rubber_hand").id < 0:
            raise ValueError("The rubber-hand mesh is missing")
    backend = HumanCoSpeech(args.stance, tracks=args.tracks)
    measured = {}
    scenes = (("before_bow", args.narration, 0., meta["motion_offset_s"]),
              ("continuation", args.continuation, meta["continuation"]["start_s"],
               meta["continuation"]["seconds"]))
    for name, wav, start, seconds in scenes:
        reference = backend.prepare(wav.read_bytes(), [], model.jnt_range[1:], model)
        count = min(len(reference.joints), int(seconds * FPS))
        ticks = np.arange(count) / FPS
        joints = reference.joints[:count]
        expected = np.column_stack((np.tile([0., 0., .78, 1., 0., 0., 0.], (count, 1)), joints))
        old_poses, old_ok = matched_frames(before, start, ticks)
        new_poses, new_ok = matched_frames(after, start, ticks)
        common = old_ok & new_ok
        if common.sum() < 50:
            raise ValueError("Too few matched steady speaking ticks")
        measured[name] = dict(
            before=arm_numbers(model, expected, old_poses, common),
            after=arm_numbers(model, expected, new_poses, common),
            source=arm_numbers(model, expected, expected, common),
        )
    result = dict(arm_tracking=measured, before=metrics(model, before), after=metrics(model, after),
                  voice_sha256=meta["wav_sha256"], continuation_sha256=meta["continuation"]["wav_sha256"],
                  selected_kimodo_sha256=meta["selected_kimodo_sha256"],
                  arm_style_sha256=candidate.get("speech_arm_style_sha256"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.metrics_only:
        title = "Learned arm phrasing" if result["arm_style_sha256"] else "Arm tracking with feedback"
        result["media"] = render(model, before, after, args.narration, args.continuation, args.out,
                                 titles=("Previous arm motion", title))
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(measured, indent=2))


if __name__ == "__main__":
    main()
