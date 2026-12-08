"""Measure physical tracking of a recorded G1 performance and replay its native SONIC tokens."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sonic import ASSETS, FPS, rollout, session


def kinematics(model, poses):
    data = mujoco.MjData(model)
    ids = [model.body(n).id for n in ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
                                      "left_ankle_roll_link", "right_ankle_roll_link")]
    rotations, positions = [], []
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        rotations.append(data.xmat[ids].reshape(-1, 3, 3).copy())
        positions.append(data.xpos[ids].copy())
    return np.asarray(rotations), np.asarray(positions)


def audit(folder, replay=True):
    model = mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    with np.load(Path(folder)/"trajectory.npz", allow_pickle=False) as d:
        actual = d["qpos"]
        if "reference_joints" not in d:
            raise ValueError("The take needs a whole-body co-speech reference.")
        joints, roots = d["reference_joints"], d["reference_root"]
        reference = np.c_[np.zeros((len(roots), 3)), roots, joints]
        if len(actual) != len(reference)+1 or not np.isfinite(actual).all():
            raise ValueError("Reference and physics lengths differ, or the trajectory contains nonfinite values.")
        if d["avatar_detail"].shape != (len(actual), 33):
            raise ValueError("The neck and fingers are out of sync with the body.")
        real, points = kinematics(model, actual[:-1])
        goal, _ = kinematics(model, reference)
        pitch = lambda mats: np.arcsin(np.clip(-mats[:, 0, 2, 0], -1, 1))
        metrics = {"physics_frames": len(reference),
                   "min_pelvis_m": round(float(actual[:, 2].min()), 3),
                   "pelvis_lateral_range_cm": round(float(np.ptp(actual[:, 1])*100), 2),
                   "knee_range_deg": np.rad2deg(np.ptp(actual[:, [10, 16]], axis=0)).round(1).tolist(),
                   "knee_median_deg": np.rad2deg(np.median(actual[:, [10, 16]], axis=0)).round(1).tolist(),
                   "reference_knee_median_deg": np.rad2deg(np.median(joints[:, [3, 9]], axis=0)).round(1).tolist(),
                   "chest_pitch_median_abs_error_deg": round(float(np.rad2deg(np.median(abs(pitch(real)-pitch(goal))))), 2)}
        for side, name in enumerate(("left", "right")):
            # Palm orientation relative to the simulated chest isolates arm
            # articulation from base heading errors or deliberate turns.
            target = np.swapaxes(goal[:, 0], 1, 2) @ goal[:, 1+side]
            tracked = np.swapaxes(real[:, 0], 1, 2) @ real[:, 1+side]
            err = np.rad2deg(Rotation.from_matrix(target @ np.swapaxes(tracked, 1, 2)).magnitude())
            metrics[f"{name}_palm_median_error_deg"] = round(float(np.median(err)), 1)
            metrics[f"{name}_palm_p90_error_deg"] = round(float(np.percentile(err, 90)), 1)
            if "foot_contact_30hz" in d:
                # Use the actual toe or heel collision-sphere centre while it
                # is within 4 mm of the floor and the source labels it planted.
                frames = np.minimum((np.arange(len(real))*30/FPS).astype(int), len(d["foot_contact_30hz"])-1)
                labelled = d["foot_contact_30hz"][frames]
                speeds = []
                for local, channel in (([-.05, 0., -.020], side), ([.12, 0., -.020], side+2)):
                    point = points[:, side+3] + real[:, side+3] @ np.array(local)
                    on_ground = (point[:, 2] <= .019) & (labelled[:, channel] > .5)
                    during = on_ground[1:] & on_ground[:-1]
                    speeds.extend(FPS * np.linalg.norm(np.diff(point[:, :2], axis=0)[during], axis=1))
                if speeds:
                    metrics[f"{name}_supported_foot_speed_median_cm_s"] = round(float(100*np.median(speeds)), 2)
        if replay:
            warmup = d["warmup_tokens"]
            tokens = np.concatenate([warmup, d["sonic_tokens"]])
            rebuilt = rollout(tokens, model, session("model_decoder"))[len(warmup):]
            err = float(np.max(np.abs(rebuilt-actual)))
            if err > 1e-7:
                raise AssertionError(f"SONIC native playback diverged by {err:g}.")
            metrics["token_replay_max_abs_qpos_difference"] = err
        return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("--skip-replay", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.take, not args.skip_replay), indent=2))
