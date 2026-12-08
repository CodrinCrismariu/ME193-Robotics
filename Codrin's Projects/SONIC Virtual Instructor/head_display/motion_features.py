"""Kinematic motion frames for action diffusion v2 ("motion" target).

A frame is the pelvis orientation relative to the first frame's heading (6 numbers: the first two columns of the
rotation matrix) plus the 29 G1 joint angles. Root position is left out because `kimodo_bridge.assemble` only uses
joint angles and root orientation, and it re-aims the heading at the robot's current pose anyway.

The live bridge tracks these frames with SONIC once. Generating SONIC tokens instead meant two controller passes
(token rollout, then tracking that rollout), which damped fast repeats: 3/10 accepted waves survived vs 9/10 here.
"""
import numpy as np
from scipy.spatial.transform import Rotation

RATE = 25  # frames per second
FRAMES = 100  # 4 s
CHANNELS = 35
STAND_HEIGHT = .789


def to_features(qpos):
    """qpos [T, 36] (root xyz, quaternion wxyz, 29 joints) -> [T, 35]."""
    rot = Rotation.from_quat(qpos[:, [4, 5, 6, 3]]).as_matrix()
    yaw = np.arctan2(rot[0, 1, 0], rot[0, 0, 0])
    rot = Rotation.from_euler("z", -yaw).as_matrix() @ rot
    six = rot[:, :, :2].transpose(0, 2, 1).reshape(len(qpos), 6)
    return np.concatenate([six, qpos[:, 7:]], 1)


def to_qpos(features):
    """[T, 35] -> qpos [T, 36] with a fixed standing root position (unused by the tracker)."""
    a, b = features[:, 0:3], features[:, 3:6]
    x = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-6)
    b = b - (x * b).sum(1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=1, keepdims=True).clip(1e-6)
    rot = np.stack([x, y, np.cross(x, y)], -1)
    quat = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
    root = np.tile([0., 0., STAND_HEIGHT], (len(features), 1))
    return np.concatenate([root, quat, features[:, 6:]], 1)
