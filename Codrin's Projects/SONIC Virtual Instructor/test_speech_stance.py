"""Regression check for transferring neutral and independently flexed knees."""
import unittest

import mujoco
import numpy as np

from sonic import ASSETS
from whole_body import WholeBodyRetarget


class SpeechStanceTest(unittest.TestCase):
    def test_bent_policy_rest_does_not_offset_capture(self):
        model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
        retarget = WholeBodyRetarget(model)
        for left, right in ((0, 0), (42, 0), (0, 36)):
            with self.subTest(left=left, right=right):
                pose = np.zeros((9, 55, 3))
                for side, bend in enumerate(np.deg2rad([left, right])):
                    pose[:, 1 + side, 0] = -bend / 2
                    pose[:, 4 + side, 0] = bend
                    pose[:, 7 + side, 0] = -bend / 2
                joints, _, _, _ = retarget({
                    "poses": pose,
                    "translation": np.zeros((len(pose), 3)),
                    "contact": np.ones((len(pose), 4)),
                })
                expected = np.tile([left, right], (len(pose), 1))
                np.testing.assert_allclose(np.rad2deg(joints[:, [3, 9]]), expected, atol=1)


if __name__ == "__main__":
    unittest.main()
