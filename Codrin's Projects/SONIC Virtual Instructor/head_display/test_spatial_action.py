"""Regressions for the playback boundary and malformed contact plans."""
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import Mock

import numpy as np

from head_display.spatial_action import SpatialAction
from motion.sonic_reference import JOINT_ORDER, ReferenceStream


class EchoEncoder:
    def run(self, outputs, feeds):
        return [feeds["obs_dict"].copy()]


class SpatialActionTest(unittest.TestCase):
    def setUp(self):
        self.plan = {"mode": "reach", "contacts": [{"hand": "left"}]}
        self.q = np.zeros(29)
        self.nominal = np.arange(64, dtype=np.float32)
        self.rotation = np.eye(3)

    def test_thinking_and_silent_reply_leave_generated_speech_motion_active(self):
        model = Mock()
        for cue in (None, 3.0):
            overlay = SpatialAction(model, EchoEncoder(), self.plan, cue)
            for t in (-.02, 0., 2.98):
                self.assertIs(overlay.step(t, self.nominal, self.q, self.q, self.rotation), self.nominal)
        model.body.solve.assert_not_called()

    def test_impossible_or_malformed_cached_plan_releases_nominal_stream(self):
        for background in (False, True):
            model = Mock()
            model.body.solve.side_effect = ValueError("Invalid spatial offset")
            overlay = SpatialAction(model, EchoEncoder(), self.plan, 1.)
            with ThreadPoolExecutor(max_workers=1) as pool:
                overlay.prepare(self.q, pool if background else None)
            self.assertIs(overlay.step(1., self.nominal, self.q, self.q, self.rotation), self.nominal)
            self.assertFalse(overlay.report["selected"])
            self.assertEqual(overlay.report["rejected"], "Invalid spatial offset")
            self.assertIs(overlay.step(2., self.nominal, self.q, self.q, self.rotation), self.nominal)
            model.body.solve.assert_called_once()

    def test_contact_feedback_changes_only_future_joint_positions_for_that_tick(self):
        joints = np.linspace(self.q, np.arange(29) / 100., 51)
        stream = ReferenceStream(joints, self.rotation, EchoEncoder())
        baseline = stream.token(4, self.rotation)
        bias = np.arange(29) / 70.
        corrected = stream.token(4, self.rotation, bias)
        diff = corrected - baseline
        np.testing.assert_allclose(diff[4:294].reshape(10, 29),
                                   np.tile(bias[JOINT_ORDER], (10, 1)), atol=1e-7)
        np.testing.assert_array_equal(diff[294:], 0.)
        np.testing.assert_array_equal(stream.token(4, self.rotation), baseline)


if __name__ == "__main__":
    unittest.main()
