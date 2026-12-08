from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from head_display.listening_control import ListeningControl
from head_display.token_runtime import TokenState


class ListeningControlTest(unittest.TestCase):
    def make_control(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        np.save(Path(folder.name)/"listening-rest.npy", np.zeros(64, "f4"))
        return ListeningControl(folder.name)

    def test_listening_without_audio_rejects_every_motion_proposal(self):
        control = self.make_control()
        generator = np.random.default_rng(82)
        for _ in range(120):
            np.testing.assert_array_equal(control.apply(generator.normal(size=64), False), control.rest)

    def test_resume_discards_already_generated_quiet_frames(self):
        control = self.make_control()
        control.model = Mock()
        control.model.run.return_value = [np.full((1, 4, 64), .25, "f4")]
        body = np.zeros(64,"f4")
        reply = np.full(64, .5, "f4")
        control.apply(reply, True, body)
        quiet = control.apply(reply, False, body)
        np.testing.assert_array_equal(quiet, .25)
        np.testing.assert_array_equal(control.apply(reply, True, body), reply)
        control.apply(reply, False, body)
        self.assertEqual(control.model.run.call_count, 2)
        np.testing.assert_array_equal(control.model.run.call_args.args[1]["previous"], reply[None])

    def test_quiet_anchor_and_handoff_use_onset_state_once_per_pause(self):
        control = self.make_control()
        control.model, control.anchor_model, control.handoff_model = Mock(), Mock(), Mock()
        control.uses_handoff = True
        control.anchor_model.run.return_value = [np.full((1,64), .25, "f4")]
        control.handoff_model.run.return_value = [np.array([[1.44]], "f4")]
        control.model.run.return_value = [np.full((1,4,64), .375, "f4")]
        first = np.full(64, .5, "f4")
        body = np.arange(64, dtype="f4")
        control.apply(first, True, body)
        for i in range(7):
            control.apply(first, False, body+i)
        self.assertEqual(control.anchor_model.run.call_count, 1)
        self.assertEqual(control.handoff_model.run.call_count, 1)
        self.assertEqual(control.model.run.call_count, 2)
        np.testing.assert_array_equal(control.handoff_model.run.call_args.args[1]["body"], body[None])
        self.assertAlmostEqual(float(control.model.run.call_args.args[1]["handoff"].item()), 1.44, places=6)
        control.apply(first, True, body)
        control.apply(first, False, body+7)
        self.assertEqual(control.handoff_model.run.call_count, 2)

    def test_missing_measurements_converge_without_latching_previous_pose(self):
        control = self.make_control()
        control.uses_handoff = True
        control.model = Mock()
        first = np.full(64, .875, "f4")
        control.apply(first, True)
        refs = np.stack([control.apply(first, False) for _ in range(8)])
        self.assertLessEqual(np.max(np.abs(np.diff(np.vstack((first, refs)), axis=0))), 3/16)
        np.testing.assert_array_equal(refs[-1], control.rest)
        control.model.run.assert_not_called()

    def test_unvoiced_tokens_do_not_advance_a_demonstration_or_consume_randomness(self):
        policy = Mock(context=8, vocab=256, clock=True, standing=np.zeros(64, "f4"),
                      standing_ids=np.array([8, 11]))
        initial = np.random.default_rng(17)
        state = TokenState(policy, initial)
        state.plan = np.ones((20, 48), "f4")
        state.plan_index = 3
        output = state.predict(np.zeros((6,394), "f4"), quiet_reference=True)
        self.assertEqual(output.shape, (24,64))
        np.testing.assert_array_equal(output, 0)
        np.testing.assert_array_equal(state.history[-6:], np.tile([8,11], (6,1)))
        self.assertTrue(state.valid[-6:].all())
        self.assertEqual(state.plan_index, 3)
        self.assertEqual(initial.integers(10000), np.random.default_rng(17).integers(10000))
        policy.net.run.assert_not_called()

    def test_calibrated_short_gap_retains_reference_then_reenters_speech(self):
        control = self.make_control()
        control.coast_ticks = 2
        control.reentry_ticks = 12
        first = np.full(64,.5,"f4")
        control.apply(first, True)
        np.testing.assert_array_equal(control.apply(-first,False), first)
        np.testing.assert_array_equal(control.apply(-first,False), first)
        returned = np.stack([control.apply(-first,True) for _ in range(12)])
        np.testing.assert_array_equal(returned[-1],-first)
        self.assertTrue((np.diff(returned[:,0])<=0).all())
        self.assertLess(np.abs(returned[0]-first).max(), .1)


if __name__ == "__main__":
    unittest.main()
