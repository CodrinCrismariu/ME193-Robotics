import unittest
from unittest.mock import Mock

import numpy as np

from head_display.trajectory import BLOCKS, FEATURES, FRAMES, TrajectorySession
from head_display.trajectory_playback import MotionPart, TrajectoryPlayback
from head_display.tutor_tools import ToolPlan
from head_display.service import Instructor


class TrajectoryTests(unittest.TestCase):
    def test_keeps_motion_intent_through_silent_audio_and_stops_on_turn_end(self):
        schedule = TrajectoryPlayback()
        instruction = np.full(384, .05, "f4")
        first = MotionPart(np.ones((25,FEATURES),"f4"), np.r_[np.ones(20,bool),np.zeros(80,bool)],instruction,74)
        second = MotionPart(np.full((5,FEATURES),2,"f4"),np.ones(20,bool),instruction,None)
        schedule.add("a",0,first)
        schedule.add("a",100,second)
        self.assertIsNone(schedule.inputs(None,-1,0))
        begin = schedule.inputs("a",0,1)
        self.assertFalse(begin[1].any())
        prepare = schedule.inputs("a",40,41)
        np.testing.assert_array_equal(prepare[1],instruction)
        self.assertEqual(prepare[4].sum(),1)
        delayed = schedule.inputs(None,-1,42)
        self.assertFalse(delayed[2].any())
        self.assertFalse(delayed[3])
        np.testing.assert_array_equal(delayed[1],instruction)
        resumed = schedule.inputs("a",90,92)
        self.assertTrue((resumed[0]==2).any())
        schedule.add("b",0,second)
        np.testing.assert_array_equal(schedule.inputs(None,-1,93)[1],instruction)
        schedule.finish("a",94)
        ended = schedule.inputs(None,-1,94)
        self.assertTrue(ended[3])
        self.assertFalse(ended[1].any())
        self.assertFalse(schedule.inputs("b",0,96)[3])

    def test_replan_preserves_first_two_overlap_samples(self):
        class Policy:
            calls = 0
            def trajectory(self,*args,**kwargs):
                self.calls += 1
                out = np.zeros((FRAMES,34),"f4")
                out[:,0] = self.calls/10 + np.arange(FRAMES)/100
                return out
        class Encoder:
            def run(self, names, inputs):
                self.row = inputs["obs_dict"]
                return [np.zeros((1,64),"f4")]
        policy,encoder = Policy(),Encoder()
        session = TrajectorySession(policy,encoder)
        args = (np.zeros(64,"f4"),np.zeros((BLOCKS,FEATURES),"f4"),np.zeros(384,"f4"),
                np.zeros(BLOCKS,bool),False,np.zeros(BLOCKS,"f4"))
        for _ in range(5):
            self.assertEqual(session.step(*args).shape,(64,))
        expected = session.pending[5:7,0].copy()
        session.step(*args)
        np.testing.assert_array_equal(session.pending[:2,0],expected)
        self.assertEqual(encoder.row.shape,(1,1762))
        self.assertEqual(policy.calls,2)

    def test_tool_request_preserves_free_text_and_order(self):
        description = "Extend the left hand, lower it slowly, then take a half step back."
        plan = ToolPlan.parse("demo|offer your hand|"+description)
        self.assertEqual(plan.motion,description)
        self.assertEqual(plan.cue,"offer your hand")
        self.assertTrue(plan.speak)
        self.assertTrue(ToolPlan.parse("say-yaw").read_yaw)
        self.assertEqual(ToolPlan.parse("talk").motion,"")
        with self.assertRaises(ValueError):
            ToolPlan.parse("led|Hello|next")

    def test_tool_route_preserves_requested_speech_without_a_cue(self):
        app = Instructor.__new__(Instructor)
        app.publisher = Mock()
        tutor = Mock()
        tutor.tool_plan.return_value = ToolPlan.parse("move|Bow gently from the waist.")
        request,_ = app.call_tutor_tools(tutor,"Bow while explaining feedback.",{})
        self.assertEqual(request["trajectory"]["description"],"Bow gently from the waist.")
        self.assertEqual(request["trajectory"]["cue"],"")
        app.publisher.start.assert_not_called()

    def test_apparatus_prompt_cannot_become_a_motion(self):
        app = Instructor.__new__(Instructor)
        app.update = Mock()
        app.matrix = Mock()
        app.publisher = Mock()
        tutor = Mock()
        tutor.tool_plan.return_value = ToolPlan.parse("move|Raise your left hand.")
        request,result = app.call_tutor_tools(tutor,'Type "Hi" on the LED matrix.',{})
        self.assertIsNone(request)
        self.assertEqual(result["displayed"],"Hi")
        app.matrix.assert_called_once_with("Hi")
        app.publisher.start.assert_not_called()


if __name__=="__main__":
    unittest.main()
