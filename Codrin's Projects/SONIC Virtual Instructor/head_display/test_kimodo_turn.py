"""Regressions for native tool order and audio-timed motion validation."""
from io import BytesIO
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from head_display.kimodo_turn import Bridge, combine_cue_modifier, cue_time, preserve_spoken_cue, run, separate_spoken_step, validate_calls, visible_movement
from head_display.tutor import GeneralTutor
from head_display.tutor_tools import ORDERED_EXAMPLES, parse_ordered, routing_prompt, spoken_request


class KimodoTurnTests(unittest.TestCase):
    def test_speech_stream_cannot_turn_into_a_tool_call(self):
        tutor=GeneralTutor.__new__(GeneralTutor)
        tutor.url="http://127.0.0.1:1"
        tutor._ordered_request=Mock(return_value=(10,11,{}))
        tutor._ordered_restore=lambda request:request
        tutor._native_reply=Mock()
        stream=BytesIO(b'data: {"tokens":[123],"content":"An explanation."}\n\n'
                       b'data: {"tokens":[10],"content":""}\n\n')
        with patch("head_display.tutor.urlopen",return_value=stream):
            with GeneralTutor.ordered_stream(tutor,"Explain feedback") as (plan,fragments):
                self.assertEqual(plan.calls,())
                self.assertEqual(next(fragments),"An explanation.")
                with self.assertRaisesRegex(ValueError,"tool delimiter"):
                    next(fragments)
        tutor._native_reply.assert_not_called()

    def test_multi_call_order_and_argument_validation(self):
        plan=parse_ordered('[display(text="Hi"), mqtt_ack(topic="team/check", message="done")]')
        self.assertEqual([c.name for c in plan.calls],["display","mqtt_ack"])
        with self.assertRaisesRegex(ValueError,"after"):
            parse_ordered('[mqtt_ack(topic="team/check"), display(text="Hi")]')
        with self.assertRaisesRegex(ValueError,"literal"):
            parse_ordered('[move(description=open("proof"))]')
        for _,text in ORDERED_EXAMPLES:
            if text.startswith("["):
                self.assertTrue(parse_ordered(text).calls)

    def test_plain_move_ignores_a_tutors_unrequested_narration(self):
        plan = parse_ordered('[move(description="Wave with the right hand", cue="camera view", speak=True)]')
        bridge = Mock(segments=False)
        bridge.prepare.return_value = {"unconfirmed": []}
        bridge.wait.return_value = {"unconfirmed": []}
        app = SimpleNamespace(tutor=SimpleNamespace(ordered_plan=lambda _:plan),
                              kimodo=bridge, name="demo", broker=None, update=Mock())
        result = run(app, {"prompt": "Wave with your right hand."}, 0.)
        self.assertEqual(result["state"], "done")
        bridge.move_without_speech.assert_called_once_with(result["motion_turn"])
        self.assertNotIn("speech_turn", result)

    def test_requested_quotation_in_motion_steps_runs_after_the_move(self):
        plan=parse_ordered('[move(description="Wave then say goodbye", segments=["Wave with the right hand", "say goodbye"])]')
        self.assertEqual(separate_spoken_step(plan.calls,"Wave with your right hand. Then say, goodbye."),
                         parse_ordered('[move(description="Wave with the right hand"), speak(text="goodbye")]').calls)
        self.assertEqual(separate_spoken_step(plan.calls,"Wave with your right hand. Then say, welcome."), plan.calls)
        self.assertEqual(separate_spoken_step(plan.calls,"Wave while saying goodbye."), plan.calls)

    def test_dedicated_final_line_is_preserved_when_tutor_omits_speech_call(self):
        plan=parse_ordered('[move(description="Raise a hand", speak=True)]')
        result=separate_spoken_step(plan.calls,"Raise a hand. Then say, see you next class.")
        self.assertEqual(result,parse_ordered('[move(description="Raise a hand"), speak(text="see you next class.")]').calls)

    def test_cue_resolves_once_at_the_spoken_phrase(self):
        tags=[(0.5,0.7,"feedback"),(0.8,1.1,"control")]
        self.assertAlmostEqual(cue_time(tags,"Feedback control"),0.8)
        repeated=tags+[(1.2,1.4,"feedback"),(1.5,1.7,"control")]
        with self.assertRaisesRegex(ValueError,"exactly once"):
            cue_time(repeated,"Feedback control")
        self.assertAlmostEqual(cue_time(repeated,"Feedback control",last_match=True),1.45)

    def test_missing_requested_display_cannot_publish_completion(self):
        prompt='Write "Hi" on the LED matrix and reply on MQTT topic team/check.'
        calls=parse_ordered('[mqtt_ack(topic="team/check")]').calls
        with self.assertRaisesRegex(ValueError,"omitted"):
            validate_calls(calls,prompt,{},"test")

    def test_failed_matrix_blocks_even_a_valid_acknowledgement(self):
        prompt='Write "Hi" on the LED matrix and reply on MQTT topic team/check with message "done".'
        plan=parse_ordered('[display(text="Hi"), mqtt_ack(topic="team/check", message="done")]')
        broker=SimpleNamespace(base="ME193/q/test",client=Mock())
        app=SimpleNamespace(tutor=SimpleNamespace(ordered_plan=lambda _:plan),kimodo=None,broker=broker,
                            matrix=Mock(side_effect=IOError("matrix unavailable")),name="test",update=Mock())
        result=run(app,dict(prompt=prompt,dest="team/check",ack="done"),0.)
        self.assertEqual(result["state"],"error")
        self.assertEqual(result["raw_tools"][1]["name"],"mqtt_ack")
        broker.client.publish.assert_not_called()

    def test_kimodo_sees_only_visible_motion_and_ordered_segments(self):
        self.assertEqual(visible_movement("Dip both shoulders while explaining current"),"Dip both shoulders")
        self.assertEqual(visible_movement("Wave goodbye, explaining quantum dynamics"),"Wave goodbye")
        self.assertEqual(visible_movement("Lift your right arm and explain energy"),"Lift your right arm")
        bridge=Bridge("http://127.0.0.1:18091")
        bridge.request=Mock()
        bridge.prepare("turn",{"description":"Look left, then lift your arms"})
        body=bridge.request.call_args.args[1]
        self.assertEqual(body["segments"],["Look left","lift your arms"])

    def test_sentence_count_is_left_to_the_narration_step(self):
        prompt = "Lift your left arm while you describe stereo disparity in two short sentences."
        self.assertEqual(routing_prompt(prompt), "Lift your left arm. While you do it, describe stereo disparity.")
        self.assertEqual(spoken_request(prompt), "Describe stereo disparity in two short sentences.")
        for prompt in ("Explain disparity in two short sentences.",
                       'Display "Nod while you explain depth in two short sentences."'):
            self.assertEqual(routing_prompt(prompt), prompt)

    def test_open_ended_action_and_topic_are_routed_separately(self):
        prompt="dance while you explain quantum dynamics"
        self.assertEqual(routing_prompt(prompt), "Dance. While you do it, explain quantum dynamics.")
        self.assertEqual(spoken_request(prompt), "Explain quantum dynamics")
        question="Why do people move their hands while explaining a concept?"
        self.assertEqual(routing_prompt(question), question)

    def test_single_narration_modifier_keeps_a_single_gesture(self):
        calls=parse_ordered('[move(description="Raise a palm"), move(description="Explain energy", cue="stores energy")]').calls
        normalized=combine_cue_modifier(calls,"Raise a palm while explaining storage")
        self.assertEqual(len(normalized),1)
        self.assertEqual(normalized[0].arguments,dict(description="Raise a palm",cue="stores energy",speak=True))
        self.assertEqual(combine_cue_modifier(calls,"First raise a palm and then explain storage"),calls)
        separate=parse_ordered('[move(description="Raise a palm"), move(description="Lift a foot", cue="stores energy")]').calls
        self.assertEqual(combine_cue_modifier(separate,"Raise a palm while explaining storage"),separate)

    def test_quoted_narration_cue_is_preserved_and_narration_stays_out_of_motion(self):
        calls=parse_ordered('[move(description="Bow while explaining feedback", segments=["Bow","Return upright","Explain feedback"])]').calls
        prompt='Bow while explaining feedback. Reach the bottom when you say the words "corrects the error".'
        fixed=preserve_spoken_cue(calls,prompt)
        self.assertEqual(fixed[0].arguments["cue"],"corrects the error")
        bridge=Bridge("http://127.0.0.1:18091")
        bridge.request=Mock()
        bridge.prepare("turn",fixed[0].arguments)
        self.assertEqual(bridge.request.call_args.args[1]["segments"],["Bow","Return upright"])

    def test_welcome_does_not_arm_a_motion(self):
        bridge=Bridge("http://127.0.0.1:18091")
        bridge.request=Mock()
        self.assertTrue(bridge.start(None,turn="welcome").is_set())
        bridge.request.assert_not_called()

    def test_a_stationary_explanation_drops_the_redundant_hold_position_call(self):
        prompt="What does a gyroscope measure? Give one sentence and keep the robot still."
        raw=parse_ordered('[move(description="Hold position without moving", cue="gyroscope reading", speak=True)]')
        app=SimpleNamespace(tutor=SimpleNamespace(ordered_plan=lambda _:raw,
                            fragments=lambda *args,**kwargs:iter(["A gyroscope measures angular velocity."])),
                            kimodo=SimpleNamespace(segments=True),broker=None,name="test",update=Mock())
        with patch.dict("head_display.kimodo_turn.os.environ",{"INSTRUCTOR_STREAM_TUTOR":"0"}):
            with patch("head_display.kimodo_turn.segmented_speech",
                       return_value=(True,1,"A gyroscope measures angular velocity.")) as speech:
                result=run(app,dict(prompt=prompt,voice="professor",id="testing"),0.)
        self.assertEqual(result["state"],"done")
        self.assertEqual(result["tools"],[])
        self.assertTrue(speech.call_args.args[5])


if __name__=="__main__":
    unittest.main()
