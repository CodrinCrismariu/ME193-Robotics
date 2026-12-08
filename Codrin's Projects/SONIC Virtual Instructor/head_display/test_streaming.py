"""Regressions for an interrupted reply, ordered references, and exact recorded audio."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

from head_display.phrases import cached_layout, slice_take, speakable, voice_groups
from head_display.playback_cancel import cancel_owned
from head_display.streaming import Turn
from head_display.tutor import GeneralTutor, general_question
from language.course_intent import CourseIntent


class StreamingTests(unittest.TestCase):
    def test_speech_boundaries(self):
        text="Dr. Green read 3.14 volts. The robot turned left because the encoder reported an angle."
        self.assertEqual(list(speakable(iter(text))),[text.split(" The")[0], "The"+text.split(" The")[1]])
        text=" ".join(["a word"]*40)+"."
        phrases=list(speakable(iter(text)))
        self.assertGreater(len(phrases),1)
        self.assertEqual(" ".join(phrases),text)
        self.assertEqual(list(speakable(["Electrons leave dots. This gets cut"],lambda:True)),["Electrons leave dots."])
        self.assertEqual(list(speakable(iter("One. Two. Three."),sentence_limit=2)),["One.","Two."])
        self.assertEqual(list(voice_groups(["Sure!","Electrons leave dots."],True)),["Electrons leave dots."])
        self.assertEqual(list(speakable(iter("Two views can recover distance. The disparity shows the shift."),
                                        sentence_chunks=True)),
                         ["Two views can recover distance.","The disparity shows the shift."])

    def test_incremental_speech_keeps_short_conjunction_tails(self):
        text = "This is the first point. It estimates the distance to the object and the wall."
        phrases = speakable(iter(text), incremental_clauses=True, keep_short_tails=True)
        self.assertEqual(list(phrases), ["This is the first point.",
                                        "It estimates the distance to the object and the wall."])

    def test_long_phrase_is_available_while_tutor_is_still_generating(self):
        def fragments():
            yield "Here's a useful example. It estimates the distance to a moving object from the two viewpoints "
            self.fail("Waited for another token after a usable long phrase")

        phrases = speakable(fragments(), incremental_clauses=True, early_adjuncts=True)
        self.assertEqual(next(phrases), "Here's a useful example.")
        self.assertEqual(next(phrases), "It estimates the distance to a moving object")

    def test_sentence_continuations_keep_the_fast_opening(self):
        def fragments():
            yield "A feedback loop lets the robot adjust its "
            pending.append(True)
            yield "motion so it stays accurate and responds to changes. Dr. Green measured 3.14 volts. Then it stopped."

        pending = []
        phrases = speakable(fragments(), incremental_clauses=True, wait_for_sentence=lambda:True,
                            sentence_limit=2)
        self.assertEqual(next(phrases), "A feedback loop lets the robot adjust")
        self.assertFalse(pending)
        self.assertEqual(list(phrases), ["its motion so it stays accurate and responds to changes.",
                                         "Dr. Green measured 3.14 volts."])

    def test_sentence_continuations_bound_long_unpunctuated_text(self):
        long_clause = " ".join(["joint"] * 35)

        def fragments():
            yield "Here is the example. " + long_clause + " "
            pending.append(True)
            yield "positions."

        pending = []
        phrases = speakable(fragments(), wait_for_sentence=lambda:True)
        self.assertEqual(next(phrases), "Here is the example.")
        prefix = next(phrases)
        self.assertFalse(pending)
        self.assertEqual(" ".join([prefix, *phrases]), long_clause + " positions.")

    def test_sentence_continuations_can_release_a_clause_at_the_deadline(self):
        waiting = [True]

        def fragments():
            yield "Here is the example. It measures the distance to a moving object from both camera views "
            waiting[0] = False
            yield "to calculate "
            self.fail("Waited past the deadline for a later token")

        phrases = speakable(fragments(), incremental_clauses=True, early_adjuncts=True,
                            wait_for_sentence=lambda:waiting[0])
        self.assertEqual(next(phrases), "Here is the example.")
        self.assertEqual(next(phrases), "It measures the distance to a moving object")
        self.assertFalse(waiting[0])

    def test_reservations(self):
        with TemporaryDirectory() as d, patch("head_display.streaming.time.monotonic",return_value=10) as clock:
            class Recorder:
                def __init__(self):self.indices=[]
                def start(self,z,start,offset,cancel,turn=None):
                    self.indices.append(offset)
                    return None
            pub=Recorder()
            t=Turn("x",d,0,pub)
            z=np.zeros((50,64),"f4")
            for i in range(2):
                t.add(i,"one word",{"seconds":1},z)
            self.assertFalse(t.play(1,"one")["play"])
            self.assertTrue(t.play(0,"one")["play"])
            self.assertTrue(t.play(0,"one")["play"])
            self.assertFalse(t.play(0,"two")["play"])
            self.assertFalse(t.end(0,"one"))
            clock.return_value=11.2
            self.assertTrue(t.end(0,"one"))
            self.assertTrue(t.play(1,"one")["play"])
            self.assertFalse(t.end(None,"one"))
            clock.return_value=12.5
            self.assertTrue(t.end(1,"one"))
            self.assertEqual(pub.indices,[0,50])

    def test_only_playback_owner_can_interrupt_an_active_reply(self):
        with TemporaryDirectory() as root, ThreadPoolExecutor(max_workers=1) as pool:
            turn=Turn("active",root,0,None)
            turn.add(0,"one word",{"seconds":1},np.zeros((50,64),"f4"))
            app=SimpleNamespace(lock=Lock(),stream=turn)
            owner={"turn":"active","player":"owner"}
            self.assertFalse(cancel_owned(app,owner))
            self.assertTrue(turn.play(0,"owner")["play"])
            self.assertFalse(cancel_owned(app,{"turn":"previous","player":"owner"}))
            self.assertFalse(cancel_owned(app,{"turn":"active","player":"other"}))
            turn.complete=True
            turn.ended=0
            self.assertFalse(cancel_owned(app,owner))
            turn.ended=-1
            playing=pool.submit(turn.wait_end)
            try:
                self.assertTrue(cancel_owned(app,owner))
                self.assertFalse(playing.result(timeout=1))
                self.assertTrue(turn.user_interrupted)
                self.assertFalse(turn.play(0,"owner")["play"])
                self.assertFalse(turn.end(0,"owner"))
                self.assertFalse(cancel_owned(app,owner))
            finally:
                with turn.cv:
                    turn.cancel.set()
                    turn.cv.notify_all()

    def test_audio_slices(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            data=np.arange(8000,dtype="<i2")
            with wave.open(str(root/"voice.wav"),"wb") as f:
                f.setparams((1,2,8000,0,"NONE","not compressed"))
                f.writeframes(data.tobytes())
            (root/"voice.json").write_text(json.dumps({"spoken_text":"First. Second.","output_sha256":"base"}))
            (root/"face.json").write_text(json.dumps(dict(seconds=1,fps=25,weights=[[0.]*9]*26,word_starts={"1":.45})))
            result=[]
            for i,(text,cut) in enumerate(cached_layout(root,"First. Second.")):
                folder=root/str(i)
                slice_take(root,folder,text,cut)
                with wave.open(str(folder/"voice.wav")) as f:
                    result.append(f.readframes(f.getnframes()))
            self.assertEqual(b"".join(result),data.tobytes())

    def test_vits_delivers_enough_opening_pcm_before_the_tail(self):
        from types import SimpleNamespace
        from head_display.vits_voice import DistilledVits

        latent = np.arange(120, dtype="f4")[None,None,:]
        model = DistilledVits.__new__(DistilledVits)
        model.rate = 22050
        model.stream = dict(hop_length=256, first_frames=28, context_frames=20)
        model.engine = SimpleNamespace(
            config=SimpleNamespace(noise_scale=0, length_scale=1, noise_w_scale=0),
            phonemize=lambda text: [text],
            phonemes_to_ids=lambda text: [1],
            session=SimpleNamespace(run=lambda *args: [latent]),
        )
        model.vocoder = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="latent")],
            run=lambda _, inputs: [np.repeat((inputs["latent"]+12)/256, 256)],
        )

        callbacks = []
        baseline, _ = model.synthesize("Ready.", trim_start=True)
        result, rate = model.synthesize("Ready.", lambda _, pcm: callbacks.append(pcm),
                                       trim_start=True, first_pcm_seconds=.52)
        self.assertEqual(len(callbacks), 2)
        self.assertGreaterEqual(len(callbacks[0])//2, round(.52*rate))
        np.testing.assert_array_equal(result, baseline)
        self.assertEqual(b"".join(callbacks), result.tobytes())

    def test_per_phrase_deadlines(self):
        with TemporaryDirectory() as root:
            t=Turn("test",root,0,None)
            t.parts=[dict(text="word "*10,seconds=5),dict(text="word "*10,seconds=5)]
            t.audio_seconds={0:5,1:5}
            t.speech_cost=[.46]
            t.body_cost=[.55]
            t.text_done=t.buffered=True
            t.phrase_words=[10,10,10,10,10]
            t.check_buffer()
            self.assertFalse(t.buffered)
            t.buffered=True
            t.phrase_words=[10,10,50]
            t.check_buffer()
            self.assertTrue(t.buffered)

    def test_first_phrase_can_start_while_next_body_is_finishing(self):
        with TemporaryDirectory() as root, patch("head_display.streaming.time.monotonic",return_value=20):
            t=Turn("test",root,0,None)
            t.parts=[dict(text="word "*7,seconds=2.8)]
            t.audio_seconds={0:2.8,1:3.6}
            t.phrase_words=[7,9]
            t.speech_cost=[.58]
            t.body_cost=[.7]
            t.body_starts={1:18.6}
            t.text_done=t.buffered=True
            t.check_buffer()
            self.assertFalse(t.buffered)

    def test_display_media_is_visible_before_motion_becomes_playable(self):
        with TemporaryDirectory() as root:
            turn = Turn("test", root, 0, None)
            turn.display_assets.add(0)
            self.assertEqual(turn.state()["display_prepared"], [0])
            self.assertEqual(turn.state()["ready"], 0)
            self.assertFalse(turn.play(0, "display")["play"])

            tokens = np.zeros((50,64), dtype="f4")
            turn.add(0, "A complete phrase.", {"seconds":1., "display_voice":True}, tokens)
            self.assertNotIn("display_prepared", turn.state())
            self.assertEqual(turn.state()["display_clips"], [0])
            self.assertEqual(turn.state()["ready"], 1)

    def test_responsive_budget_waits_for_the_published_phrase(self):
        with TemporaryDirectory() as root:
            t = Turn("test", root, 0, None)
            t.buffered = True
            t.add(0, "", {"seconds": .48}, np.zeros((24,64), "f4"))
            self.assertEqual(t.state()["responsive_budget"], 1.)
            t.add(1, "The opening phrase.", {"seconds": .88}, np.zeros((44,64), "f4"))
            self.assertEqual(t.state()["responsive_budget"], .5)
            self.assertTrue(t.state()["buffered"])

    def test_settling_after_audio_is_published_exactly_once(self):
        from unittest.mock import Mock
        for already_playing in (False,True):
            with self.subTest(already_playing=already_playing), TemporaryDirectory() as d:
                folder=Path(d)
                (folder/"0").mkdir()
                pub=Mock()
                turn=Turn("test",folder,0,pub)
                speech=np.zeros((50,64),dtype="f4")
                tail=np.ones((16,64),dtype="f4")
                turn.add(0,"Ready.",dict(seconds=1),speech)
                if already_playing:turn.play(0,"screen")
                turn.attach_settling(tail)
                if not already_playing:turn.play(0,"screen")
                calls=pub.start.call_args_list
                self.assertEqual([call.args[2] for call in calls],[0,50] if already_playing else [0])
                np.testing.assert_array_equal(np.concatenate([call.args[0] for call in calls]),np.vstack((speech,tail)))
                self.assertEqual(turn.parts[0]["seconds"],1)

    def test_clause_is_available_before_sentence_finishes(self):
        clause="When light from the two cameras reaches the sensor,"
        def fragments():
            yield clause+" the"
            self.fail("Consumed another token before releasing a stable clause")
        self.assertEqual(next(speakable(fragments())),clause)

    def test_one_action_can_outlast_several_phrases(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        import soundfile as sf
        from head_display.streaming import prepare
        class Motion:
            calls=0
            def action(self,caption,rng):
                self.calls+=1
                return np.repeat(np.arange(200,dtype="f4")[:,None],64,axis=1)
            def speech(self,text,wav,rng):
                return np.zeros((25,64),dtype="f4")
        def fake_audio(home,text,folder,voice,progressive=False,fresh=False,opening=False):
            sf.write(folder/"voice.wav",np.zeros(8000),16000)
            meta=dict(spoken_text=text,seconds=.5,synthetic=True,backend="Piper VITS")
            (folder/"voice.json").write_text(json.dumps(meta))
            return meta
        with TemporaryDirectory() as d, ThreadPoolExecutor(1) as pool:
            home=Path(d)
            folder=home/"turn"
            folder.mkdir()
            t=Turn("turn",folder,0,None)
            app=SimpleNamespace(root=home,motion=Motion(),voice_worker=pool,models=pool,update=lambda status:None)
            with patch("head_display.streaming.make_voice",side_effect=fake_audio), patch(
                "head_display.streaming.timeline",return_value={"fps":25,"seconds":.5,"weights":[[0.]*9]*14}):
                prepare(app,t,{"reply":"One. Two. Three.","motion":"bow forward"},"piper")
            self.assertEqual(app.motion.calls,1)
            self.assertEqual([len(p["tokens"]) for p in t.parts],[25,25,150])
            np.testing.assert_array_equal(t.full[:,0],np.arange(200))

    def test_tutor_routing(self):
        c=CourseIntent()
        self.assertTrue(general_question("Hey can you explain quantum mechanics?",c))
        self.assertFalse(general_question("How do stereo cameras estimate distance?",c))
        self.assertFalse(general_question("Read your yaw.",c))
        with TemporaryDirectory() as d:
            t=GeneralTutor(d)
            self.assertIsNotNone(t.reviewed("Hey, can you explain quantum mechanics?"))
            self.assertIsNone(t.reviewed("Explain quantum computing algorithms."))
            t.remember("What is gravity?","Gravity attracts masses.")
            self.assertEqual(t.recall("What is gravity?"),"Gravity attracts masses.")
            self.assertIsNone(t.recall("Can you explain that in more detail?"))


if __name__=="__main__":
    unittest.main()

