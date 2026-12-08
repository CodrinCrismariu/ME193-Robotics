"""PCM activity, Web Audio schedule reconciliation, and resumed playback."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from head_display.speech_activity import PlaybackActivity, PlaybackWindow, samples_mask, wav_mask
from head_display.streaming import Turn


class SpeechActivityTests(unittest.TestCase):
    def write_wav(self, path, pcm, rate=16000):
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm.astype("<i2").tobytes())

    def test_hysteresis_keeps_syllables_and_drops_long_pauses(self):
        # A low-energy frame extends an active word but cannot start one.
        pcm = np.repeat([0, 220, 0, 700, 220] + [0]*12 + [900, 0], 320)
        expected = np.zeros(19, dtype=bool)
        expected[2:11] = True
        expected[16:] = True
        np.testing.assert_array_equal(samples_mask(pcm.astype("<i2"), 16000), expected)
        self.assertEqual(len(samples_mask(np.zeros(551,"f4"), 22050)), 2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"clip.wav"
            self.write_wav(path, pcm)
            np.testing.assert_array_equal(wav_mask(path), expected)

    def test_schedule_and_silence_use_independent_windows(self):
        activity = PlaybackActivity()
        active=np.ones(10, dtype=bool)
        activity.update("t", 0, PlaybackWindow(active, 1.0, .2))
        activity.update("t", 10, PlaybackWindow(active, 1.4, .2))
        self.assertFalse(activity.speaking(.99))
        self.assertTrue(activity.speaking(1.04))
        self.assertFalse(activity.speaking(1.20))
        self.assertFalse(activity.speaking(1.35))
        self.assertTrue(activity.speaking(1.40))
        activity.clear("t")
        self.assertFalse(activity.speaking(1.41))

    def test_display_must_renew_an_advancing_clock(self):
        from head_display.speech_activity import browser_window
        spoken = np.ones(200,bool)
        a = PlaybackActivity()
        update = {"playing":True,"clockHeartbeat":True,"offset":1.0}
        a.update("t",1,browser_window(spoken,4,update,10.))
        self.assertTrue(a.speaking(10.3))
        self.assertFalse(a.speaking(10.4))
        a.update("t",1,browser_window(spoken,4,dict(update,offset=1.64),10.65))
        self.assertTrue(a.speaking(10.72))

    def test_browser_confirmation_pause_and_resume_do_not_rebook_motion(self):
        with TemporaryDirectory() as tmp, patch("head_display.streaming.time.monotonic", return_value=10) as wall:
            folder=Path(tmp)
            pub=Mock()
            pub.speech_playback=True
            t=Turn("speech",folder,0,pub)
            self.write_wav(folder/"0/voice.wav", np.r_[np.zeros(8000),np.full(8000,1500)])
            t.add(0,"A real phrase",{"seconds":1.},np.zeros((52,64),"f4"))
            self.assertTrue(t.play(0,"screen",confirm_activity=True)["activity"])
            self.assertEqual(pub.start.call_args.kwargs["speech_activity"], ())
            self.assertFalse(t.playback(0,"wrong screen",{"revision":1,"playing":True}))
            self.assertTrue(t.playback(0,"screen",{"revision":1,"playing":True,"delay":.1,"rtt":.04}))
            clause=pub.set_playback.call_args.args[2]
            self.assertFalse(clause.speaking(10.2))
            self.assertTrue(clause.speaking(10.68))
            self.assertTrue(t.playback(0,"screen",{"revision":2,"playing":False}))
            self.assertIsNone(pub.set_playback.call_args.args[2])
            self.assertFalse(t.playback(0,"screen",{"revision":1,"playing":True}))
            wall.return_value=13.
            self.assertTrue(t.playback(0,"screen",{"revision":3,"playing":True,"offset":.6}))
            resumed=pub.set_playback.call_args.args[2]
            self.assertTrue(resumed.speaking(13.01))
            self.assertFalse(resumed.speaking(13.40))
            self.assertEqual(pub.start.call_count,1)
            t.cancel.set()
            self.assertFalse(t.playback(0,"screen",{"revision":4,"playing":True,"offset":.6}))


if __name__ == "__main__":
    unittest.main()
