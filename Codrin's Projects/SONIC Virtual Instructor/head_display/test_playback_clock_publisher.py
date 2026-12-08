"""Check real SONIC packets when a browser's PCM clock lags its reservation."""
import shutil
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
import zlib

import numpy as np
import zmq

from head_display.feedback_publisher import IsolatedFeedbackPublisher
from head_display.motion import Publisher
from head_display.speech_activity import PlaybackWindow, samples_mask
from head_display.test_plain_publisher import packets

HZ = 50
TURN_OFFSET = 31
REFERENCE_FRAMES = 64
STATE_DECODER = Path(__file__).resolve().parents[1] / "checkpoints/professor-action/state-native/state-decoder.onnx"


def free_port(kind):
    with socket.socket(socket.AF_INET,kind) as probe:
        probe.bind(("127.0.0.1",0))
        return probe.getsockname()[1]


def references(seed):
    return np.random.default_rng(seed).integers(2,8,(REFERENCE_FRAMES,64)).astype("<f4")/16


def crc(reference):
    return zlib.crc32(reference.astype("<f4").tobytes())


def heard_window(mask, frame):
    return PlaybackWindow(mask,time.monotonic()+.025,.30,frame/HZ)


class PlaybackClockPublisherTests(unittest.TestCase):
    def test_browser_pcm_clock_for_plain_and_isolated_feedback(self):
        for feedback in (False,True):
            with self.subTest(publisher="isolated feedback" if feedback else "plain"):
                if feedback and not STATE_DECODER.is_file():
                    self.skipTest("The isolated feedback worker needs the retained state decoder")
                self.check_publisher(feedback)

    def check_publisher(self, feedback):
        with TemporaryDirectory() as root, zmq.Context() as context, context.socket(zmq.SUB) as receiver:
            bundle=Path(root)
            np.save(bundle/"listening-rest.npy",np.zeros(64,"f4"))
            endpoint=f"tcp://127.0.0.1:{free_port(socket.SOCK_STREAM)}"
            if feedback:
                shutil.copyfile(STATE_DECODER,bundle/"state-decoder.onnx")
                np.save(bundle/"listening.npy",np.zeros((4,64),"f4"))
                publisher=IsolatedFeedbackPublisher(endpoint,bundle,free_port(socket.SOCK_DGRAM))
            else:
                publisher=Publisher(endpoint,bundle)
            try:
                receiver.setsockopt(zmq.SUBSCRIBE,b"pose")
                receiver.connect(endpoint)
                self.assert_idle(packets(receiver,.30))
                self.exercise_clock(publisher,receiver)
                self.exercise_legacy(publisher,receiver)
            finally:
                publisher.close()

    def assert_idle(self,batch):
        self.assertTrue(batch,"Expected continuous idle packets")
        for header,token,_ in batch:
            self.assertFalse(header["speaking"])
            np.testing.assert_array_equal(token,np.zeros(64,"f4"))

    def assert_sources(self, batch, name, data, first, last, speaking, *, browser=True, allow_in_flight=False):
        self.assertTrue(batch,"Expected continuous wire packets")
        indices=[row[2] for row in batch]
        self.assertTrue(all(a<b for a,b in zip(indices,indices[1:])),"The wire clock must remain monotonic")
        matched=[row for row in batch if row[0]["instructor_turn"]==name and row[0]["instructor_frame"]>=0]
        if allow_in_flight:
            # A packet sent on the preceding clock can already be waiting at
            # the subscriber when the publisher receives a new playback window.
            boundary = next((i for i,row in enumerate(matched) if row[0]["instructor_frame"]>=TURN_OFFSET+first),len(matched))
            self.assertLessEqual(boundary,2,"The previous clock kept producing after the window changed")
            matched = matched[boundary:]
        self.assertGreaterEqual(len(matched),2,f"No continuing reference for {name}: {[row[0] for row in batch]}")
        for header,token,_ in matched:
            source=header["instructor_frame"]-TURN_OFFSET
            self.assertLessEqual(first,source,header)
            self.assertLessEqual(source,last,header)
            self.assertEqual(header["source_crc"],crc(data[source]),header)
            self.assertEqual(header["speaking"],speaking,header)
            self.assertEqual(header["state_seq"],-1,"This regression must run without telemetry")
            self.assertEqual(header.get("source_clock")=="browser",browser,header)
            if speaking:
                np.testing.assert_array_equal(token,data[source])
        return matched

    def exercise_clock(self,publisher,receiver):
        first,second=references(193),references(211)
        self.assertEqual(len({crc(row) for row in np.vstack((first,second))}),2*REFERENCE_FRAMES)
        pcm=np.zeros((REFERENCE_FRAMES,320),"<i2")
        pcm[:17]=2200
        pcm[44:]=2200
        mask=samples_mask(pcm.ravel(),16000)
        self.assertTrue(mask[4:15].all() and not mask[26:40].any() and mask[47:61].all())

        reserved=time.monotonic()+.06
        done=publisher.start(first,reserved,TURN_OFFSET,turn="priming",speech_activity=(),
                             audio_seconds=len(mask)/HZ,browser_clock=True)
        priming=packets(receiver,.43)
        self.assert_idle(priming)
        self.assertTrue(all(h["instructor_frame"]<0 for h,_,_ in priming),
                        "Scheduled but unheard audio must not consume source frames")

        # The first heard frame is well behind the planned wall-clock position.
        self.assertGreaterEqual(int((time.monotonic()-reserved)*HZ),16)
        publisher.set_playback("priming",TURN_OFFSET,heard_window(mask,4))
        self.assert_sources(packets(receiver,.19),"priming",first,4,14,True)

        # A heard, silent PCM gap retains its source provenance while the output settles.
        publisher.set_playback("priming",TURN_OFFSET,heard_window(mask,26))
        gap=self.assert_sources(packets(receiver,.21),"priming",first,26,37,False,allow_in_flight=True)
        self.assert_idle(gap[-2:])
        publisher.set_playback("priming",TURN_OFFSET,None)
        reservation_end=reserved+len(first)/HZ
        paused=packets(receiver,max(.16,reservation_end-time.monotonic()+.08))
        self.assertGreater(time.monotonic(),reservation_end)
        self.assert_idle(paused[-4:])

        # A browser can resume the earlier retained phrase after its old wall reservation.
        publisher.set_playback("priming",TURN_OFFSET,heard_window(mask,47))
        self.assert_sources(packets(receiver,.22),"priming",first,47,58,True)

        cancelled=threading.Event()
        second_done=publisher.start(second,time.monotonic()+.03,TURN_OFFSET,cancelled,turn="next",
                                    speech_activity=(),audio_seconds=len(mask)/HZ,browser_clock=True)
        publisher.clear_playback("priming")
        released=packets(receiver,.14)
        self.assert_idle(released[-3:])
        self.assertTrue(all(h["instructor_turn"]!="priming" for h,_,_ in released[-3:]))
        self.assertTrue(done.wait(.5),"Released reservation did not finish")

        # This turn deliberately reuses the numeric source offset with different tokens.
        publisher.set_playback("next",TURN_OFFSET,heard_window(mask,5))
        following=packets(receiver,.18)
        self.assert_sources(following,"next",second,5,15,True)
        self.assertTrue(all(h["instructor_turn"]!="priming" for h,_,_ in following))
        cancelled.set()
        self.assertTrue(second_done.wait(.6),"Cancellation did not finish the second reservation")
        cleared=packets(receiver,.22)
        self.assert_idle(cleared[-4:])
        self.assertTrue(all(h["instructor_turn"] not in ("priming","next") for h,_,_ in cleared[-4:]))

    def exercise_legacy(self,publisher,receiver):
        data=references(251)
        cancelled=threading.Event()
        reserved=time.monotonic()+.07
        done=publisher.start(data,reserved,TURN_OFFSET,cancelled,turn="legacy",speech_activity=())
        # A non-heartbeat client may supply an activity window, but keeps its planned source clock.
        publisher.set_playback("legacy",TURN_OFFSET,PlaybackWindow(np.ones(len(data),bool),reserved,.27,.76))
        self.assert_sources(packets(receiver,.28),"legacy",data,0,13,True,browser=False)
        cancelled.set()
        self.assertTrue(done.wait(.6))


if __name__=="__main__":
    unittest.main()
