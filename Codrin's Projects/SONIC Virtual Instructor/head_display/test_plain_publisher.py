"""Test the app's independent 50 Hz ZMQ publisher on loopback."""
import json
from pathlib import Path
import socket
import struct
from tempfile import TemporaryDirectory
import threading
import time
import unittest
import wave

import numpy as np
import zmq

from head_display.motion import Publisher
from head_display.feedback_publisher import IsolatedFeedbackPublisher, REPORT
from head_display.listening_control import standing_reference
from head_display.service import Instructor
from head_display.speech_activity import PlaybackWindow
from head_display.streaming import Turn


def clip(path, ticks=30):
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),"wb") as out:
        out.setparams((1,2,16000,0,"NONE","not compressed"))
        out.writeframes(np.full(ticks*320,1400,"<i2").tobytes())


def packets(receiver, seconds):
    result=[]
    stop=time.monotonic()+seconds
    while time.monotonic() < stop:
        if not receiver.poll(max(0,round((stop-time.monotonic())*1000))):
            continue
        raw=receiver.recv()
        assert len(raw)==1544 and raw[:4]==b"pose"
        header=json.loads(raw[4:1284].rstrip(b"\0"))
        token=np.frombuffer(raw,"<f4",count=64,offset=1284)
        index=struct.unpack_from("<i",raw,len(raw)-4)[0]
        result.append((header,token,index))
    return result


class PlainPublisherTests(unittest.TestCase):
    def test_feedback_publisher_keeps_standing_before_telemetry_and_after_drop(self):
        bundle = Path(__file__).resolve().parents[1]/"checkpoints/professor-action/state-native"
        if not (bundle/"state-decoder.onnx").is_file():
            self.skipTest("The closed-loop test needs the state decoder")
        rest = standing_reference(bundle)
        with zmq.Context() as ctx, ctx.socket(zmq.SUB) as sub, socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as udp:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1",0))
                endpoint = f"tcp://127.0.0.1:{probe.getsockname()[1]}"
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
                probe.bind(("127.0.0.1",0))
                feedback_port = probe.getsockname()[1]
            pub = IsolatedFeedbackPublisher(endpoint,bundle,feedback_port)
            try:
                sub.setsockopt(zmq.SUBSCRIBE,b"pose")
                sub.connect(endpoint)
                idle = packets(sub,.3)
                self.assertTrue(idle and all(np.array_equal(row[1],rest) for row in idle))
                refs = np.tile(np.full(64,.5,"f4"),(12,1))
                done = pub.start(refs,turn="question",speech_activity=np.ones(len(refs),bool))
                heard = packets(sub,.29)
                self.assertTrue(any(row[0]["speaking"] and np.any(row[1]!=rest) for row in heard))
                self.assertTrue(done.wait(.5))
                self.assertTrue(np.array_equal(packets(sub,.35)[-1][1],rest))
                body = np.zeros(64,"f4")
                body[60] = -1
                udp.sendto(REPORT.pack(b"SG1P",b"testsim1",1,*body),("127.0.0.1",feedback_port))
                fresh = packets(sub,.15)
                stale = packets(sub,.35)
                self.assertTrue(any(row[0]["state_seq"]==1 for row in fresh))
                self.assertEqual(stale[-1][0]["state_seq"],-1)
                self.assertTrue(all(np.array_equal(row[1],rest) for row in fresh+stale))
                wire = [row[2] for row in idle+heard+fresh+stale]
                self.assertTrue(all(a<b for a,b in zip(wire,wire[1:])))
            finally:
                pub.close()

    def test_service_welcome_pause_resume_and_quiet_reference(self):
        with TemporaryDirectory() as tmp, zmq.Context() as ctx, ctx.socket(zmq.SUB) as receiver:
            root=Path(tmp)
            np.save(root/"listening-rest.npy",np.zeros(64,"f4"))
            (root/"listening-transition.json").write_text('{"voiced_reentry_ticks":4}')
            with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1",0))
                endpoint=f"tcp://127.0.0.1:{probe.getsockname()[1]}"
            pub=Publisher(endpoint,root)
            try:
                receiver.setsockopt(zmq.SUBSCRIBE,b"pose")
                receiver.connect(endpoint)
                idle=packets(receiver,.18)
                self.assertTrue(idle)
                self.assertTrue(all(not row[0]["speaking"] and not np.any(row[1]) for row in idle))

                app=Instructor.__new__(Instructor)
                app.lock=threading.RLock()
                app.active=None
                app.stream=None
                app.phase="speaking"
                app.publisher=pub
                app.root=root
                app.welcome_audio=app.welcome_player=None
                app.welcome_revision=-1
                clip(root/"turns/welcome/voice.wav")
                welcome={"turn":"welcome","player":"display","activity":True}
                self.assertTrue(app.play(welcome)["activity"])
                self.assertTrue(app.playback(dict(welcome,revision=1,playing=True,delay=.03)))
                active=packets(receiver,.14)
                self.assertTrue(any(row[0]["speaking"] for row in active))
                self.assertTrue(all(not np.any(row[1]) for row in active))
                self.assertTrue(app.playback(dict(welcome,revision=2,playing=False)))
                paused=packets(receiver,.14)
                self.assertTrue(paused and all(not row[0]["speaking"] for row in paused[2:]))
                self.assertTrue(app.playback(dict(welcome,revision=3,playing=True,offset=.26)))
                self.assertTrue(any(row[0]["speaking"] for row in packets(receiver,.13)))
                self.assertTrue(app.playback(dict(welcome,revision=4,playing=False)))

                app.stream=Turn("reply",root,time.monotonic(),pub)
                clip(root/"0/voice.wav",18)
                ref=np.full((18,64),.5,"f4")
                app.stream.add(0,"A recorded phrase.",{"seconds":.36},ref)
                reply={"turn":"reply","player":"display","activity":True,"part":0}
                self.assertTrue(app.play(reply)["activity"])
                quiet=packets(receiver,.15)
                self.assertTrue(any(row[0]["instructor_turn"]=="reply" for row in quiet))
                self.assertTrue(all(not row[0]["speaking"] and not np.any(row[1]) for row in quiet[2:]))
                self.assertTrue(app.playback(dict(reply,revision=1,playing=True,offset=.04)))
                talking=packets(receiver,.15)
                self.assertTrue(any(row[0]["speaking"] and np.any(row[1]) for row in talking))
                self.assertTrue(app.playback(dict(reply,revision=2,playing=False)))
                tail=packets(receiver,.35)
                self.assertTrue(tail[-1][0]["instructor_frame"]<0 and not np.any(tail[-1][1]))
                self.assertTrue(app.playback(dict(reply,revision=3,playing=True,offset=.22)))
                resumed=packets(receiver,.14)
                self.assertTrue(any(row[0]["speaking"] for row in resumed))
                self.assertTrue(all(row[0]["instructor_frame"]<0 and not np.any(row[1]) for row in resumed))

                cancelled=threading.Event()
                pending=pub.start(ref,time.monotonic()+.12,cancelled=cancelled,turn="cancel",
                                  speech_activity=np.ones(18,bool))
                cancelled.set()
                self.assertTrue(pending.wait(.3))
                pub.set_playback("cancel",0,PlaybackWindow(np.ones(8,bool),time.monotonic()+.06,.16))
                pub.clear_playback("cancel")
                done=pub.start(ref,offset=6,turn="independent")
                dispatch=[row for row in packets(receiver,.52) if row[0]["instructor_turn"]=="independent"]
                self.assertTrue(done.is_set() and dispatch)
                self.assertTrue(all(not row[0]["speaking"] and np.array_equal(row[1],ref[0]) for row in dispatch))
                frames=[row[0]["instructor_frame"] for row in dispatch]
                self.assertEqual(frames,sorted(set(frames)))
                self.assertGreaterEqual(frames[0],6)
                self.assertTrue(all(a[2]<b[2] for a,b in zip(dispatch,dispatch[1:])))
                final=packets(receiver,.12)
                self.assertTrue(final and all(not row[0]["speaking"] and not np.any(row[1]) for row in final))
            finally:
                pub.close()


if __name__ == "__main__":
    unittest.main()
