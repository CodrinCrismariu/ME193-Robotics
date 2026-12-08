"""Check the matching final-command gate and cancellation of pending model I/O."""
from concurrent.futures import Future
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Queue
from threading import Event, RLock, Thread
from types import SimpleNamespace
from unittest import TestCase

from head_display.playback_cancel import cancel_owned
from head_display.service import Instructor
from head_display.streaming import Turn
from head_display.tutor import FAST_MODEL, SYSTEM, GeneralTutor
from head_display.tutor_preview import TutorPreview


class StubTutor:
    def prepare_ordered(self,prompt,prepared):
        class Transport:
            def __init__(self):
                self.closed=False

            def close(self):
                self.closed=True
        return (1,2),(Transport(),Transport())


class PreviewTests(TestCase):
    def setUp(self):
        self.manager=TutorPreview(StubTutor().prepare_ordered)
        self.addCleanup(self.manager.worker.shutdown,wait=True)
        self.addCleanup(self.manager.discard)

    def test_only_matching_final_command_gets_the_model_stream(self):
        app=Instructor.__new__(Instructor)
        app.lock=RLock()
        app.jobs=Queue()
        app.active=None
        app.tutor_preview=self.manager
        app.tutor_warmup=app.voice_warmup=Future()
        app.tutor_warmup.set_result(True)
        first="a"*32
        second="b"*32

        self.assertTrue(app.prepare_tutor(first,"Show me a bow."))
        self.assertTrue(app.jobs.empty())
        self.assertIsNone(app.active)
        app.queue("Explain a bow in two sentences.",preview=first)
        self.assertIsNone(app.jobs.get_nowait()["prepared"])
        self.assertFalse(app.prepare_tutor(second,"Explain feedback."))
        app.jobs.task_done()
        self.assertTrue(app.prepare_tutor(second,"Explain feedback."))
        app.queue("Explain feedback.",preview=second)
        prepared=app.jobs.get_nowait()["prepared"]
        self.assertTrue(prepared.claimed)
        self.assertEqual(prepared.prompt,"Explain feedback.")
        prepared.close()
        app.jobs.task_done()

    def test_reader_owns_response_cleanup(self):
        identifier="7"*32
        prompt="Explain feedback."
        self.assertTrue(self.manager.offer(identifier,prompt))
        prepared=self.manager.take(identifier,prompt)
        _,(client,response)=prepared.response()
        prepared.close()
        self.assertFalse(client.closed or response.closed)
        prepared.finish_reading()
        self.assertTrue(client.closed and response.closed)

    def test_discard_releases_a_connection_waiting_on_headers(self):
        received, release=Event(),Event()

        class SlowTutor(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                received.set()
                if release.wait(2):
                    self.send_response(200)
                    self.end_headers()

            def log_message(self,*args):
                pass

        with ThreadingHTTPServer(("127.0.0.1",0),SlowTutor) as server:
            thread=Thread(target=server.serve_forever,daemon=True)
            thread.start()
            endpoint=f"http://127.0.0.1:{server.server_port}/completion"

            class NetworkTutor:
                def prepare_ordered(self,prompt,prepared):
                    return (1,2),prepared.request(endpoint,b'{}')

            manager=TutorPreview(NetworkTutor().prepare_ordered)
            try:
                identifier="c"*32
                self.assertTrue(manager.offer(identifier,"A tentative phrase."))
                pending=manager.pending
                self.assertTrue(received.wait(1))
                manager.discard(identifier)
                with self.assertRaises((HTTPException,OSError)):
                    pending.future.result(timeout=1)
                self.assertIsNone(manager.take(identifier,"A tentative phrase."))
            finally:
                release.set()
                manager.discard()
                manager.worker.shutdown(wait=True)
                server.shutdown()
                thread.join(3)

    def test_lesson_context_keeps_the_transcript_and_device_results(self):
        tutor = GeneralTutor(Path.cwd(), local_server="http://127.0.0.1:1")
        prompt = "In two sentences, explain why an encoder can report motion when the robot is stuck."
        system, body = tutor._chat_body(prompt)
        self.assertIn("Counts track shaft rotation", system)
        self.assertEqual(json.loads(body)["messages"][-1], {"role": "user", "content": prompt})
        self.assertEqual(tutor._chat_body(prompt), (system, body))

        observed, _ = tutor._chat_body(prompt, tool_results=[{"yaw_deg": 12.5}])
        self.assertIn("12.5", observed)
        self.assertNotIn("Wheel encoder facts", observed)

        fast = GeneralTutor(Path.cwd(), FAST_MODEL, local_server="http://127.0.0.1:1")
        self.assertEqual(fast._chat_body(prompt)[0], SYSTEM)
        self.assertEqual(tutor._chat_body("Why can a locked wheel encoder undercount distance?")[0], SYSTEM)

    def test_native_chat_reuses_only_the_same_complete_request(self):
        requests=[]

        class ChatServer(BaseHTTPRequestHandler):
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path,body))
                contents=(b'data: {"choices":[{"delta":{"content":"Feedback adjusts the robot."}}]}\n\n'
                          b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                          b'data: [DONE]\n\n')
                if len(requests)==4:
                    contents=b""
                self.send_response(200)
                self.send_header("Content-Type","text/event-stream")
                self.send_header("Content-Length",str(len(contents)))
                self.end_headers()
                self.wfile.write(contents)

            def log_message(self,*args):
                pass

        with ThreadingHTTPServer(("127.0.0.1",0),ChatServer) as server:
            thread=Thread(target=server.serve_forever,daemon=True)
            thread.start()
            endpoint=f"http://127.0.0.1:{server.server_port}"
            tutor=GeneralTutor(Path.cwd(),local_server=endpoint)
            manager=TutorPreview(tutor.prepare_chat)
            prompt="Explain feedback in two sentences."
            try:
                self.assertTrue(manager.offer("d"*32,prompt))
                prepared=manager.take("d"*32,prompt)
                self.assertEqual(["Feedback adjusts the robot."],list(tutor.fragments(prompt,prepared=prepared)))
                self.assertTrue(prepared.used and prepared.closed)
                self.assertEqual(1,len(requests))
                self.assertEqual(requests[0][0],"/v1/chat/completions")

                self.assertTrue(manager.offer("e"*32,prompt))
                prepared=manager.take("e"*32,prompt)
                prepared.future.result(timeout=2)
                self.assertEqual(["Feedback adjusts the robot."],
                                 list(tutor.fragments(prompt,cue="measured error",prepared=prepared)))
                self.assertTrue(prepared.closed)
                self.assertFalse(prepared.used)
                self.assertEqual(3,len(requests))
                self.assertEqual(requests[0],requests[1])
                self.assertIn("measured error",requests[2][1]["messages"][0]["content"])

                self.assertTrue(manager.offer("f"*32,prompt))
                prepared=manager.take("f"*32,prompt)
                self.assertEqual(["Feedback adjusts the robot."],list(tutor.fragments(prompt,prepared=prepared)))
                self.assertTrue(prepared.closed)
                self.assertFalse(prepared.used)
                self.assertEqual(5,len(requests))
                self.assertEqual(requests[3],requests[4])
            finally:
                manager.discard()
                manager.worker.shutdown(wait=True)
                server.shutdown()
                thread.join(3)

    def test_stop_reply_unblocks_an_owned_native_preview(self):
        first_fragment,finish_response=Event(),Event()
        heard=[]
        failures=[]

        class ChatServer(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type","text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"First phrase."}}]}\n\n')
                self.wfile.flush()
                finish_response.wait(4)

            def log_message(self,*args):
                pass

        with ThreadingHTTPServer(("127.0.0.1",0),ChatServer) as server:
            http=Thread(target=server.serve_forever,daemon=True)
            http.start()
            tutor=GeneralTutor(Path.cwd(),local_server=f"http://127.0.0.1:{server.server_port}")
            manager=TutorPreview(tutor.prepare_chat)
            prompt="Explain the sensor."
            turn=Turn("native-turn",Path.cwd(),0,None)
            turn.owner="owning-display"
            app=SimpleNamespace(lock=RLock(),stream=turn)
            reader=None
            try:
                self.assertTrue(manager.offer("1"*32,prompt))
                prepared=manager.take("1"*32,prompt)
                turn.prepared_reply=prepared

                def read_reply():
                    try:
                        for fragment in tutor.fragments(prompt,prepared=prepared,cancel=turn.cancel):
                            heard.append(fragment)
                            first_fragment.set()
                    except Exception as exc:
                        failures.append(exc)

                reader=Thread(target=read_reply,daemon=True)
                reader.start()
                self.assertTrue(first_fragment.wait(2))
                self.assertFalse(cancel_owned(app,dict(turn=turn.id,player="other-display")))
                self.assertFalse(prepared.closed)
                self.assertTrue(cancel_owned(app,dict(turn=turn.id,player=turn.owner)))
                reader.join(1)
                self.assertFalse(reader.is_alive())
                self.assertTrue(prepared.closed)
                self.assertEqual(heard,["First phrase."])
                self.assertEqual(failures,[])
            finally:
                finish_response.set()
                if reader is not None:
                    reader.join(2)
                manager.discard()
                manager.worker.shutdown(wait=True)
                server.shutdown()
                http.join(3)
