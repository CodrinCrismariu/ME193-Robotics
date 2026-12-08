import json
from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from head_display.display_server import serve
from head_display.laptop import existing_display


class LocalSpeechTests(unittest.TestCase):
    @patch("head_display.laptop.build_opener")
    def test_explicit_asr_threads_match_the_running_display(self, opener):
        connection = opener.return_value
        connection.open.side_effect = [BytesIO(b'{"native": true, "threads": 3}')]
        self.assertIsNone(existing_display("127.0.0.1", 8094, asr_threads=8))
        connection.open.side_effect = [BytesIO(b'{"native": true, "threads": 8}'),
                                       BytesIO(b'{"app": "sonic-instructor"}')]
        self.assertEqual(existing_display("127.0.0.1", 8094, asr_threads=8),
                         "http://127.0.0.1:8094/talk")

    def test_recognition_is_local_and_requires_a_valid_request(self):
        class Recognizer:
            calls = []
            threads = 8

            def decode(self, pcm, rate):
                self.calls.append((len(pcm), rate))
                return {"text": "Test transcript", "backend": "native"}

        with TemporaryDirectory() as folder:
            recognizer = Recognizer()
            with serve(Path(folder), "http://127.0.0.1:1", "127.0.0.1", 0, recognizer=recognizer)[0] as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    origin = f"http://127.0.0.1:{server.server_port}"
                    path = origin+"/display/asr/recognize"
                    pcm = b"\0"*(1600*4)
                    headers = {"Content-Type": "application/octet-stream", "X-Audio-Sample-Rate": "16000"}

                    with urlopen(origin+"/display/asr/status", timeout=2) as response:
                        self.assertEqual(json.load(response), {"native": True, "threads": 8})
                    for supplied_origin, payload, expected in (
                        ("https://example.invalid", pcm, 403), (origin, pcm[:-1], 400),
                    ):
                        request = Request(path, data=payload, headers=dict(headers, Origin=supplied_origin))
                        with self.assertRaises(HTTPError) as caught:
                            urlopen(request, timeout=2)
                        self.assertEqual(caught.exception.code, expected)
                        caught.exception.close()
                    request = Request(path, data=pcm, headers=dict(headers, Origin=origin))
                    with urlopen(request, timeout=2) as response:
                        self.assertEqual(json.load(response)["text"], "Test transcript")
                    self.assertEqual(recognizer.calls, [(6400, 16000)])
                finally:
                    server.shutdown()
                    thread.join(5)
