"""Uno Q MQTT and LED-matrix I/O for the laptop instructor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request
from uuid import uuid4

from head_display.mqtt_service import DEFAULT_BROKER, Service, envelope, matrix_text


DIRECT = build_opener(ProxyHandler({}))
TOOLS = "http://127.0.0.1:18490"
COORDINATOR = "http://127.0.0.1:18485"
MATRIX = Path.home() / "ArduinoApps/sonic-instructor/assets/instructor-matrix"


def http(origin, path, body=None, timeout=4):
    data = json.dumps(body).encode() if body is not None else None
    request = Request(origin + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with DIRECT.open(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        try:
            detail = json.load(error).get("error", str(error))
        except ValueError:
            detail = str(error)
        raise RuntimeError(detail) from error


class BoardClient:
    def display(self, text):
        http(TOOLS, "/matrix", {"text": text}, timeout=40)

    def publish(self, topic, message):
        http(TOOLS, "/publish", {"topic": topic, "message": message}, timeout=8)

    def result(self, job, result):
        http(TOOLS, "/result", {"topic": job["dest"], "ack": job["ack"], "result": result}, timeout=12)


class BoardIO:
    def __init__(self, name, broker, matrix=MATRIX):
        self.name = name
        self.matrix = matrix
        self.lock = threading.Lock()
        self.online = threading.Event()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.capacity = threading.BoundedSemaphore(8)
        self.tutor = None
        self.mqtt = Service("instructor-io", name, broker, False, "bridge")
        self.base = self.mqtt.base
        client = self.mqtt.client
        client.on_connect = self.connected
        client.on_disconnect = lambda *_: self.online.clear()
        client.on_subscribe = self.subscribed
        client.on_message = self.receive
        client.reconnect_delay_set(1, 30)
        client.connect_async(*self.mqtt.endpoint)
        client.loop_start()

    def connected(self, client, userdata, flags, reason, properties):
        if not reason.is_failure:
            client.subscribe([(self.base + "/cmd", 1), (self.base + "/status", 1)])

    def subscribed(self, client, userdata, mid, reasons, properties):
        if reasons and all(not reason.is_failure for reason in reasons):
            self.online.set()
            print("Subscribed to instructor MQTT commands and status", flush=True)

    def receive(self, client, userdata, message):
        if message.retain or len(message.payload) > 4096:
            return
        try:
            raw = message.payload.decode().strip()
        except UnicodeError:
            return
        status = raw.lower() in ("", "?", "/status", "status")
        if message.topic.endswith("/status") and not status:
            return
        if not self.capacity.acquire(False):
            self.mqtt.send("reply", {"state": "busy"})
            return
        self.pool.submit(self.handle, raw, status)

    def handle(self, raw, status):
        try:
            try:
                state = http(COORDINATOR, "/api/state", timeout=1)
            except (OSError, RuntimeError):
                state = None
            if status:
                self.mqtt.send("status", {"app": "sonic-instructor", "state": (state or {}).get("state", "waiting for laptop"),
                                           "mqtt_connected": self.online.is_set(), "coordinator": state is not None})
                return
            prompt, destination, ack = envelope(raw, self.name)
            self.check_topic(destination)
            if state is not None:
                # A lost HTTP response is ambiguous. Never submit the turn twice.
                http(COORDINATOR, "/internal/mqtt", {"prompt": prompt, "reply_to": destination, "done_message": ack})
                return
            self.standalone(prompt, destination, ack)
        except (OSError, ValueError, RuntimeError) as error:
            self.mqtt.send("reply", {"state": "error", "error": str(error)})
        finally:
            self.capacity.release()

    def standalone(self, prompt, destination, ack):
        from head_display.tutor import GeneralTutor

        requested = matrix_text(prompt)
        if requested is None:
            raise ValueError("The laptop coordinator is offline. The Uno can handle matrix requests.")
        if self.tutor is None:
            self.tutor = GeneralTutor(Path.home() / "sonic-instructor", local_server="http://127.0.0.1:18487")
        calls = self.tutor.offline_matrix_plan(prompt).calls
        if [c.name for c in calls] not in (["display"], ["display", "mqtt_ack"]):
            raise ValueError("This instruction requires the laptop coordinator.")
        if calls[0].arguments.get("text") != requested:
            raise ValueError("The tutor's display text differs from the requested text.")
        if ack and len(calls) != 2:
            raise ValueError("The tutor omitted the requested MQTT acknowledgement.")
        if len(calls) == 2:
            args = calls[1].arguments
            if args.get("topic", destination) != destination or (ack and args.get("message", ack) != ack):
                raise ValueError("The tutor's acknowledgement differs from the request.")
        self.display(requested)
        self.complete(destination, ack, {"state": "done", "displayed": requested})

    def display(self, text):
        if not isinstance(text, str) or not 1 <= len(text) <= 48:
            raise ValueError("Expected 1 to 48 matrix characters.")
        with self.lock:
            ident = uuid4().hex
            tmp = self.matrix / "request.tmp"
            tmp.write_text(json.dumps({"id": ident, "text": text, "expires": time.time() + 36}))
            tmp.replace(self.matrix / "request.json")
            deadline = time.monotonic() + 36
            while time.monotonic() < deadline:
                answer = self.matrix / "answer.json"
                if answer.exists():
                    result = json.loads(answer.read_text())
                    if result.get("id") == ident:
                        if result.get("ok"):
                            return
                        raise RuntimeError(result.get("error", "Matrix display failed"))
                time.sleep(.1)
            raise TimeoutError("The matrix did not acknowledge the display.")

    def check_topic(self, topic):
        if not isinstance(topic, str) or not re.fullmatch(r"[\w/.-]{1,120}", topic) or topic in {
            self.base + "/" + name for name in ("cmd", "status", "phase", "plan", "execution")
        }:
            raise ValueError("Invalid MQTT reply destination.")

    def publish(self, topic, text):
        self.check_topic(topic)
        if not self.online.is_set():
            raise RuntimeError("The Uno is disconnected from MQTT.")
        if not isinstance(text, str) or len(text.encode()) > 65536:
            raise ValueError("Invalid MQTT message.")
        sent = self.mqtt.client.publish(topic, text, qos=1)
        sent.wait_for_publish(timeout=5)
        if not sent.is_published():
            raise TimeoutError("MQTT acknowledgement was not confirmed.")

    def complete(self, topic, ack, result):
        self.check_topic(topic)
        self.publish(self.base + "/reply", json.dumps(result))
        if (result.get("mqtt_acknowledgement") or {}).get("topic") != topic and topic != self.base + "/reply":
            self.publish(topic, ack if result.get("state") == "done" and ack else json.dumps(result))


def handler(io):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass

        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"mqtt": io.online.is_set(), "matrix": io.matrix.is_dir()})
            else:
                self.reply(404, {})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if self.headers.get("Origin") or not 0 < n <= 98304:
                    raise ValueError("Invalid local tools request.")
                data = json.loads(self.rfile.read(n))
                if self.path == "/matrix":
                    io.display(data["text"])
                elif self.path == "/publish":
                    io.publish(data["topic"], data["message"])
                elif self.path == "/result":
                    io.complete(data["topic"], data.get("ack"), data["result"])
                else:
                    return self.reply(404, {})
                self.reply(200, {"ok": True})
            except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
                self.reply(400, {"error": str(exc)})
    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default=os.getenv("INSTRUCTOR_BROKER", DEFAULT_BROKER))
    parser.add_argument("--name", default="codrin")
    args = parser.parse_args()
    io = BoardIO(args.name, args.broker)
    with ThreadingHTTPServer(("127.0.0.1", 18490), handler(io)) as server:
        server.serve_forever()
