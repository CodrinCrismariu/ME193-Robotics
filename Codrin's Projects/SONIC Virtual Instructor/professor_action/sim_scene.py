"""A loopback-only observer feed of one coherent MuJoCo scene per datagram."""
from dataclasses import dataclass
import socket
import struct
import threading
import time


PACKET = struct.Struct("<d36d?4d")


@dataclass(frozen=True)
class SceneFrame:
    stamp: float
    qpos: tuple
    supported: bool
    gaps_m: tuple
    normal_forces_n: tuple


class SceneFeed:
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.sock.settimeout(.25)
        self.closed = threading.Event()
        self.latest = None
        self.reader = threading.Thread(target=self.receive, daemon=True, name="mujoco-observer")
        self.reader.start()

    def receive(self):
        while not self.closed.is_set():
            try:
                packet, _ = self.sock.recvfrom(PACKET.size + 1)
            except TimeoutError:
                continue
            except OSError:
                return
            if len(packet) == PACKET.size:
                values = PACKET.unpack(packet)
                if self.latest is None or values[0] > self.latest.stamp:
                    self.latest = SceneFrame(values[0], values[1:37], values[37], values[38:40], values[40:])

    def read(self):
        frame = self.latest
        if not self.closed.is_set() and frame is not None and 0 <= time.perf_counter() - frame.stamp < .5:
            return frame
        return None

    def close(self):
        self.closed.set()
        self.sock.close()
        self.reader.join(1)
