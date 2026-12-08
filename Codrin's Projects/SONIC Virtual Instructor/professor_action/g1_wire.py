"""G1 Humanoid (HG) DDS transport. The policy runs outside the 2 ms writer."""

from array import array
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.util import find_spec
from ipaddress import IPv4Address
from math import isfinite
from pathlib import Path
import gc
import json
import multiprocessing as mp
import os
import struct
import sys
import time
import zlib


# The laptop benchmark already installs this pinned SDK and Windows wheel.
_probe = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "sonic-laptop-dds-probe"
for _module, _directory in (("cyclonedds", "deps"), ("unitree_sdk2py", "sdk")):
    if find_spec(_module) is None and (_probe / _directory).is_dir():
        sys.path.append(str(_probe / _directory))

from cyclonedds.domain import Domain, DomainParticipant
from cyclonedds.pub import DataWriter
from cyclonedds.qos import Policy, Qos
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from unitree_sdk2py.idl.default import (
    unitree_hg_msg_dds__IMUState_ as new_imu,
    unitree_hg_msg_dds__LowCmd_ as new_command,
    unitree_hg_msg_dds__LowState_ as new_state,
)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_, LowCmd_, LowState_

DOMAIN = 0
STATE_TOPIC = "rt/lowstate"
CMD_TOPIC = "rt/lowcmd"
LOOPBACK_IP = "127.0.0.1"
PERIOD = .002
STALE_FEEDBACK = .050
STALE_TARGET = .100
JOINT_COUNT = 29
MODE_PR = 0
MODE_MACHINE = 5  # Unitree g1_29dof_rev_1_0, with an unlocked 3-DoF waist
DAMPING_GAIN = 8.
_TICK_MASK = 0xffffffff
_INTERVAL_CAPACITY = 8192


def interface_address(interface_ip):
    address = IPv4Address(interface_ip)
    if address.is_unspecified or address.is_multicast or address.is_reserved:
        raise ValueError("Specify the laptop's assigned DDS interface IPv4 address")
    if address.is_loopback and address != IPv4Address(LOOPBACK_IP):
        raise ValueError(f"Use {LOOPBACK_IP} for loopback")
    return str(address)


def _network_config(interface_ip):
    # Force loopback-only discovery for the rehearsal. On an Ethernet
    # interface, keep the multicast discovery used by the vendor SDK.
    local = interface_ip == LOOPBACK_IP
    multicast = "<AllowMulticast>false</AllowMulticast>" if local else ""
    peers = '<Peers AddLocalhost="false"><Peer Address="127.0.0.1"/></Peers>' if local else ""
    return f"""<CycloneDDS><Domain Id="{DOMAIN}">
    <General><Interfaces><NetworkInterface address="{interface_ip}" />
    </Interfaces>{multicast}<DontRoute>true</DontRoute><Transport>udp</Transport></General>
    <Discovery><ParticipantIndex>auto</ParticipantIndex>{peers}</Discovery>
    </Domain></CycloneDDS>"""


@dataclass
class DdsEndpoints:
    domain: Domain
    participant: DomainParticipant
    reader: DataReader
    writer: DataWriter | None
    imu_writer: DataWriter | None = None
    command_observer: DataReader | None = None


def open_dds(interface_ip, *, controller=True, receive_only=False):
    """Create one endpoint pair in a process on its explicitly selected interface."""
    domain = Domain(DOMAIN, _network_config(interface_address(interface_ip)))
    participant = DomainParticipant(DOMAIN)
    state = Topic(participant, STATE_TOPIC, LowState_)
    if receive_only:
        reader = DataReader(participant, state, qos=Qos(Policy.History.KeepLast(4)))
        return DdsEndpoints(domain, participant, reader, None)
    command = Topic(participant, CMD_TOPIC, LowCmd_)
    read_topic, write_topic = (state, command) if controller else (command, state)
    reader = DataReader(participant, read_topic, qos=Qos(Policy.History.KeepLast(4)))
    writer = DataWriter(participant, write_topic)
    imu_writer = command_observer = None
    if controller:
        command_observer = DataReader(participant, command)
    else:
        imu_writer = DataWriter(participant, Topic(participant, "rt/secondary_imu", IMUState_))
    return DdsEndpoints(domain, participant, reader, writer, imu_writer, command_observer)


class FastCRC:
    """Unitree CRC over the C-aligned HG structure, excluding its CRC word."""

    _command = struct.Struct("<2B2x" + "B3x5fI" * 35 + "4I")
    _state = struct.Struct("<2I2B2xI" + "13fh2x" + "B3x4f2hf7I" * 35 + "40B4I")
    _bit_reverse = bytes(int(f"{byte:08b}"[::-1], 2) for byte in range(256))

    def Crc(self, sample):
        if isinstance(sample, LowCmd_):
            values = [sample.mode_pr, sample.mode_machine]
            for motor in sample.motor_cmd:
                values.extend((motor.mode, motor.q, motor.dq, motor.tau, motor.kp, motor.kd,
                               motor.reserve))
            values.extend(sample.reserve)
            packed = self._command.pack(*values)
        elif isinstance(sample, LowState_):
            imu = sample.imu_state
            values = [*sample.version, sample.mode_pr, sample.mode_machine, sample.tick,
                      *imu.quaternion, *imu.gyroscope, *imu.accelerometer, *imu.rpy, imu.temperature]
            for motor in sample.motor_state:
                values.extend((motor.mode, motor.q, motor.dq, motor.ddq, motor.tau_est,
                               *motor.temperature, motor.vol, *motor.sensor, motor.motorstate,
                               *motor.reserve))
            values.extend(sample.wireless_remote)
            values.extend(sample.reserve)
            packed = self._state.pack(*values)
        else:
            raise TypeError(f"Expected G1 HG message, got {type(sample).__name__}")

        # Unitree feeds each little-endian word to the MSB-first CRC. Flip
        # the byte order within each word, reflect the bits, then use zlib.
        words = array("I")
        words.frombytes(packed)
        words.byteswap()
        reflected = zlib.crc32(words.tobytes().translate(self._bit_reverse)) ^ _TICK_MASK
        return int.from_bytes(reflected.to_bytes(4, "little").translate(self._bit_reverse), "big")


def tick_after(candidate, previous):
    """Strict uint32 serial order, including rollover."""
    return 0 < (candidate - previous) & _TICK_MASK < 0x80000000


def wait_until(deadline):
    remaining = deadline - time.perf_counter()
    spin = .001 if os.name == "nt" else .0002
    if remaining > spin:
        time.sleep(remaining - spin)
    while time.perf_counter() < deadline:
        pass


@contextmanager
def dds_scheduling(*, control_thread=False):
    """Use fine Windows wake-ups and prioritize only the motor work."""
    if os.name != "nt":
        yield
        return
    import ctypes

    timer = ctypes.WinDLL("winmm")
    acquired = timer.timeBeginPeriod(1) == 0
    kernel = ctypes.WinDLL("kernel32")
    if control_thread:
        kernel.GetCurrentThread.restype = ctypes.c_void_p
        kernel.SetThreadPriority.argtypes = (ctypes.c_void_p, ctypes.c_int)
        kernel.SetThreadPriority(kernel.GetCurrentThread(), 1)  # THREAD_PRIORITY_ABOVE_NORMAL
    else:
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00008000)  # ABOVE_NORMAL_PRIORITY_CLASS
    try:
        yield
    finally:
        if acquired:
            timer.timeEndPeriod(1)


@dataclass(frozen=True)
class Feedback:
    tick: int
    q: tuple
    dq: tuple
    quaternion: tuple
    gyroscope: tuple
    accelerometer: tuple
    mode_machine: int
    received_at: float

    @classmethod
    def from_record(cls, record):
        return cls(int(record[1]), record[3:32], record[32:61], record[61:65],
                   record[65:68], record[68:71], int(record[2]), record[0])


def _command(positions, kp, kd, mode_machine, crc):
    command = new_command()
    command.mode_pr = MODE_PR
    command.mode_machine = mode_machine
    for motor, q, p_gain, d_gain in zip(command.motor_cmd, positions, kp, kd):
        motor.mode = 1
        motor.q = q
        motor.kp = p_gain
        motor.kd = d_gain
    command.crc = crc.Crc(command)
    return command


def _joints(values, name):
    values = tuple(float(value) for value in values)
    if len(values) != JOINT_COUNT or not all(isfinite(v) and abs(v) < 3.4e38 for v in values):
        raise ValueError(f"{name} must contain {JOINT_COUNT} finite float32 values")
    return values


_STATES = ("idle", "pending", "armed", "fault", "disarmed", "stopped")
_FAULTS = (None, "stale_feedback", "stale_target", "mode_changed", "feedback_source_changed",
           "ownership", "dds_error", "worker_exit", "arm_timeout", "unsupported_mode_machine",
           "feedback_outside_pr_mode", "standby_rate_expired")
_RATE_EXPIRED = _FAULTS.index("standby_rate_expired")
_METRICS = ("states_accepted", "invalid_crc", "stale_or_out_of_order", "position_commands",
            "damping_commands", "missed_slots", "first_write_at", "last_write_at",
            "fault_at", "fault_age_ms", "detected_mode_machine", "max_worker_interval_ms",
            "max_receive_ms", "max_feedback_gap_ms", "fault_worker_interval_ms")
_ZEROS = (0.,) * JOINT_COUNT


class G1Wire:
    """Share one latest feedback and one latest policy target with the DDS process."""

    def __init__(self, interface_ip, kp, kd, *, receive_only=False):
        self.interface_ip = interface_address(interface_ip)
        self.receive_only = receive_only
        self.kp, self.kd = _joints(kp, "kp"), _joints(kd, "kd")
        if any(gain < 0. for gain in self.kp + self.kd):
            raise ValueError("G1 gains must be nonnegative")
        self._ctx = mp.get_context("spawn")
        self._feedback = self._ctx.Array("d", 71)
        self._target = self._ctx.Array("d", 3 + JOINT_COUNT)
        self._standby_deadline = self._ctx.Value("d", 0.)
        self._metrics = self._ctx.RawArray("d", len(_METRICS))
        self._metrics[_METRICS.index("detected_mode_machine")] = -1.
        self._intervals = self._ctx.RawArray("d", _INTERVAL_CAPACITY)
        self._state = self._ctx.RawValue("i")
        self._fault = self._ctx.RawValue("i")
        self._ready = self._ctx.Event()
        self._stop = self._ctx.Event()
        self._arm = self._ctx.Event()
        self._disarm = self._ctx.Event()
        self._worker = None
        self._closed = False

    def start(self):
        if self._worker is not None or self._closed:
            raise RuntimeError("Create a new wire session after stopping")
        worker = self._ctx.Process(
            target=_wire_worker,
            args=(self.interface_ip, self.kp, self.kd, self._feedback, self._target,
                  self._metrics, self._intervals, self._state, self._fault, self._ready,
                  self._stop, self._arm, self._disarm, self._standby_deadline, self.receive_only),
            name="g1-dds-writer", daemon=True,
        )
        try:
            worker.start()
        except (OSError, RuntimeError) as exc:
            self._closed = True
            raise RuntimeError(f"Unable to launch the G1 DDS writer on {self.interface_ip}") from exc
        self._worker = worker
        if not self._ready.wait(8.) or not worker.is_alive() or self._fault.value:
            self.close()
            raise RuntimeError(f"Unable to open G1 DDS domain {DOMAIN} on {self.interface_ip}")
        return self

    def get_state(self):
        # Short locks guard the copies and do not span policy computation or DDS I/O.
        record = tuple(self._feedback[:])
        return Feedback.from_record(record) if record[0] else None

    def set_target(self, positions, feedback, *, started_at=None):
        if self.receive_only:
            raise RuntimeError("Receive-only session cannot stage a motor target")
        now = time.perf_counter()
        if not isinstance(feedback, Feedback):
            raise TypeError("Submit the Feedback used to compute the target")
        started_at = now if started_at is None else float(started_at)
        if not feedback.received_at <= started_at <= now:
            raise ValueError("Invalid G1 policy or feedback timestamp")
        positions = _joints(positions, "positions")
        with self._target.get_lock():
            record = self._target.get_obj()
            if started_at <= record[0] or feedback.received_at < record[1]:
                return False
            record[:] = (started_at, feedback.received_at, feedback.tick, *positions)
        return True

    def set_standby_deadline(self, deadline):
        self._standby_deadline.value = deadline

    def arm(self):
        if self.receive_only:
            raise RuntimeError("Receive-only session has no motor publisher")
        if self._worker is None or self._closed or self.status()["state"] != "idle":
            raise RuntimeError("This G1 wire session cannot be armed")
        if self._arm.is_set() or self._disarm.is_set():
            raise RuntimeError("G1 arming is one-shot within a wire session")
        if self.interface_ip != LOOPBACK_IP and time.perf_counter() >= self._standby_deadline.value:
            raise RuntimeError("Physical SONIC 50 Hz standby check has expired")
        self._arm.set()

    def disarm(self):
        self._disarm.set()

    def close(self):
        self._closed = True
        self.disarm()
        self._stop.set()
        if self._worker is not None:
            self._worker.join(3.)
            if self._worker.is_alive():
                self._worker.terminate()
                self._worker.join(1.)

    def status(self, *, intervals=False):
        metrics = dict(zip(_METRICS, self._metrics[:]))
        state, fault = _STATES[self._state.value], _FAULTS[self._fault.value]
        if self._worker is not None and not self._worker.is_alive() and not self._closed:
            state, fault = "fault", fault or "worker_exit"
        count = int(metrics["position_commands"])
        elapsed = metrics["last_write_at"] - metrics["first_write_at"]
        detected = int(metrics.pop("detected_mode_machine"))
        detected = None if detected < 0 else detected
        fault_detail = None
        if fault in ("unsupported_mode_machine", "mode_changed"):
            fault_detail = f"Expected mode_machine {MODE_MACHINE}, received {detected}"
        status = dict(metrics, state=state, fault=fault, fault_detail=fault_detail, receive_only=self.receive_only,
                      interface_ip=self.interface_ip, mode_machine=detected,
                      expected_mode_machine=MODE_MACHINE,
                      commands_per_second=(count - 1) / elapsed if elapsed > 0. else 0.)
        if intervals:
            durations = sorted(value for value in self._intervals[:] if value > 0.)
            if durations:
                status["command_interval_ms"] = {
                    key: durations[int(p * (len(durations) - 1))]
                    for key, p in (("median", .50), ("p95", .95), ("p99", .99), ("max", 1.))
                }
        return status

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


class _ModeCheck:
    """Read-only SDK motion-switcher CheckMode RPC on the selected participant."""

    def __init__(self, participant):
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_api import (
            MOTION_SWITCHER_API_ID_CHECK_MODE, MOTION_SWITCHER_SERVICE_NAME,
        )
        from unitree_sdk2py.core.channel_name import ChannelType, GetClientChannelName
        from unitree_sdk2py.idl.unitree_api.msg.dds_ import (
            Request_, RequestHeader_, RequestIdentity_, RequestLease_, RequestPolicy_, Response_,
        )

        self.api = MOTION_SWITCHER_API_ID_CHECK_MODE
        self.identity = time.monotonic_ns()
        self.request = Request_(RequestHeader_(RequestIdentity_(self.identity, self.api),
                                               RequestLease_(0), RequestPolicy_(0, False)), "{}", [])
        self.reader = DataReader(participant, Topic(participant, GetClientChannelName(
            MOTION_SWITCHER_SERVICE_NAME, ChannelType.RECV), Response_))
        self.writer = DataWriter(participant, Topic(participant, GetClientChannelName(
            MOTION_SWITCHER_SERVICE_NAME, ChannelType.SEND), Request_))
        self.sent = False

    def poll(self):
        if not self.sent:
            responders = self.reader.get_matched_publications()
            if len(responders) > 1:
                return False
            if responders and self.writer.get_matched_subscriptions():
                self.writer.write(self.request)
                self.sent = True
        for response in self.reader.take(4):
            if not hasattr(response, "header"):
                continue
            identity = response.header.identity
            if identity.id == self.identity and identity.api_id == self.api:
                if response.header.status.code != 0:
                    return False
                try:
                    payload = json.loads(response.data)
                except (ValueError, TypeError):
                    return False
                return isinstance(payload, dict) and payload.get("name") == ""
        return None


@dds_scheduling()
def _wire_worker(interface_ip, kp, kd, feedback, target_data, metrics, intervals, status, fault,
                 ready, stop, arm, disarm, standby_deadline, receive_only):
    try:
        dds = open_dds(interface_ip, receive_only=receive_only)
        own_writer = None if receive_only else dds.writer.get_instance_handle()
        parent = mp.parent_process()
        crc = FastCRC()
        mode_check = None if receive_only else _ModeCheck(dds.participant)
        state, arrival, last_source, last_stamp = None, 0., None, None
        recent = deque(maxlen=128)
        command = target = None
        arm_deadline = None
        motor_mode = None
        owned = False
        endpoint_check_at = 0.
        # This dedicated worker lives for one motor session. Keep the runtime
        # and DDS setup objects out of full cyclic-GC scans during control.
        # Objects allocated during operation are still collected normally.
        gc.collect()
        gc.freeze()
        deadline = time.perf_counter()
        previous_loop = deadline
        ready.set()

        while True:
            now = time.perf_counter()
            loop_ms = 1000. * (now - previous_loop)
            previous_loop = now
            if status.value == 2:
                metrics[11] = max(metrics[11], loop_ms)
            parent_gone = parent is not None and not parent.is_alive()
            holdoff = disarm.is_set() or stop.is_set() or parent_gone
            if status.value == 2:
                feedback_age = now - arrival
                if holdoff:
                    status.value = 4
                elif feedback_age > STALE_FEEDBACK:
                    fault.value = 1
                    metrics[9] = 1000. * feedback_age
                if (holdoff or fault.value) and metrics[3]:
                    damping = _command(_ZEROS, _ZEROS, (DAMPING_GAIN,) * JOINT_COUNT, motor_mode, crc)
                    dds.writer.write(damping)
                    metrics[4] += 1
            if holdoff and status.value in (0, 1):
                status.value = 4
            if stop.is_set() or parent_gone:
                break

            reading_at = time.perf_counter()
            batch = dds.reader.take(4)
            observed = time.perf_counter()
            if status.value == 2:
                metrics[12] = max(metrics[12], 1000. * (observed - reading_at))
            for sample in batch:
                if not isinstance(sample, LowState_):
                    continue
                if crc.Crc(sample) != sample.crc:
                    metrics[1] += 1
                    continue
                info = sample.sample_info
                if state is not None and info.publication_handle != last_source:
                    if status.value == 2:
                        fault.value = fault.value or 4
                    metrics[2] += 1
                    continue
                if state is not None and (not tick_after(sample.tick, state.tick) or
                                          info.source_timestamp < last_stamp):
                    metrics[2] += 1
                    continue

                imu = sample.imu_state
                motors = sample.motor_state[:JOINT_COUNT]
                values = (*(motor.q for motor in motors), *(motor.dq for motor in motors),
                          *imu.quaternion, *imu.gyroscope, *imu.accelerometer)
                quat_norm_squared = sum(value * value for value in imu.quaternion)
                if not all(isfinite(value) for value in values) or not .8 <= quat_norm_squared <= 1.2:
                    metrics[2] += 1
                    continue
                if status.value == 2 and arrival:
                    metrics[13] = max(metrics[13], 1000. * (observed - arrival))
                state, arrival = sample, observed
                last_source, last_stamp = info.publication_handle, info.source_timestamp
                recent.append((sample.tick, arrival))
                metrics[0] += 1
                if not fault.value:
                    metrics[10] = state.mode_machine

                lock = feedback.get_lock()
                if lock.acquire(False):
                    try:
                        feedback.get_obj()[:] = (arrival, state.tick, state.mode_machine, *values)
                    finally:
                        lock.release()

            lock = target_data.get_lock()
            if lock.acquire(False):
                try:
                    candidate = tuple(target_data.get_obj()[:])
                finally:
                    lock.release()
                if candidate[0] and (target is None or candidate[0] > target[0]):
                    if (int(candidate[2]), candidate[1]) in recent:
                        target = candidate
                        command = None

            now = time.perf_counter()
            if not receive_only and status.value == 0 and arm.is_set():
                status.value = 1
                arm_deadline = now + 2.
            if status.value in (1, 2) and now >= endpoint_check_at:
                endpoint_check_at = now + .02
                if (len(dds.reader.get_matched_publications()) > 1 or
                        any(handle != own_writer for handle in
                            dds.command_observer.get_matched_publications())):
                    fault.value = 5
            if status.value == 1 and state is not None and state.mode_machine != MODE_MACHINE:
                fault.value = fault.value or 8
            if status.value in (1, 2) and state is not None and state.mode_pr != MODE_PR:
                fault.value = fault.value or 9
            if status.value == 1 and interface_ip != LOOPBACK_IP and now >= standby_deadline.value:
                fault.value = fault.value or _RATE_EXPIRED
            if status.value == 1 and not fault.value:
                if not owned:
                    outcome = mode_check.poll()
                    if outcome is False:
                        fault.value = 5
                    owned = outcome is True
                if now > arm_deadline:
                    fault.value = 7 if owned else 5
                elif (owned and state is not None and target is not None and
                      now - arrival <= STALE_FEEDBACK and now - target[1] <= STALE_FEEDBACK and
                      now - target[0] <= STALE_TARGET and
                      len(dds.reader.get_matched_publications()) == 1 and
                      len(dds.writer.get_matched_subscriptions()) > 1):
                    motor_mode = state.mode_machine
                    status.value = 2

            if status.value == 2 and not fault.value:
                now = time.perf_counter()
                target_age = now - min(target[0], target[1])
                if motor_mode != state.mode_machine:
                    fault.value = 3
                elif now - arrival > STALE_FEEDBACK:
                    fault.value = 1
                    metrics[9] = 1000. * (now - arrival)
                elif target_age > STALE_TARGET:
                    fault.value = 2
                    metrics[9] = 1000. * target_age
                else:
                    if command is None:
                        command = _command(target[3:], kp, kd, motor_mode, crc)
                    stamp = time.perf_counter()
                    count = int(metrics[3])
                    if not count and interface_ip != LOOPBACK_IP and stamp >= standby_deadline.value:
                        fault.value = _RATE_EXPIRED
                    else:
                        dds.writer.write(command)
                        if count:
                            intervals[(count - 1) % _INTERVAL_CAPACITY] = 1000. * (stamp - metrics[7])
                        else:
                            metrics[6] = stamp
                        metrics[7] = stamp
                        metrics[3] = count + 1

            if fault.value and status.value != 3:
                if (status.value == 2 and metrics[3] and fault.value in (1, 2) and not metrics[4] and
                        state.mode_machine == motor_mode):
                    damping = _command(_ZEROS, _ZEROS, (DAMPING_GAIN,) * JOINT_COUNT, motor_mode, crc)
                    dds.writer.write(damping)
                    metrics[4] += 1
                metrics[8] = time.perf_counter()
                metrics[14] = loop_ms
                status.value = 3

            steps = max(1, int((time.perf_counter() - deadline) / PERIOD) + 1)
            if status.value == 2:
                metrics[5] += steps - 1
            deadline += steps * PERIOD
            wait_until(deadline)

        if status.value == 0:
            status.value = 5
    except Exception:
        fault.value = 6
        status.value = 3
        ready.set()
        raise
