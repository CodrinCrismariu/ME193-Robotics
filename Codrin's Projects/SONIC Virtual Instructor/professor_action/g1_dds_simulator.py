"""MuJoCo G1 plant for the local Unitree HG DDS interface."""

import argparse
from collections import Counter, deque
import gc
import json
import math
from pathlib import Path
import signal
import socket
import struct
import sys
import threading
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from professor_action.g1_wire import (
    FastCRC, JOINT_COUNT, LowCmd_, MODE_PR, PERIOD, STALE_FEEDBACK, dds_scheduling, new_imu, new_state,
    open_dds, wait_until,
)
from motion.sonic import ASSETS, REST
from professor_action.sim_scene import PACKET
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from unitree_sdk2py.comm.motion_switcher.motion_switcher_api import (
    MOTION_SWITCHER_API_ID_CHECK_MODE, MOTION_SWITCHER_SERVICE_NAME,
)
from unitree_sdk2py.idl.unitree_api.msg.dds_ import (
    Request_, Response_, ResponseHeader_, ResponseStatus_,
)


LOOPBACK = "127.0.0.1"
MODE_MACHINE = 5  # Unitree's G1 29-DoF example.
MOTOR_ENABLE = 1
COMMAND_TIMEOUT_S = 0.050
MAX_PHYSICS_STEPS_PER_CYCLE = 4
POSE_PERIOD_S = 0.020
MAX_CONTROL_BACKLOG_STEPS = round(POSE_PERIOD_S / PERIOD)
REST_HEIGHT = 0.7568  # Neutral sole contacts with 0.2 mm of contact compliance.
SCENE = ASSETS / "robot/scene.xml"


def use_fast_feedback_serialization(state):
    """Reuse the vendor-encoded layout for this simulator's fixed LowState fields."""
    # Only tick, the pelvis IMU, the 29 motor readings and CRC change in run().
    # DDS still selects the representation and publishes the packet. Use the
    # original serializer for any representation we cannot verify byte for byte.
    original = state.serialize
    fixture = new_state()
    fixture.mode_pr, fixture.mode_machine = state.mode_pr, state.mode_machine
    fixture.tick, fixture.crc = 0x12563478, 0x13794568
    imu = fixture.imu_state
    imu.quaternion, imu.gyroscope = [1., .125, .25, .5], [1., 2., 3.]
    imu.accelerometer, imu.rpy, imu.temperature = [4., 5., 6.], [7., 8., 9.], 25
    for i, motor in enumerate(fixture.motor_state[:JOINT_COUNT]):
        motor.mode = 0xab
        motor.q, motor.dq, motor.ddq, motor.tau_est = i + .125, -i - .25, i + .5, -i - .75

    uint = struct.Struct("<I")
    imu_values = struct.Struct("<13fh")
    motor_values = struct.Struct("<4f")
    layouts = {}

    def encode(sample, layout):
        packet, tick_at, imu_at, crc_at, motors = layout
        uint.pack_into(packet, tick_at, sample.tick)
        imu = sample.imu_state
        imu_values.pack_into(packet, imu_at, *imu.quaternion, *imu.gyroscope,
                             *imu.accelerometer, *imu.rpy, imu.temperature)
        for motor, (mode_at, q_at) in zip(sample.motor_state, motors):
            packet[mode_at] = motor.mode
            motor_values.pack_into(packet, q_at, motor.q, motor.dq, motor.ddq, motor.tau_est)
        uint.pack_into(packet, crc_at, sample.crc)
        return bytes(packet)

    for version in (None, False, True):
        expected = fixture.serialize(use_version_2=version)
        mode_offsets = [i for i, byte in enumerate(expected) if byte == 0xab]
        q_offsets = [expected.find(motor_values.pack(m.q, m.dq, m.ddq, m.tau_est))
                     for m in fixture.motor_state[:JOINT_COUNT]]
        tick_at = expected.find(uint.pack(fixture.tick))
        crc_at = expected.find(uint.pack(fixture.crc))
        imu_at = expected.find(imu_values.pack(*imu.quaternion, *imu.gyroscope, *imu.accelerometer,
                                               *imu.rpy, imu.temperature))
        if len(mode_offsets) != JOINT_COUNT or min(tick_at, crc_at, imu_at, *q_offsets) < 0:
            continue
        layout = (bytearray(original(use_version_2=version)), tick_at, imu_at, crc_at,
                  tuple(zip(mode_offsets, q_offsets)))
        if encode(fixture, layout) == expected:
            layouts[version] = layout

    def serialize(*, use_version_2=None):
        if use_version_2 in layouts:
            return encode(state, layouts[use_version_2])
        return original(use_version_2=use_version_2)

    state.serialize = serialize


def load_model():
    """Add the pelvis IMU and an optional startup support to the project scene."""
    scene = ET.parse(SCENE).getroot()
    scene.find("compiler").set("meshdir", SCENE.parent.joinpath("meshes").as_posix())
    scene.find("option").set("timestep", str(PERIOD))
    pelvis = scene.find("./worldbody/body[@name='pelvis']")
    pelvis.set("pos", f"0 0 {REST_HEIGHT}")
    ET.SubElement(pelvis, "site", name="pelvis_imu", size="0.01")
    sensors = scene.find("sensor")
    ET.SubElement(sensors, "gyro", name="pelvis_gyro", site="pelvis_imu")
    ET.SubElement(sensors, "accelerometer", name="pelvis_accel", site="pelvis_imu")
    equality = scene.find("equality")
    if equality is None:
        equality = ET.SubElement(scene, "equality")
    ET.SubElement(equality, "weld", name="startup_support", body1="pelvis")
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))


class MotionModeResponder:
    """Report the simulator has no separate high-level motion owner."""

    def __init__(self, participant):
        topic = f"rt/api/{MOTION_SWITCHER_SERVICE_NAME}"
        self.reader = DataReader(participant, Topic(participant, f"{topic}/request", Request_))
        self.writer = DataWriter(participant, Topic(participant, f"{topic}/response", Response_))
        self.responses = 0

    def poll(self):
        for request in self.reader.take(8):
            if not isinstance(request, Request_):
                continue
            if request.header.identity.api_id != MOTION_SWITCHER_API_ID_CHECK_MODE:
                continue
            if request.header.policy.noreply:
                continue
            header = ResponseHeader_(request.header.identity, ResponseStatus_(0))
            self.writer.write(Response_(header, '{"name":"","form":""}', []))
            self.responses += 1


class Plant:
    def __init__(self, support_seconds):
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        self.support_id = self.model.equality("startup_support").id
        self.floor_id = self.model.geom("floor").id
        self.soles = []
        self.foot_index = {}
        self.contact_force = np.zeros(6)
        for side in ("left", "right"):
            body = self.model.body(side + "_ankle_roll_link").id
            ids = np.flatnonzero((self.model.geom_bodyid == body) &
                                 (self.model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
            self.foot_index.update({int(i): len(self.soles) for i in ids})
            self.soles.append(ids)
        self.support_seconds = support_seconds
        self.data.qpos[2] = REST_HEIGHT
        self.data.qpos[7:] = REST
        mujoco.mj_forward(self.model, self.data)

        # The project scene uses Unitree's PR ordering and direct-drive joint motors.
        joint_ids = self.model.actuator_trnid[:, 0]
        if (self.model.nu != JOINT_COUNT
                or not np.array_equal(self.model.jnt_qposadr[joint_ids], np.arange(7, 7 + JOINT_COUNT))
                or not np.array_equal(self.model.jnt_dofadr[joint_ids], np.arange(6, 6 + JOINT_COUNT))
                or not np.all(self.model.jnt_actfrclimited[joint_ids])):
            raise ValueError("The MuJoCo scene does not match the Unitree G1 PR actuator layout")
        self.torque_low, self.torque_high = self.model.jnt_actfrcrange[joint_ids].T.copy()
        self.q = self.data.qpos[7:]
        self.dq = self.data.qvel[6:]
        self.ddq = self.data.qacc[6:]
        self.tau = self.data.actuator_force
        self.imu = [
            (self.data.body("pelvis").xquat, self.data.sensor("pelvis_gyro").data,
             self.data.sensor("pelvis_accel").data),
            (self.data.body("torso_link").xquat,
             self.data.sensor("imu-angular-velocity").data,
             self.data.sensor("imu-linear-acceleration").data),
        ]
        self.left_wrist = self.data.body("left_wrist_yaw_link").xpos
        self.left_shoulder = self.data.body("left_shoulder_pitch_link").xpos
        self.right_wrist = self.data.body("right_wrist_yaw_link").xpos
        self.right_shoulder = self.data.body("right_shoulder_pitch_link").xpos

        self.first_enabled_at = None
        self.last_command_at = None
        self.mode = np.zeros(JOINT_COUNT, dtype=np.uint8)
        self.command = np.zeros((5, JOINT_COUNT), dtype=np.float64)
        self.command_timeouts = 0
        self.steps = 0
        self.discarded_wall_steps = 0
        self.max_backlog_s = 0.
        self.max_physics_lag_s = 0.0

    def apply(self, command, now):
        """Accept complete wire packets and update all PR actuator targets together."""
        if command.mode_pr != MODE_PR:
            return "unsupported_mode_pr"
        if command.mode_machine != MODE_MACHINE:
            return "wrong_mode_machine"
        motors = command.motor_cmd[:JOINT_COUNT]
        modes = np.asarray([motor.mode for motor in motors], dtype=np.uint8)
        if np.any(modes > MOTOR_ENABLE):
            return "unsupported_motor_mode"

        fields = np.asarray(
            [(motor.q, motor.dq, motor.kp, motor.kd, motor.tau) for motor in motors],
            dtype=np.float64,
        ).T
        if not np.isfinite(fields).all() or np.any(fields[2:4, modes == MOTOR_ENABLE] < 0):
            return "invalid_motor_command"
        self.command[:] = fields
        self.mode[:] = modes
        self.last_command_at = now
        if not self.mode.any():
            return "disabled"
        if self.first_enabled_at is None:
            self.first_enabled_at = now
        enabled = modes == MOTOR_ENABLE
        velocity, kp, kd, effort = fields[1:, enabled]
        if kp.any() or effort.any() or (kd * velocity).any():
            return "active"
        return "damping" if kd.any() else "coasting"

    def advance(self, now):
        if self.first_enabled_at is None:
            return
        if self.last_command_at is not None and now - self.last_command_at >= COMMAND_TIMEOUT_S:
            self.mode.fill(0)
            self.command.fill(0)
            self.last_command_at = None
            self.command_timeouts += 1

        self.data.eq_active[self.support_id] = now - self.first_enabled_at < self.support_seconds
        # A current command cannot describe a long interval in the past.
        # Allow short catch-up; account for overload as lost wall time instead
        # of replaying seconds of dynamics under the newest 50 Hz policy target.
        requested_steps = math.floor((now - self.first_enabled_at) / PERIOD) + 1
        due = max(0, requested_steps - self.steps - self.discarded_wall_steps)
        self.max_backlog_s = max(self.max_backlog_s, due * PERIOD)
        if due > MAX_CONTROL_BACKLOG_STEPS:
            self.discarded_wall_steps += due - MAX_PHYSICS_STEPS_PER_CYCLE
            due = MAX_PHYSICS_STEPS_PER_CYCLE
        count = min(due, MAX_PHYSICS_STEPS_PER_CYCLE)
        self.max_physics_lag_s = max(self.max_physics_lag_s, (due - count) * PERIOD)
        q, dq, kp, kd, tau = self.command
        for _ in range(count):
            effort = tau + kp * (q - self.q) + kd * (dq - self.dq)
            self.data.ctrl[:] = np.clip(effort, self.torque_low, self.torque_high) * self.mode
            mujoco.mj_step(self.model, self.data)
        if count:
            # Refresh measurements at the integrated q/dq, including the site accelerations.
            mujoco.mj_forward(self.model, self.data)
            self.steps += count

    def feedback(self, state, torso, tick):
        state.tick = tick
        for packet, (quat, gyro, accel) in zip((state.imu_state, torso), self.imu):
            packet.quaternion = quat.tolist()
            packet.gyroscope = gyro.tolist()
            packet.accelerometer = accel.tolist()
            packet.rpy = Rotation.from_quat(quat, scalar_first=True).as_euler("xyz").tolist()
            packet.temperature = 25
        for i, motor in enumerate(state.motor_state[:JOINT_COUNT]):
            motor.mode = int(self.mode[i])
            motor.q = float(self.q[i])
            motor.dq = float(self.dq[i])
            motor.ddq = float(self.ddq[i])
            motor.tau_est = float(self.tau[i])

    def pose_metrics(self):
        x, y = self.data.qpos[4:6]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x*x + y*y)))))
        return (
            float(self.data.qpos[2]), tilt,
            float(self.left_wrist[2] - self.left_shoulder[2]),
            float(self.right_wrist[2] - self.right_shoulder[2]),
        )

    def scene_packet(self):
        floor_z = self.data.geom_xpos[self.floor_id, 2]
        gaps = [float(np.min(self.data.geom_xpos[ids, 2] - self.model.geom_size[ids, 0]) - floor_z)
                for ids in self.soles]
        forces = [0., 0.]
        for index, contact in enumerate(self.data.contact):
            a, b = contact.geom
            foot = self.foot_index.get(b if a == self.floor_id else a) if self.floor_id in (a, b) else None
            if foot is not None and contact.efc_address >= 0:
                mujoco.mj_contactForce(self.model, self.data, index, self.contact_force)
                forces[foot] += self.contact_force[0]
        return PACKET.pack(time.perf_counter(), *self.data.qpos, bool(self.data.eq_active[self.support_id]),
                           *gaps, *forces)


class Cadence:
    def __init__(self):
        self.first = None
        self.last = None
        self.count = 0
        self.max_interval_ms = 0.0
        self.max_interval_end_s = None
        self.watchdog_length_gaps = 0
        self.recent_intervals = deque(maxlen=10_000)

    def add(self, now):
        if self.first is None:
            self.first = now
        else:
            interval = 1000 * (now - self.last)
            self.recent_intervals.append(interval)
            if interval > self.max_interval_ms:
                self.max_interval_ms = interval
                self.max_interval_end_s = now
            if interval > 1000 * STALE_FEEDBACK:
                self.watchdog_length_gaps += 1
        self.last = now
        self.count += 1

    def report(self):
        result = {"count": self.count}
        if self.count > 1:
            result.update(
                first_elapsed_s=self.first, last_elapsed_s=self.last,
                mean_hz=(self.count - 1) / (self.last - self.first),
                worst_interval_ms=self.max_interval_ms,
                worst_interval_end_elapsed_s=self.max_interval_end_s,
                intervals_over_50ms=self.watchdog_length_gaps,
                median_recent_interval_ms=float(np.median(self.recent_intervals)),
                p95_recent_interval_ms=float(np.percentile(self.recent_intervals, 95)),
                recent_intervals=len(self.recent_intervals),
            )
        return result


class Capture:
    def __init__(self, trace):
        self.trace = trace
        self.feedback = Cadence()
        self.commands = Cadence()
        self.commands_by_kind = Counter()
        self.rejected = Counter()
        self.poses = []
        self.command_timing = []
        self.bounds = {}
        self.driven_bounds = {}
        self.command_kind = None
        self.first_enabled_elapsed = None
        self.last_pose = -POSE_PERIOD_S
        self.metrics = (
            "pelvis_height_m", "base_tilt_deg",
            "left_wrist_above_shoulder_m", "right_wrist_above_shoulder_m",
        )

    def observe(self, elapsed, plant):
        if elapsed - self.last_pose < POSE_PERIOD_S:
            return
        self.last_pose += POSE_PERIOD_S
        if self.last_pose < elapsed - POSE_PERIOD_S:
            self.last_pose = elapsed
        values = plant.pose_metrics()
        for name, value in zip(self.metrics, values):
            low, high = self.bounds.get(name, (value, value))
            self.bounds[name] = (min(value, low), max(value, high))
            if self.command_kind == "active" and plant.last_command_at is not None:
                low, high = self.driven_bounds.get(name, (value, value))
                self.driven_bounds[name] = (min(value, low), max(value, high))
        if self.trace:
            self.poses.append((
                elapsed, plant.data.qpos.astype(np.float32), plant.dq.astype(np.float32),
                plant.tau.astype(np.float32), values, plant.command.astype(np.float32),
                plant.mode.copy(), bool(plant.data.eq_active[plant.support_id]), plant.data.time,
            ))

    def accepted(self, sample, kind, elapsed, phase):
        self.command_kind = kind
        self.commands.add(elapsed)
        self.commands_by_kind[f"{phase}:{kind}"] += 1
        if self.trace:
            self.command_timing.append((elapsed, sample.sample_info.source_timestamp, kind, phase))

    def save(self, plant, epoch, elapsed, gap, missed_ticks, mode_responses, summary_path):
        first = self.first_enabled_elapsed
        active_wall_s = max(0.0, elapsed - first) if first is not None else 0.0
        result = dict(
            domain=0, interface=LOOPBACK, mode_machine=MODE_MACHINE, mode_pr=MODE_PR,
            start_wall_time_s=epoch, elapsed_s=elapsed,
            first_enabled_command_elapsed_s=first,
            feedback_gap={"start_s": gap[0], "end_s": gap[1]} if gap else None,
            feedback=self.feedback.report(), commands=self.commands.report(),
            accepted_commands=dict(self.commands_by_kind), rejected_commands=dict(self.rejected),
            physics_steps=plant.steps, simulated_seconds=plant.data.time,
            discarded_wall_seconds=plant.discarded_wall_steps * PERIOD,
            peak_backlog_before_step_ms=1000 * plant.max_backlog_s,
            active_wall_seconds=active_wall_s,
            simulated_seconds_per_wall_second=plant.data.time / active_wall_s if active_wall_s else None,
            final_physics_lag_ms=1000 * max(0.0, active_wall_s - plant.data.time),
            max_physics_lag_after_catchup_ms=1000 * plant.max_physics_lag_s,
            model_timestep_ms=1000 * plant.model.opt.timestep, skipped_schedule_ticks=missed_ticks,
            command_timeouts=plant.command_timeouts, startup_support_seconds=plant.support_seconds,
            motion_switcher_check_mode_responses=mode_responses,
            pose_bounds={name: {"min": bounds[0], "max": bounds[1]} for name, bounds in self.bounds.items()},
            driven_pose_bounds={name: {"min": bounds[0], "max": bounds[1]}
                                for name, bounds in self.driven_bounds.items()},
            physics_warnings={
                kind.name: int(plant.data.warning[int(kind)].number)
                for kind in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                             mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL)
            },
        )
        if self.trace:
            self.trace.parent.mkdir(parents=True, exist_ok=True)
            time_s, qpos, dq, tau, metrics, controls, mode, supported, sim_time = zip(*self.poses)
            command_times = np.array(self.command_timing, dtype=[
                ("elapsed_s", "f8"), ("dds_source_timestamp_ns", "i8"),
                ("kind", "U8"), ("phase", "U10"),
            ])
            np.savez(
                self.trace, qpos=np.asarray(qpos), dq=np.asarray(dq), tau_est=np.asarray(tau),
                elapsed_s=np.asarray(time_s), wall_time_s=np.asarray(time_s) + epoch,
                simulated_time_s=np.asarray(sim_time),
                controls=np.asarray(controls), control_fields=np.array(["q", "dq", "kp", "kd", "tau"]),
                motor_mode=np.asarray(mode), startup_support=np.asarray(supported),
                commands=command_times, **dict(zip(self.metrics, np.asarray(metrics).T)),
            )
            result["trace"] = str(self.trace)
        serialized = json.dumps(result, indent=2)
        if summary_path:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(serialized + "\n", encoding="utf-8")
        print(serialized, flush=True)


@dds_scheduling()
def run(args):
    plant = Plant(args.support_seconds)
    scene = None
    if args.scene_port:
        scene = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        scene.setblocking(False)
    next_scene = 0.
    capture = Capture(args.trace)
    dds = open_dds(LOOPBACK, controller=False)
    crc = FastCRC()
    mode_responder = MotionModeResponder(dds.participant)
    state = new_state()
    state.mode_pr = MODE_PR
    state.mode_machine = MODE_MACHINE
    use_fast_feedback_serialization(state)
    torso = new_imu()
    gap = None
    if args.feedback_gap:
        gap_start, gap_duration = args.feedback_gap
        gap = gap_start, gap_start + gap_duration

    stopped = threading.Event()

    def stop(signum, frame):
        stopped.set()

    def watch_stop_file():
        while not stopped.wait(.05):
            if args.stop_file.exists():
                stopped.set()
                return

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    if args.stop_file:
        threading.Thread(target=watch_stop_file, daemon=True).start()
    print("G1 MuJoCo DDS ready on 127.0.0.1 (domain 0)", file=sys.stderr, flush=True)
    # The plant is a separate, disposable process. Collect its setup graph
    # before timekeeping starts so later cyclic collections scan only new work.
    gc.collect()
    gc.freeze()
    epoch = time.time()
    start = time.perf_counter()
    deadline = start
    missed_ticks = 0
    next_mode_check = start
    capture.observe(0.0, plant)
    try:
        while not stopped.is_set():
            now = time.perf_counter()
            elapsed = now - start
            if args.duration is not None and elapsed >= args.duration:
                break
            if now >= next_mode_check:
                mode_responder.poll()
                next_mode_check = now + POSE_PERIOD_S
            phase = "normal"
            if gap:
                if gap[0] <= elapsed < gap[1]:
                    phase = "during_gap"
                elif elapsed >= gap[1]:
                    phase = "after_gap"
            for sample in dds.reader.take(64):
                if not isinstance(sample, LowCmd_):
                    continue
                if crc.Crc(sample) != sample.crc:
                    capture.rejected["invalid_crc"] += 1
                    continue
                received_at = time.perf_counter()
                kind = plant.apply(sample, received_at)
                if kind not in ("active", "damping", "coasting", "disabled"):
                    capture.rejected[kind] += 1
                    continue
                capture.accepted(sample, kind, received_at - start, phase)
                if capture.first_enabled_elapsed is None and plant.first_enabled_at is not None:
                    capture.first_enabled_elapsed = plant.first_enabled_at - start

            plant.advance(time.perf_counter())
            if phase != "during_gap":
                plant.feedback(state, torso, (int(elapsed * 1000) + 1) & 0xffffffff)
                state.crc = crc.Crc(state)
                dds.writer.write(state)
                capture.feedback.add(time.perf_counter() - start)
                dds.imu_writer.write(torso)
            capture.observe(elapsed, plant)
            if scene is not None and elapsed >= next_scene:
                next_scene = elapsed + POSE_PERIOD_S
                try:
                    scene.sendto(plant.scene_packet(), (LOOPBACK, args.scene_port))
                except (BlockingIOError, ConnectionResetError):
                    pass

            deadline += PERIOD
            slack = deadline - time.perf_counter()
            if slack <= 0:
                skipped = int(-slack / PERIOD) + 1
                missed_ticks += skipped
                deadline += skipped * PERIOD
            wait_until(deadline)
    finally:
        stopped.set()
        if scene is not None:
            scene.close()
        capture.save(plant, epoch, time.perf_counter() - start, gap, missed_ticks,
                     mode_responder.responses, args.summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, help="Run time in seconds, or run until interrupted")
    parser.add_argument("--trace", type=Path, help="Write the measured pose and received commands to an .npz file")
    parser.add_argument("--summary", type=Path, help="Write the JSON summary to a file as well as stdout")
    parser.add_argument("--scene-port", type=int, help="Local read-only scene receiver")
    parser.add_argument("--stop-file", type=Path, help="Finish the run when this path exists")
    parser.add_argument("--feedback-gap", type=float, nargs=2, metavar=("START_S", "DURATION_S"),
                        help="Pause both DDS feedback streams once at the specified elapsed time")
    parser.add_argument("--support-seconds", type=float, default=0.0,
                        help="Hold the base with a weld for this long after the first enabled command")
    args = parser.parse_args()
    if args.scene_port is not None and not 1 <= args.scene_port <= 65535:
        parser.error("Invalid scene receiver port")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be positive")
    if not math.isfinite(args.support_seconds) or args.support_seconds < 0:
        parser.error("--support-seconds must be nonnegative")
    if args.feedback_gap:
        start, duration = args.feedback_gap
        if not (math.isfinite(start) and math.isfinite(duration) and start >= 0 and duration > 0):
            parser.error("--feedback-gap needs a nonnegative start and a positive duration")
    if args.trace and args.trace.suffix.lower() != ".npz":
        parser.error("--trace requires an .npz path")
    run(args)


if __name__ == "__main__":
    main()
