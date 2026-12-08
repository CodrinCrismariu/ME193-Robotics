"""Use measured G1 joint and IMU feedback with the classroom SONIC policy."""
from collections import deque
from types import SimpleNamespace
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from motion.sonic import FPS, G1Decoder, KD, KP, LIMIT, REST


ENGAGEMENT_SECONDS = .8
RATE_CHECK_INTERVALS = 10 * FPS


class StandbyCadence:
    """Count consecutive physical policy frames that finished in their 20 ms slots."""
    def __init__(self):
        self.finished = deque(maxlen=RATE_CHECK_INTERVALS + 1)
        self.reset("Waiting for fresh physical feedback")

    def reset(self, reason):
        self.finished.clear()
        self.last_slot = self.last_tick = None
        self.reason = reason

    def record(self, slot, finished, tick):
        if not slot <= finished < slot + 1 / FPS:
            self.reset("Missed a policy deadline")
            return
        if self.last_slot is not None and abs(slot - self.last_slot - 1 / FPS) > 1e-6:
            self.reset("Policy clock skipped a slot")
        self.finished.append(finished)
        self.last_slot, self.last_tick = slot, tick
        self.reason = None

    def status(self):
        times = tuple(self.finished)
        hz = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else None
        return dict(passed=time.perf_counter() < self.valid_until(),
                    completed_frames=len(times), required_frames=RATE_CHECK_INTERVALS + 1,
                    target_hz=FPS, measured_hz=round(hz, 3) if hz is not None else None,
                    reason=self.reason)

    def valid_until(self):
        slot = self.last_slot
        if slot is None or len(self.finished) < RATE_CHECK_INTERVALS + 1:
            return 0.
        return slot + 2 / FPS


class G1FeedbackPlant:
    """Present G1 feedback to the classroom without integrating a local plant."""
    requires_output_arm = True

    def __init__(self, interface_ip, *, wire=None):
        from professor_action.g1_wire import G1Wire, LOOPBACK_IP, STALE_FEEDBACK

        self.wire = G1Wire(interface_ip, KP, KD) if wire is None else wire
        self.stale_feedback = STALE_FEEDBACK
        # The observer and reference code use a free-base MuJoCo pose. The
        # translation is a nominal origin for those consumers, never feedback.
        self.data = SimpleNamespace(
            qpos=np.r_[[0., 0., .789, 1., 0., 0., 0.], REST],
            qvel=np.zeros(35),
        )
        self.feedback = None
        self.policy = None
        self.target_limits = None
        self.engagement_pose = None
        self.engagement_start = None
        self.engaged = False
        self.output_inhibited = threading.Event()
        self.disarm_reason = None
        self.policy_fault = None
        self.standby_cadence = None if interface_ip == LOOPBACK_IP else StandbyCadence()

    def bind_decoder(self, decoder, joint_limits):
        self.policy = G1Decoder(decoder)
        if self.standby_cadence is not None:
            self.standby_policy = G1Decoder(decoder)
        # SONIC can target past a joint's travel to produce near-limit effort.
        # Permit the extra displacement corresponding to the modeled torque cap.
        self.target_limits = joint_limits + (LIMIT / KP)[:, None] * [-1., 1.]

    def open(self):
        self.wire.start()

    def close(self):
        self.wire.close()

    def fresh(self):
        return (self.feedback is not None and
                time.perf_counter() - self.feedback.received_at < self.stale_feedback)

    def poll(self, _now):
        feedback = self.wire.get_state()
        if feedback is not None and (
            self.feedback is None or feedback.received_at > self.feedback.received_at
        ):
            self.feedback = feedback
            self.data.qpos[3:7] = feedback.quaternion
            self.data.qpos[7:] = feedback.q
            self.data.qvel[3:6] = feedback.gyroscope
            self.data.qvel[6:] = feedback.dq
            if self.fresh() and self.wire.status()["state"] == "pending":
                self.stage_engagement()
        fresh = self.fresh()
        if not fresh and self.standby_cadence is not None:
            self.standby_cadence.reset("Waiting for fresh physical feedback")
            self.wire.set_standby_deadline(0.)
        return fresh

    def orientation(self):
        return Rotation.from_quat(self.data.qpos[[4, 5, 6, 3]]).as_matrix()

    def check_standby_frame(self, reference, encoder, slot):
        cadence = self.standby_cadence
        if cadence is None:
            return
        self._measure_standby_frame(cadence, reference, encoder, slot)
        self.wire.set_standby_deadline(cadence.valid_until())

    def _measure_standby_frame(self, cadence, reference, encoder, slot):
        from professor_action.g1_wire import MODE_MACHINE
        if self.feedback.mode_machine != MODE_MACHINE:
            cadence.reset("Unsupported physical G1 configuration")
            return
        if self.feedback.tick == cadence.last_tick:
            cadence.reset("No new feedback tick for this policy frame")
            return
        orientation = self.orientation()
        inputs = self.data.qpos[7:], self.data.qvel[6:], self.data.qvel[3:6], orientation
        if not cadence.finished:
            self.standby_policy.seed(*inputs)
        token = reference.token(0, orientation, encoder)
        target = self.standby_policy.target(token, *inputs)
        if not self.fresh() or not self.valid_target(target):
            cadence.reset("Feedback expired or target exceeded policy bounds")
            return
        # Discard the target. Only explicit arming can stage a wire target.
        cadence.record(slot, time.perf_counter(), self.feedback.tick)

    def arm(self):
        self.poll(None)
        if not self.fresh():
            raise RuntimeError("G1 joint and IMU feedback is unavailable")
        status = self.wire.status()
        if status.get("receive_only"):
            raise RuntimeError("Receive-only session has no motor publisher")
        if status["state"] != "idle":
            raise RuntimeError("G1 output cannot arm from its current state")
        if self.standby_cadence is not None and not self.standby_cadence.status()["passed"]:
            raise RuntimeError("Physical SONIC has not sustained 50 Hz for 10 seconds on fresh G1 feedback")
        if not self.stage_engagement():
            raise RuntimeError("G1 could not stage the measured position")
        self.wire.arm()

    def stage_engagement(self):
        if self.output_inhibited.is_set():
            return False
        measured = self.data.qpos[7:].copy()
        if not self.valid_target(measured):
            raise RuntimeError("Measured G1 position exceeds the engagement bounds")
        if not self.wire.set_target(measured, self.feedback):
            return False
        self.engagement_pose = measured
        self.policy.seed(measured, self.data.qvel[6:], self.data.qvel[3:6], self.orientation())
        return True

    def disarm(self, reason):
        self.output_inhibited.set()
        self.wire.disarm()
        self.disarm_reason = reason
        self.engaged = False

    def controlling(self):
        return not self.output_inhibited.is_set() and self.wire.status()["state"] == "armed"

    def ready(self):
        return self.engaged and self.fresh() and self.controlling()

    def valid_target(self, target):
        lower, upper = self.target_limits.T
        return (target.shape == REST.shape and np.isfinite(target).all() and
                (target >= lower).all() and (target <= upper).all())

    def step(self, token, *, started_at):
        if not self.controlling() or not self.fresh():
            return False
        if self.engagement_start is None:
            self.engagement_start = started_at
        target = self.policy.target(token, self.data.qpos[7:], self.data.qvel[6:],
                                    self.data.qvel[3:6], self.orientation())
        if not self.valid_target(target):
            self.policy_fault = "invalid_policy_target"
            raise RuntimeError("SONIC position targets exceed the G1 policy bounds")
        if not self.engaged:
            fraction = min((started_at - self.engagement_start) / ENGAGEMENT_SECONDS, 1.)
            weight = fraction**3 * (10 + fraction * (-15 + 6 * fraction))
            target = self.engagement_pose + weight * (target - self.engagement_pose)
        if self.output_inhibited.is_set() or not self.wire.set_target(
            target, self.feedback, started_at=started_at
        ):
            return False
        if not self.engaged:
            self.engaged = fraction >= 1.
        return True

    def status(self):
        status = self.wire.status()
        feedback = self.feedback
        age = time.perf_counter() - feedback.received_at if feedback is not None else None
        fresh = age is not None and age < self.stale_feedback
        yaw = tilt = None
        if fresh:
            orientation = Rotation.from_quat(feedback.quaternion, scalar_first=True).as_matrix()
            yaw = float(np.rad2deg(np.arctan2(orientation[1, 0], orientation[0, 0])))
            tilt = float(np.rad2deg(np.arccos(np.clip(orientation[2, 2], -1, 1))))
        armed = status["state"] == "armed" and not self.output_inhibited.is_set()
        return dict(status, feedback_ready=fresh, armed=armed, engaged=self.engaged and fresh and armed,
                    standby_rate=self.standby_cadence.status() if self.standby_cadence is not None else None,
                    mode_machine=feedback.mode_machine if fresh else None, heading_deg=yaw, base_tilt_deg=tilt,
                    feedback_age_ms=1000 * age if age is not None else None,
                    disarm_reason=self.disarm_reason, policy_fault=self.policy_fault, root_translation_available=False)
