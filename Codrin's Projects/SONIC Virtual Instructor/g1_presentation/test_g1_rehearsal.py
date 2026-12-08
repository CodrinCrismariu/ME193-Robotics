"""Loopback feedback fidelity and rehearsal recovery boundaries."""
import http.client
from http.server import HTTPServer
import json
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from professor_action import g1_session
from professor_action.g1_feedback_plant import G1FeedbackPlant, RATE_CHECK_INTERVALS, StandbyCadence
from professor_action.rehearsal_session import ClassroomMotors
from professor_action.sim_scene import PACKET
from professor_action.g1_wire import G1Wire, new_command, open_dds
from motion.sonic import FPS, KD, KP, REST
from professor_action.kimodo_bridge import Simulation
from professor_action.g1_dds_simulator import (
    FastCRC, JOINT_COUNT, MODE_MACHINE, MAX_PHYSICS_STEPS_PER_CYCLE, PERIOD, Plant, new_state,
    use_fast_feedback_serialization,
)


class PhysicalStandbyRateTest(unittest.TestCase):
    def test_receive_only_creates_no_command_endpoint_and_rejects_output(self):
        module = "professor_action.g1_wire."
        with patch(module + "Domain"), patch(module + "DomainParticipant"), patch(module + "Topic") as topic, \
             patch(module + "DataReader"), patch(module + "DataWriter") as writer:
            endpoints = open_dds("192.0.2.1", receive_only=True)
        self.assertEqual([c.args[1] for c in topic.call_args_list], ["rt/lowstate"])
        writer.assert_not_called()
        self.assertIsNone(endpoints.writer)
        wire = G1Wire("192.0.2.1", KP, KD, receive_only=True)
        with self.assertRaisesRegex(RuntimeError, "no motor publisher"):
            wire.arm()
        with self.assertRaisesRegex(RuntimeError, "cannot stage"):
            wire.set_target(None, None)

    def test_a_late_completion_does_not_extend_the_next_slot_deadline(self):
        check = StandbyCadence()
        for tick in range(RATE_CHECK_INTERVALS + 1):
            slot = 100. + tick / FPS
            check.record(slot, slot + .019, tick)
        with patch("professor_action.g1_feedback_plant.time.perf_counter", return_value=slot + .041):
            self.assertFalse(check.status()["passed"])

    def test_needs_a_current_continuous_window_of_completed_frames(self):
        check = StandbyCadence()
        start = 100.
        for i in range(RATE_CHECK_INTERVALS):
            due = start + i / FPS
            check.record(due, due + .004, i)
        with patch("professor_action.g1_feedback_plant.time.perf_counter", return_value=due + .005):
            self.assertFalse(check.status()["passed"])
        due += 1 / FPS
        check.record(due, due + .004, RATE_CHECK_INTERVALS)
        with patch("professor_action.g1_feedback_plant.time.perf_counter", return_value=due + .006):
            self.assertTrue(check.status()["passed"])
            self.assertEqual(check.status()["measured_hz"], 50.)
        with patch("professor_action.g1_feedback_plant.time.perf_counter", return_value=due + .1):
            self.assertFalse(check.status()["passed"])
        check.record(due + 2 / FPS, due + 2 / FPS + .004, RATE_CHECK_INTERVALS + 1)
        self.assertEqual(len(check.finished), 1)
        check.record(due + 3 / FPS, due + 4 / FPS + .001, RATE_CHECK_INTERVALS + 2)
        self.assertFalse(check.finished)

    def test_fresh_feedback_alone_cannot_arm_or_stage_a_wire_target(self):
        wire = Mock()
        wire.status.return_value = {"state": "idle"}
        plant = G1FeedbackPlant("192.168.123.222", wire=wire)
        with patch.object(plant, "poll"), patch.object(plant, "fresh", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "50 Hz"):
                plant.arm()
        wire.set_target.assert_not_called()
        wire.arm.assert_not_called()

    def test_repeated_feedback_clears_progress_without_writing(self):
        wire = Mock()
        plant = G1FeedbackPlant("192.168.123.222", wire=wire)
        plant.feedback = Mock(tick=20, mode_machine=MODE_MACHINE)
        plant.standby_cadence.record(10., 10.002, 20)
        plant.check_standby_frame(None, None, 10.020)
        self.assertFalse(plant.standby_cadence.finished)
        wire.set_target.assert_not_called()
        wire.arm.assert_not_called()


class LoopbackFeedbackTest(unittest.TestCase):
    def test_both_feet_take_load_after_startup_support_releases(self):
        plant = Plant(.8)
        cmd = new_command()
        cmd.mode_machine = MODE_MACHINE
        for i, motor in enumerate(cmd.motor_cmd[:JOINT_COUNT]):
            motor.mode, motor.q, motor.kp, motor.kd = 1, REST[i], KP[i], KD[i]
        initial = PACKET.unpack(plant.scene_packet())
        self.assertTrue(initial[37])
        self.assertTrue(all(abs(gap) < .001 for gap in initial[38:40]))
        for i in range(511):
            now = 10. + i * PERIOD
            plant.apply(cmd, now)
            plant.advance(now)
        sample = PACKET.unpack(plant.scene_packet())
        np.testing.assert_allclose(sample[1:37], plant.data.qpos)
        self.assertFalse(sample[37])
        self.assertTrue(all(abs(gap) < .003 for gap in sample[38:40]))
        self.assertTrue(all(force > 30. for force in sample[40:]))

    def test_simulator_cannot_replay_a_host_stall_using_the_latest_target(self):
        plant = Plant(.8)
        plant.first_enabled_at = 10.
        plant.advance(10.)
        plant.advance(12.)
        self.assertGreater(plant.discarded_wall_steps * PERIOD, 1.9)
        after_pause = plant.steps
        plant.advance(12.)
        self.assertEqual(plant.steps, after_pause)
        self.assertEqual(after_pause, 1 + MAX_PHYSICS_STEPS_PER_CYCLE)
        plant.advance(12.0021)
        self.assertEqual(plant.steps, after_pause + 1)

    def test_simulated_readings_match_vendor_encoding(self):
        rng = np.random.default_rng(193)
        state = new_state()
        state.mode_machine = MODE_MACHINE
        vendor = state.serialize
        use_fast_feedback_serialization(state)
        crc = FastCRC()
        for frame in range(32):
            for motor in state.motor_state[:JOINT_COUNT]:
                motor.mode = int(rng.integers(2))
                motor.q, motor.dq, motor.ddq, motor.tau_est = rng.normal(size=4)
            imu = state.imu_state
            imu.quaternion, imu.gyroscope, imu.accelerometer, imu.rpy = (
                rng.normal(size=n).tolist() for n in (4, 3, 3, 3)
            )
            imu.temperature = frame - 16
            state.tick = (0xfffffff0 + frame) & 0xffffffff
            state.crc = crc.Crc(state)
            for encoding in (None, False, True):
                with self.subTest(frame=frame, encoding=encoding):
                    self.assertEqual(vendor(use_version_2=encoding), state.serialize(use_version_2=encoding))


class RehearsalRecoveryTest(unittest.TestCase):
    def test_classroom_timeout_replaces_both_endpoints_and_discards_the_old_turn(self):
        sessions = []
        def open_session(stack):
            sim = Mock()
            sim.lock = threading.Lock()
            sim.plans, sim.reset_reports, sim.speech_tracks, sim.retired_speech = {}, {}, {}, []
            sim.live.status.return_value = dict(state="idle", fault=None, engaged=False, feedback_ready=True)
            def arm():
                sim.live.status.return_value.update(state="armed", engaged=True)
            sim.arm_output.side_effect = arm
            stack.callback(sim.close)
            sessions.append(sim)
            return sim
        with self.assertRaises(ValueError):
            ClassroomMotors(dict(name="Ethernet"), open_session, recover_timeouts=True)
        self.assertEqual(len(sessions), 0)
        for fault in ("stale_target", "stale_feedback", "invalid_policy_target"):
            with self.subTest(fault=fault):
                motors = ClassroomMotors(g1_session.resolve_interface("sim"), open_session, recover_timeouts=True)
                try:
                    motors.arm_output()
                    old = motors.current
                    old.plans["interrupted"] = {}
                    if fault == "invalid_policy_target":
                        old.live.status.return_value.update(state="disarmed", fault=None,
                                                           policy_fault=fault, engaged=False)
                    else:
                        old.live.status.return_value.update(state="fault", fault=fault, fault_age_ms=105., engaged=False)
                    until = time.monotonic() + 4
                    while not (motors.generation == 2 and motors.live.status()["engaged"]) and time.monotonic() < until:
                        time.sleep(.05)
                    old.close.assert_called_once()
                    self.assertTrue(motors.live.status()["engaged"])
                    self.assertEqual(motors.last_reset["fault"], fault)
                    self.assertEqual(motors.current.plans, {})
                    self.assertTrue(motors.current.reset_reports["interrupted"]["unconfirmed"])
                    motors.disarm_output()
                    motors.live.status.return_value.update(state="fault", fault=fault, fault_age_ms=105.)
                    time.sleep(.3)
                    self.assertEqual(motors.generation, 2)
                finally:
                    motors.close()

    def test_scoring_a_completed_wave_does_not_hold_the_policy_lock(self):
        sim = object.__new__(Simulation)
        sim.lock = threading.Lock()
        sim.model, sim.preflight, sim.robot, sim.mix_speech = None, True, True, False
        turn = "a" * 32
        sim.plans = {turn: dict(completed=True, actual=[(1., 0, np.zeros(36))],
                                playback_epoch=.5, speech_blend_frames=0, assessment_text="wave",
                                relaxed_recovery=False, goal=None)}
        sim.reset_reports = {}

        def score(*args, **kwargs):
            self.assertTrue(sim.lock.acquire(blocking=False))
            sim.lock.release()
            return dict(event_frame=0, unconfirmed=[])

        with patch("professor_action.kimodo_bridge.assess", side_effect=score) as assess:
            first = sim.status(turn)
            self.assertEqual(first["actual"]["event_from_playback_s"], .5)
            self.assertEqual(sim.status(turn), first)
            assess.assert_called_once()

    def request(self, link, state):
        with HTTPServer(("127.0.0.1", 0), g1_session.session_handler()) as server:
            server.link = link
            server.credential = "local-test"
            server.stopped = threading.Event()
            server.sim = Mock()
            server.sim.live.status.return_value = {"state": state}
            server.timeout = 2
            worker = threading.Thread(target=server.handle_request)
            worker.start()
            conn = http.client.HTTPConnection(*server.server_address, timeout=2)
            try:
                conn.request("POST", "/prepare-rehearsal", body=b"", headers={
                    "Host": g1_session.ADDRESS, "Authorization": server.credential,
                })
                response = conn.getresponse()
                body = json.load(response)
            finally:
                conn.close()
                worker.join(3)
            return response.status, body, server.stopped.is_set(), server.sim.disarm_output.call_count

    def test_hardware_session_rejects_rehearsal(self):
        link = dict(name="Ethernet", address="192.0.2.1", connected=True, endpoint="G1")
        code, _, stopped, disarms = self.request(link, "fault")
        self.assertEqual((code, stopped, disarms), (409, False, 0))

    def test_rehearsal_keeps_healthy_link_and_releases_failed_link(self):
        for state in ("idle", "armed", "fault", "disarmed"):
            with self.subTest(state=state):
                code, _, stopped, disarms = self.request(g1_session.resolve_interface("sim"), state)
                release = state in {"fault", "disarmed"}
                self.assertEqual((code, stopped, disarms), (200, release, int(release)))


if __name__ == "__main__":
    unittest.main()
