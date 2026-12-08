"""Own one classroom motor session. Automatic recovery is exclusive to loopback."""
from contextlib import ExitStack
import json
import threading
import time

from professor_action.g1_session import resolve_interface


class ClassroomMotors:
    def __init__(self, link, open_session, *, recover_timeouts=False, receipt=None):
        if recover_timeouts and link != resolve_interface("sim"):
            raise ValueError("Automatic rehearsal recovery requires the loopback simulator")
        self.open_session = open_session
        self.recover_timeouts = recover_timeouts
        self.receipt = receipt
        self.generation = 1
        self.last_reset = None
        self.stage = "ready"
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.authorized = threading.Event()
        self.resources = ExitStack()
        try:
            self.current = self.open_session(self.resources)
        except BaseException:
            self.resources.close()
            raise
        self.worker = None
        if recover_timeouts:
            self.worker = threading.Thread(target=self.watch, daemon=True, name="classroom-sim-recovery")
            self.worker.start()

    @property
    def live(self):
        return self.current.live

    def arm_output(self):
        with self.lock:
            result = self.current.arm_output()
            self.authorized.set()
            return result

    def disarm_output(self):
        with self.lock:
            self.authorized.clear()
            return self.current.disarm_output()

    def close(self):
        self.stopping.set()
        self.disarm_output()
        if self.worker is not None:
            self.worker.join()
        self.resources.close()

    def info(self):
        return dict(enabled=self.recover_timeouts, generation=self.generation,
                    stage=self.stage, last_reset=self.last_reset)

    def watch(self):
        previous = None
        retry_delay = 0
        while not self.stopping.wait(.2):
            if not self.authorized.is_set():
                continue
            before = self.live.status()
            fault = before["fault"]
            timing = before["state"] == "fault" and fault in {"stale_feedback", "stale_target"}
            bounds = before["state"] == "disarmed" and before.get("policy_fault") == "invalid_policy_target"
            if not timing and not bounds:
                continue
            now = time.monotonic()
            self.last_reset = dict(fault=fault if timing else before["policy_fault"],
                                   age_ms=before["fault_age_ms"] if timing else None,
                                   time_unix=time.time(), generation=self.generation)
            if timing:
                self.last_reset["timing"] = {key: before[key] for key in (
                    "fault_worker_interval_ms", "max_worker_interval_ms", "max_receive_ms",
                    "max_feedback_gap_ms", "states_accepted", "invalid_crc", "stale_or_out_of_order")
                    if key in before}
            try:
                if self.receipt:
                    self.receipt.write_text(json.dumps(self.last_reset, indent=2), encoding="utf8")
                retry_delay = min(60, max(5, 2 * retry_delay)) if previous is not None and now - previous < 120 else 0
                previous = now
                self.stage = "resetting virtual G1"
                old = self.current
                with old.lock:
                    ended = list(old.retired_speech) + list(old.plans)
                    ended.extend(key if isinstance(key, str) else key[0] for key in old.speech_tracks)
                    # Preserve completion reports already delivered. An interrupted
                    # request must receive a terminal outcome on the next status poll.
                    reports = dict(old.reset_reports)
                    reports.update({key: plan.get("actual_result") or
                               {"unconfirmed": ["Virtual G1 stopped after a motor fault"]}
                               for key, plan in list(old.plans.items())[-128:]})
                self.resources.close()
                if self.stopping.is_set():
                    return
                with ExitStack() as pending:
                    new = self.open_session(pending)
                    with new.lock:
                        new.retired_speech.extend(dict.fromkeys(ended))
                        new.reset_reports = dict(list(reports.items())[-128:])
                    with self.lock:
                        self.resources = pending.pop_all()
                        self.current = new
                        self.generation += 1
                # During overload the virtual G1 stays on its startup support
                # between attempts. The old writer never resumes and the real
                # robot cannot enter this path.
                resume_after = time.monotonic() + retry_delay
                if retry_delay:
                    self.stage = f"supported standby; retry in {retry_delay} seconds"
                while time.monotonic() < resume_after and self.authorized.is_set():
                    if self.stopping.wait(.1):
                        return
                deadline = time.monotonic() + 30
                arm_requested = False
                while not self.stopping.wait(.05) and self.authorized.is_set():
                    with self.lock:
                        if not self.authorized.is_set() or self.stopping.is_set():
                            break
                        output = new.live.status()
                        if not arm_requested and output["state"] == "idle" and output["feedback_ready"]:
                            new.arm_output()
                            arm_requested = True
                        elif output["engaged"]:
                            break
                        elif output["state"] in {"disarmed", "fault", "stopped"}:
                            raise RuntimeError(f"Fresh session could not engage: {output['state']}")
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Fresh simulated feedback or engagement timed out")
                self.stage = "ready"
            except Exception as error:
                self.disarm_output()
                self.stage = f"Operator restart required: {error}"
                print(self.stage, flush=True)
