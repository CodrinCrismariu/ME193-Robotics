"""Run the classroom SONIC controller against a loopback G1 with a feedback outage."""
import json
from http.server import HTTPServer
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from professor_action.g1_feedback_plant import G1FeedbackPlant
from professor_action.g1_session import PORT, session_handler
from professor_action.hybrid_motion import CoSpeech
from professor_action.kimodo_bridge import Simulation
from professor_action.presentation_sim import ClassroomPresets, REPORT, ROOT, SPEECH_BUNDLE


def until(condition, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return
        time.sleep(.02)
    raise TimeoutError("Timed out waiting for the loopback G1")


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    with HTTPServer(("127.0.0.1", PORT), session_handler()), TemporaryDirectory() as directory:
        scratch = Path(directory)
        stopped = scratch / "stop"
        summary = scratch / "physics.json"
        plant = G1FeedbackPlant("127.0.0.1")
        controller = Simulation(ClassroomPresets(), scratch / "control", plant=plant,
                                cospeech=CoSpeech(SPEECH_BUNDLE))
        try:
            with (scratch / "plant.log").open("w") as log:
                peer = subprocess.Popen([sys.executable, "-B", "-m", "professor_action.g1_dds_simulator",
                                         "--stop-file", str(stopped), "--feedback-gap", "7", ".28",
                                         "--support-seconds", ".8", "--summary", str(summary)],
                                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                try:
                    until(lambda: plant.status()["feedback_ready"], 10)
                    before = plant.status()
                    controller.arm_output()
                    until(plant.ready, 3)
                    until(lambda: plant.status()["state"] == "fault", 12)
                    fault = plant.wire.status(intervals=True)
                    time.sleep(.85)
                    recovered = plant.status()
                finally:
                    stopped.touch()
                    try:
                        peer.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        peer.terminate()
                        peer.wait(timeout=5)
        finally:
            controller.close()
        endpoint = json.loads(summary.read_text())
        commands = endpoint["accepted_commands"]
        passed = (before["position_commands"] == 0 and fault["fault"] == "stale_feedback" and
                  recovered["feedback_ready"] and recovered["state"] == "fault" and
                  recovered["position_commands"] == fault["position_commands"] and
                  recovered["damping_commands"] == 1 and commands.get("after_gap:active", 0) == 0 and
                  endpoint["motion_switcher_check_mode_responses"] >= 1)
        result = dict(passed=passed, before=before, fault=fault, resumed_feedback=recovered, simulator=endpoint)
        path = REPORT / "dds-outage.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf8")
        print(f"{path} · passed={passed} · {fault['fault']} at {fault['fault_age_ms']:.1f} ms")
        if not passed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
