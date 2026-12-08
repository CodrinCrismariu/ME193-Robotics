"""Exercise the live loopback rehearsal with a wave or spoken reply and observer traffic."""
import argparse
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


DIRECT = build_opener(ProxyHandler({}))
OBSERVER = "http://127.0.0.1:8774"
TUTOR = "http://127.0.0.1:18485"
REPORT = Path(__file__).resolve().parents[1] / "runs/professor-action/presentation-rehearsal"


def read(url, payload=None):
    req = Request(url, data=None if payload is None else json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with DIRECT.open(req, timeout=5) as response:
        return response.read()


def observe(seconds, speech_prompt=None):
    def status():
        return json.loads(read(OBSERVER + "/rehearsal/status"))

    initial = status()
    if (initial["interface"] != dict(name="sim", address="127.0.0.1", connected=True, endpoint="MuJoCo")
            or not initial["output"]["engaged"] or not initial["tutor_ready"] or initial["state"] != "idle"):
        raise RuntimeError("This check requires an idle Uno tutor and an engaged loopback rehearsal.")
    start = time.perf_counter()
    prompt = speech_prompt or "Wave with your left hand."
    turn = json.loads(read(TUTOR + "/api/cmd", {"prompt": prompt}))["id"]
    turn_kind = "speech" if speech_prompt else "wave"
    result = dict(passed=False, prompt=prompt, observer_frames=0, observer_samples=0,
                  speech_motion_samples=0, max_sampled_tilt_deg=0.)
    result[turn_kind] = None
    next_poll = start
    try:
        while time.perf_counter() - start < seconds:
            now = time.perf_counter()
            if now >= next_poll:
                state = status()
                output = state["output"]
                result["observer_samples"] += 1
                if state["owner"] == "speech":
                    result["speech_motion_samples"] += 1
                result["final_output"] = output
                if (state["interface"] != initial["interface"] or output["state"] != "armed"
                        or state["recovery"]["generation"] != initial["recovery"]["generation"]):
                    raise RuntimeError(f"Lost loopback motor control: {output}")
                tilt = output["base_tilt_deg"]
                if tilt is not None:
                    result["max_sampled_tilt_deg"] = max(tilt, result["max_sampled_tilt_deg"])
                if result[turn_kind] is None:
                    last = (json.loads(read(TUTOR + "/api/state")).get("last") or {})
                    if last.get("id") == turn:
                        actual = last.get("actual_motion") or {}
                        result[turn_kind] = dict(state=last.get("state"), tools=last.get("tools"),
                                                 error=last.get("error"), wrist_m=actual.get("left_wrist_above_shoulder_m"),
                                                 playback=last.get("playback"), parts=last.get("parts"))
                        print(json.dumps(result[turn_kind]), flush=True)
                next_poll = now + .45
            try:
                if not read(OBSERVER + "/robot.jpg").startswith(b"\xff\xd8"):
                    raise ValueError("Invalid observer JPEG")
                result["observer_frames"] += 1
            except HTTPError as exc:
                if exc.code != 503 or result["observer_frames"] or now - start > 8:
                    raise
            time.sleep(.1)
        end = status()["output"]
        result["final_output"] = end
        for counter in ("position_commands", "states_accepted", "damping_commands", "invalid_crc"):
            result[counter] = int(end[counter] - initial["output"][counter])
        completed = result[turn_kind] or {}
        performed = (completed.get("playback") == "confirmed" and result["speech_motion_samples"] > 0
                     if speech_prompt else (completed.get("wrist_m") or 0) > .10)
        result["passed"] = bool(end["engaged"] and result["position_commands"] > 0
                                and result["states_accepted"] > 0 and result["damping_commands"] == 0
                                and result["invalid_crc"] == 0 and result["max_sampled_tilt_deg"] < 15
                                and completed.get("state") == "done" and performed)
    finally:
        result["duration_s"] = round(time.perf_counter() - start, 2)
        receipt = "spoken-feedback-soak.json" if speech_prompt else "stale-feedback-recovery-soak.json"
        (REPORT / receipt).write_text(json.dumps(result, indent=2), encoding="utf8")
    return result["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--speech-prompt", help="Run a spoken turn with a connected playback client in the loopback rehearsal.")
    args = parser.parse_args()
    if args.seconds < 20:
        parser.error("Allow at least 20 seconds for the wave and return to listening.")
    raise SystemExit(0 if observe(args.seconds, args.speech_prompt) else 1)
