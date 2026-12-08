"""Walk-up conversational professor: one laptop page, language model on the Uno Q, everything else on the laptop.

    python -m professor_action.live_demo            # then open http://127.0.0.1:8774/

Left: the professor's face (BlazeFace gaze, blinks, breathing, lip sync). Right: the live MuJoCo G1 driven by SONIC.
Say "Hey Chris, ..." to ask a question. The Uno Q's tutor streams speech with inline tool calls; actions are
generated on the laptop and start mid-sentence. MQTT commands on ME193/q/codrin/cmd go through the same tutor.
"""
import argparse
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from head_display.board_io import BoardClient
from head_display.display_asr import LocalWhisper
from head_display.display_server import serve
from professor_action.display_voice import DisplayVoice
from professor_action.hybrid_motion import CoSpeech
from professor_action.kimodo_bridge import Simulation, handler
from professor_action.wave_demo import (SPEECH_BUNDLE, UNO_TUTOR_PORT, VOICE, WEB, LearnedAction, maintain_tutor,
                                        preview, serve_thread, start_laptop_instructor)

PAGE = (Path(__file__).with_name("live_page.html")).read_text(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8774)
    parser.add_argument("--service-port", type=int, default=18485)
    parser.add_argument("--bridge-port", type=int, default=18486)
    parser.add_argument("--tutor-port", type=int, default=UNO_TUTOR_PORT)
    parser.add_argument("--no-board-io", action="store_true", help="Skip the Uno's MQTT and LED matrix relay")
    parser.add_argument("--scripted", action="store_true",
                        help='Testing: accept "#script [...]" prompts that replay a fixed reply with tool calls')
    args = parser.parse_args()
    os.environ["INSTRUCTOR_LIVE_TOOLS"] = "1"
    os.environ["INSTRUCTOR_DISPLAY_VOICE_ONLY"] = "1"
    action_v2 = Path(__file__).resolve().parents[1] / "checkpoints/action-v2mv-30k"  # the selected live action model (docs/motion)
    if action_v2.is_dir():
        os.environ.setdefault("INSTRUCTOR_ACTION_V2", str(action_v2))
    if args.scripted:
        os.environ["INSTRUCTOR_SCRIPTED_TUTOR"] = "1"
    instructor = f"http://127.0.0.1:{args.service_port}"
    relay = f"http://127.0.0.1:{args.bridge_port}"
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(TemporaryDirectory(prefix="virtual-instructor-live-")))
        voice = DisplayVoice(VOICE)
        stack.callback(voice.close)
        action = LearnedAction(scratch)
        stack.callback(action.close)
        sim = Simulation(action, scratch / "physics", cospeech=CoSpeech(SPEECH_BUNDLE),
                         preflight=False, mix_speech=True)
        stack.callback(sim.close)
        serve_thread(stack, ThreadingHTTPServer(("127.0.0.1", args.bridge_port), handler(sim, voice)))

        def simulated_yaw():
            # Yaw from the simulated G1's base orientation (what its IMU reports), in degrees.
            with sim.lock:
                r = sim.live.orientation()
            return float(np.degrees(np.arctan2(r[1, 0], r[0, 0])))

        app = start_laptop_instructor(stack, scratch, args.service_port, f"http://127.0.0.1:{args.tutor_port}", relay,
                                      preview_tutor=False, telemetry=simulated_yaw,
                                      board_io=None if args.no_board_io else BoardClient())
        # The fine-tuned live tutor caches its short system prompt instead of the long tool-routing prompt.
        app.tutor.prime_ordered = app.tutor.prime_live
        display, _ = serve(WEB, instructor, "127.0.0.1", args.port,
                           recognizer=LocalWhisper.for_laptop(WEB), voice_media=relay)
        preview(display, sim, stack, page=PAGE)
        serve_thread(stack, display)
        print(f"Professor demo at http://127.0.0.1:{args.port}/ (tutor on the Uno Q)", flush=True)
        maintain_tutor(app, scratch, args.tutor_port, lambda: print("Uno Q tutor ready", flush=True))


if __name__ == "__main__":
    main()
