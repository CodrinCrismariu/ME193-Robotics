"""Run the phone-driven G1 instructor on the selected laptop DDS interface."""
import argparse
from contextlib import ExitStack
import hashlib
from http.server import ThreadingHTTPServer
from pathlib import Path
import re
import subprocess
import sys
import threading
from tempfile import TemporaryDirectory
from itertools import islice
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SPEECH_BUNDLE = ROOT / "checkpoints/professor-action/hybrid-cospeech"
REPORT = ROOT / "runs/professor-action/presentation-rehearsal"
WAVE = ROOT / "runs/left-wave/trajectory.npz"
WAVE_SHA = "36191a0ee68e0a5db431318a1de0e9a8ff7780dadc05d234417a1a81c2229908"


class ClassroomPresets:
    """Play a recorded reference for a supported description from the Uno."""
    def __init__(self):
        from professor_action.stack_bench import SavedActions
        self.saved = SavedActions(ROOT / "runs/professor-action/voice-motion-stack")
        if hashlib.sha256(WAVE.read_bytes()).hexdigest() != WAVE_SHA:
            raise ValueError("Left wave reference checksum mismatch")

    def generate(self, texts, seconds, start, final, *, job_id, **kwargs):
        import numpy as np
        caption = " ".join(texts).strip(" .!").casefold()
        if (len(texts) == 1 and re.fullmatch(
                r"(?:please )?wave(?: (?:goodbye|hello))?(?: (?:to|at) (?:the )?(?:class|audience|me))?"
                r"(?: with)? (?:your |the |my |a )?left(?:[- ]hand(?:ed)?| arm)?"
                r"(?: (?:to|at) (?:the )?(?:class|audience|me))?", caption)):
            with np.load(WAVE, allow_pickle=False) as tape:
                sample = (tape["qpos"].copy(), float(tape["fps"]), WAVE_SHA)
            return [sample], dict(engine="recorded left wave", id=job_id)
        if list(texts) == ["Bend forward into a bow",
                           "The robot slowly straightens up with both arms relaxed by its sides."]:
            return self.saved.generate(texts,seconds,start,final,job_id=job_id,**kwargs)
        raise ValueError("This rehearsal has presets for a left-hand wave and a bow.")


def dashboard(display, motors, app, link):
    import numpy as np
    parent = display.RequestHandlerClass

    class Observer(parent):
        def do_GET(self):
            if urlsplit(self.path).path != "/rehearsal/status":
                return super().do_GET()
            if not self.admitted(urlsplit(self.path)):
                return
            sim = motors.current
            frame = sim.scene_feed.read() if sim.scene_feed else None
            ground = (dict(pelvis_m=frame.qpos[2], support=frame.supported, gaps_m=frame.gaps_m,
                           normal_forces_n=frame.normal_forces_n) if frame else None)
            with sim.lock:
                rows = list(islice(reversed(sim.rows), 100))[::-1]
                owner = sim.owner[0]
                tick = sim.control_tick
                output = sim.live.status()
            dt = np.diff([r[0] for r in rows]) * 1000
            state = app.state()
            last = state.get("last") or {}
            self.reply(200, dict(tutor_ready=state.get("tutor_ready",False), state=state["state"],
                                 owner={"kimodo":"preset"}.get(owner, owner), ticks=tick,
                                 interval_p95_ms=round(float(np.percentile(dt,95)),2) if len(dt) else None,
                                 interface=link, output=output, recovery=motors.info(), ground=ground,
                                 pelvis_m=ground["pelvis_m"] if ground else None,
                                 decision=state.get("decision"), reply=last.get("reply"),
                                 error=last.get("error"), last_id=last.get("id")))

        def do_POST(self):
            self.reply(405, {"error":"The projected simulator is a read-only observer."})

    display.RequestHandlerClass = Observer


def start_emulator(stack, scratch, report, scene_port):
    stop_file = scratch / "stop-mujoco"
    log = stack.enter_context((report / "dds-mujoco.log").open("w", encoding="utf8"))
    process = subprocess.Popen([sys.executable, "-u", "-m", "professor_action.g1_dds_simulator",
                                "--support-seconds", ".8", "--stop-file", str(stop_file), "--scene-port", str(scene_port),
                                "--summary", str(report / "dds-mujoco.json")],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)

    def stop():
        stop_file.touch()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)

    stack.callback(stop)
    return process


def main():
    # Windows spawn imports this module in the DDS worker. Keep the tutor,
    # speech and motion libraries in the coordinator process.
    from threadpoolctl import threadpool_limits
    from head_display.display_server import serve
    from head_display.board_io import BoardClient
    from professor_action.display_voice import DisplayVoice
    from professor_action import g1_session
    from professor_action.rehearsal_session import ClassroomMotors
    from professor_action.sim_scene import SceneFeed
    from professor_action.hybrid_motion import CoSpeech
    from professor_action.kimodo_bridge import Simulation, handler
    from professor_action.wave_demo import VOICE, WEB, maintain_tutor, preview, serve_thread, start_laptop_instructor
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="sim", help="sim or the exact Windows Ethernet adapter name")
    parser.add_argument("--receive-only", action="store_true", help="Only subscribe to G1 lowstate; create no motor publisher")
    parser.add_argument("--echo-worker", help="Local audio-only Echo-G worker HTTP origin")
    parser.add_argument("--rehearsal", action="store_true", help="Recover loopback classroom timing faults")
    args = parser.parse_args()
    link = g1_session.resolve_interface(args.interface)
    if args.receive_only and link["endpoint"] != "G1":
        parser.error("Receive-only monitoring requires a physical Ethernet interface")
    if args.rehearsal and link != g1_session.resolve_interface("sim"):
        parser.error("Classroom recovery requires the sim interface")
    if not link["connected"] or not link["address"]:
        parser.exit(1, f"{link['name']} has no connected IPv4 link.\n")
    from professor_action.g1_feedback_plant import G1FeedbackPlant
    REPORT.mkdir(parents=True,exist_ok=True)
    instructor, relay = "http://127.0.0.1:18485", "http://127.0.0.1:18486"
    with ExitStack() as stack:
        # Concurrent face and motion work uses tiny dense systems. Starting a
        # machine-wide BLAS thread pool for each one competes with motor I/O.
        stack.enter_context(threadpool_limits(limits=1, user_api="blas"))
        # Reserve the operator port before creating a second DDS endpoint.
        operator = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", g1_session.PORT), g1_session.session_handler()))
        operator.stopped = threading.Event()
        operator.link = link
        scratch = Path(stack.enter_context(TemporaryDirectory(prefix="classroom-instructor-")))
        if args.echo_worker:
            from professor_action.echo_coordinator import EchoCoSpeech
            host = urlsplit(args.echo_worker)
            if host.scheme != "http" or host.hostname != "127.0.0.1" or not host.port or host.path:
                parser.error("Use a loopback Echo-G worker")
            cospeech = EchoCoSpeech(worker=args.echo_worker)
        else:
            cospeech = CoSpeech(SPEECH_BUNDLE)
        voice = DisplayVoice(VOICE)
        stack.callback(voice.close)
        def open_motors(resources):
            folder = Path(resources.enter_context(TemporaryDirectory(dir=scratch)))
            feed = emulator = None
            if link["endpoint"] == "MuJoCo":
                feed = SceneFeed()
                resources.callback(feed.close)
                emulator = start_emulator(resources, folder, REPORT, feed.port)
            wire = None
            if args.receive_only:
                from professor_action.g1_wire import G1Wire
                from motion.sonic import KP, KD
                wire = G1Wire(link["address"], KP, KD, receive_only=True)
            sim = Simulation(ClassroomPresets(), folder / "physics", cospeech=cospeech,
                             plant=G1FeedbackPlant(link["address"], wire=wire), preflight=True, mix_speech=False,
                             history_frames=3000)
            sim.scene_feed = feed
            resources.callback(sim.close)
            if emulator is not None and emulator.poll() is not None:
                raise RuntimeError(f"MuJoCo endpoint exited. See {REPORT / 'dds-mujoco.log'}")
            return sim

        motors = ClassroomMotors(link, open_motors, recover_timeouts=args.rehearsal,
                                 receipt=REPORT / "last-rehearsal-reset.json")
        stack.callback(motors.close)
        operator.sim = motors
        operator.credential = g1_session.issue_credential()
        stack.callback(g1_session.CREDENTIAL.unlink, missing_ok=True)
        serve_thread(stack, operator, already_open=True)

        def measured_heading():
            output = motors.live.status()
            if not output["feedback_ready"] or output.get("heading_deg") is None:
                raise RuntimeError("No fresh G1 base IMU reading.")
            return float(output["heading_deg"])

        serve_thread(stack, ThreadingHTTPServer(("127.0.0.1",18486),handler(None,voice,current_sim=lambda: motors.current)))
        app = start_laptop_instructor(stack,scratch,18485,"http://127.0.0.1:18487",relay,
                                      preview_tutor=True, telemetry=measured_heading, board_io=BoardClient())
        display, _ = serve(WEB,instructor,"127.0.0.1",8774,voice_media=relay)
        page = Path(__file__).with_name("presentation_observer.html").read_text(encoding="utf8")
        preview(display,None,stack,page=page,current_sim=lambda: motors.current)
        dashboard(display,motors,app,link)
        serve_thread(stack,display)
        print(f"G1 observer http://127.0.0.1:8774/ · {link['name']} · waiting for operator arm",flush=True)
        maintain_tutor(app,scratch,18487,lambda: print("Tutor ready",flush=True), stopped=operator.stopped)


if __name__ == "__main__":
    main()
