
"""Run and optionally record the private Uno Q wave demo on the laptop."""
import argparse
from concurrent.futures import Future
from contextlib import ExitStack
import hashlib
from http.client import HTTPException
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

import mujoco
import numpy as np
from scipy.signal import find_peaks
import soundfile as sf

from head_display.display_asr import LocalWhisper
from head_display.display_server import serve
from head_display.motion import Motion
from head_display.service import Instructor, handler as instructor_handler
from head_display.record_simulation import AUDIO_RATE, sample_audio
from professor_action import display_check, stack_recording
from professor_action.display_voice import DisplayVoice
from professor_action.hybrid_motion import CoSpeech
from professor_action.kimodo_board_demo import WINDOWLESS, connect_board, http, questions
from professor_action.kimodo_bridge import Simulation, Spool, handler
from motion.sonic import ASSETS, ROOT, body_metrics, rollout, session, summarize


UNO_TUTOR_PORT = 18487
PROMPT = "Wave goodbye to the class with your right hand. Then say, see you next class."
WEB = ROOT / "runs/uno-face/web"
VOICE = ROOT / "checkpoints/professor-action/pocket-full-half-history"
BUNDLE = ROOT / "runs/uno-face/build/edge-motion"
SPEECH_BUNDLE = ROOT / "checkpoints/professor-action/hybrid-cospeech"
PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Virtual Instructor demo</title>
<style>
  * { box-sizing: border-box }
  body { margin:0; background:#111e21; color:#eef2e9; font:16px system-ui; }
  main { max-width:1200px; margin:auto; padding:24px; }
  h1 { font-size:24px; margin:0 0 16px; }
  .pair { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  figure { position:relative; margin:0; aspect-ratio:1.12; background:#17292c; overflow:hidden; border-radius:10px; }
  iframe, img { width:100%; height:100%; margin:0; border:0; display:block; }
  img { object-fit:cover }
  figcaption { position:absolute; left:10px; top:10px; background:#112124ed; padding:5px 9px; border-radius:4px; pointer-events:none; }
  form { margin:16px 0 0; display:flex; gap:10px; align-items:center; }
  input,button { font:inherit; border:1px solid #579583; border-radius:6px; padding:10px 12px; }
  input { flex:1; min-width:0; background:#192d2e; color:inherit; }
  button { background:#a3dfc6; color:#122824; cursor:pointer; }
  button:disabled { opacity:.55; cursor:default; }
  #status { min-height:24px; color:#bacfc6; }
  .decisions { background:#17292c; border:1px solid #31474b; border-radius:10px; padding:16px; }
  .decisions h2 { font-size:17px; margin:0 0 12px; }
  .decisions dl { display:grid; grid-template-columns:max-content minmax(0,1fr); gap:6px 16px; margin:0; }
  .decisions dt { color:#bacfc6; }
  .decisions dd { margin:0; overflow-wrap:anywhere; }
  .decisions details { margin-top:12px; }
  .decisions summary { cursor:pointer; color:#a3dfc6; }
  .decisions pre { background:#111e21; padding:10px; border-radius:6px; white-space:pre-wrap; overflow-wrap:anywhere; }
  @media (max-width:650px) { main { padding:12px; } .pair { grid-template-columns:1fr; } }
</style>
</head>
<body>
<main>
<h1>Virtual Instructor</h1>
<div class="pair">
<figure><iframe title="Professor face" src="/talk?welcome=off&amp;playback=prepared" allow="autoplay; microphone; camera"></iframe></figure>
<figure><img id="robot" alt="Live SONIC simulation of a Unitree G1"><figcaption>Unitree G1 simulation</figcaption></figure>
</div>
<form id="request">
  <input id="text" aria-label="Request" maxlength="640" required value="{prompt}">
  <button type="submit">Send request</button>
</form>
<p id="status" role="status">Click the face to enable sound. Then send a request.</p>
<section class="decisions" aria-labelledby="decisions-title">
  <h2 id="decisions-title">Uno Q decisions</h2>
  <dl>
    <dt>Speech recognizer</dt><dd id="asr-model">Loading</dd>
    <dt>Request received</dt><dd id="received-request">Waiting for a request</dd>
    <dt>Decision</dt><dd id="tutor-decision">—</dd>
    <dt>Execution</dt><dd id="tool-execution">—</dd>
  </dl>
  <details id="model-tool-panel" open hidden>
    <summary>Model tool calls</summary>
    <pre id="model-tool-calls"></pre>
  </details>
  <details id="approved-tool-panel" hidden>
    <summary>Commands after validation</summary>
    <pre id="approved-tool-calls"></pre>
  </details>
</section>
</main>
<script>
const form = document.querySelector('#request');
const input = document.querySelector('#text');
const robot = document.querySelector('#robot');
const status = document.querySelector('#status');
const button = form.querySelector('button');
const received = document.querySelector('#received-request');
const decision = document.querySelector('#tutor-decision');
const execution = document.querySelector('#tool-execution');
const proposedPanel = document.querySelector('#model-tool-panel');
const approvedPanel = document.querySelector('#approved-tool-panel');
const proposedCalls = document.querySelector('#model-tool-calls');
const approvedCalls = document.querySelector('#approved-tool-calls');

fetch('/display/asr/status').then(response => response.json()).then(info => {
  document.querySelector('#asr-model').textContent = info.model ?? 'Browser Whisper';
}).catch(() => {
  document.querySelector('#asr-model').textContent = 'Unavailable';
});

function showDecision(snapshot) {
  const trace = snapshot.decision;
  if (!trace) return;
  const result = snapshot.last?.id === trace.id ? snapshot.last : null;
  received.textContent = trace.request;
  const proposed = trace.proposed ?? [];
  const approved = trace.approved ?? [];
  if (trace.validation === 'rejected') {
    decision.textContent = 'Command proposal rejected';
  } else if (trace.route === 'speech') {
    decision.textContent = 'Answer in speech';
  } else if (trace.route === 'tools') {
    decision.textContent = 'Use ' + proposed.map(call => call.name).join(', ');
  } else {
    decision.textContent = result?.error ? 'The tutor could not produce a plan' : 'Interpreting the request';
  }
  const worker = result?.motion?.worker?.engine;
  const outcomes = (trace.outcomes ?? []).map(tool => tool.name + (tool.completed ? ' completed' : ' failed'));
  if (trace.executing) outcomes.push(trace.executing + ' in progress');
  if (worker) outcomes.push(worker);
  execution.textContent = result?.error ?? (outcomes.join(' · ') || '—');

  proposedPanel.hidden = proposed.length === 0;
  proposedCalls.textContent = proposed.length ? JSON.stringify(proposed, null, 2) : '';
  const changed = trace.validation === 'accepted' && JSON.stringify(proposed) !== JSON.stringify(approved);
  approvedPanel.hidden = !changed;
  approvedCalls.textContent = changed ? JSON.stringify(approved, null, 2) : '';
}

let submitted = false;
let sending = false;
let turn = '';
let state = '';
let lastId;
const phases = {
  planning:'Interpreting the request',
  'generating Kimodo motion':'Generating the movement',
  'preparing narrated movement':'Preparing the narration and movement',
  synthesizing:'Preparing speech',
  'ready for iPad':'Playing the response',
  moving:'Moving the G1'
};
form.onsubmit = async event => {
  event.preventDefault();
  if (sending || button.disabled || !input.value.trim()) return;
  sending = submitted = true;
  button.disabled = true;
  status.textContent = 'Sending request';
  try {
    const response = await fetch('/api/cmd', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({prompt:input.value.trim(),voice:'professor',tutor:'full'})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Request failed');
    turn = data.id;
  } catch (error) {
    status.textContent = error.message;
    submitted = false;
  } finally {
    sending = false;
  }
};
async function updateState() {
  try {
    const s = await fetch('/api/state', {cache:'no-store'}).then(response => response.json());
    state = s.state;
    showDecision(s);
    const nextId = s.last?.id ?? null;
    const completed = nextId !== null && lastId !== undefined && lastId !== nextId;
    lastId = nextId;
    const stillWaiting = turn && lastId !== turn;
    button.disabled = sending || state !== 'idle' || !s.tutor_ready || !!stillWaiting;
    if (!s.tutor_ready && state === 'idle') {
      status.textContent = 'Connecting to the Uno Q tutor';
    } else if (state !== 'idle') {
      status.textContent = phases[state] || state;
    } else if (stillWaiting) {
      status.textContent = 'Request queued';
    } else if (!sending && (submitted || completed)) {
      const moved = s.last?.tools?.some(tool => tool.name === 'move' && tool.completed);
      status.textContent = s.last?.error || (moved ? 'Movement complete' : 'Reply complete');
      submitted = false;
    } else if (status.textContent === 'Connecting to the Uno Q tutor') {
      status.textContent = 'Ready for a request.';
    }
    if (!stillWaiting) turn = '';
  } catch {
    button.disabled = true;
    status.textContent = 'The local test session is disconnected';
  }
  setTimeout(updateState,250);
}
function updateRobot() {
  robot.src = '/robot.jpg?t=' + Date.now();
}
robot.onload = () => setTimeout(updateRobot,66);
robot.onerror = () => setTimeout(updateRobot,300);
updateRobot();
updateState();
</script>
</body>
</html>
"""


_ACTION = {}
# Live action selection (see professor_action/action_select.py and the held-out bench in REDESIGN_GOAL.md).
ACTION_CANDIDATES = int(os.environ.get("INSTRUCTOR_ACTION_CANDIDATES", "10"))
ACTION_STEPS = int(os.environ.get("INSTRUCTOR_ACTION_STEPS", "8"))
# Sample this many first and the rest only if none passes its family test (0 = always all candidates).
ACTION_FIRST = int(os.environ.get("INSTRUCTOR_ACTION_FIRST", "0")) or None


def _action_init(scratch, v2_bundle):
    """Worker process: load the action generator once (keeps its Python/MuJoCo work off the voice's GIL)."""
    scratch = Path(scratch)
    if v2_bundle:
        from head_display.action_v2 import ActionV2
        _ACTION["v2"] = ActionV2(v2_bundle, iterations=ACTION_STEPS)
        if _ACTION["v2"].target == "motion" and (Path(v2_bundle) / "family-index.npz").exists():
            from professor_action.action_select import FamilyIndex
            _ACTION["index"] = FamilyIndex(v2_bundle)
    else:
        folder = scratch / "assets/edge-motion"
        folder.mkdir(parents=True)
        (scratch / "data").mkdir()
        for name in ("speech-cond.onnx", "speech-velocity.onnx", "action-cond.onnx", "action-denoise.onnx", "scales.npz"):
            os.link(BUNDLE / name, folder / name)
        os.link(ROOT / "data/tokenizer.json", scratch / "data/tokenizer.json")
        _ACTION["motion"] = Motion(scratch)
    _ACTION["model"] = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    _ACTION["decoder"] = session("model_decoder")


def _action_generate(caption, seed, samples):
    from head_display.motion import control_rate
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(samples):
        v2 = _ACTION.get("v2")
        if v2 is not None and v2.target == "motion":
            if "index" in _ACTION:
                # Best of ACTION_CANDIDATES by the action family's kinematic test; the bridge's physics preflight
                # then checks the ones returned. The robot's start pose is approximated by standing.
                from professor_action.action_bench import start_pose
                from professor_action.action_select import choose
                if "encoder" not in _ACTION:
                    _ACTION["encoder"] = session("model_encoder")  # physics check for action_select.VERIFY families
                ranked, _ = choose(v2, _ACTION["index"], _ACTION["model"], caption, rng, start_pose(),
                                   ACTION_CANDIDATES, ACTION_FIRST, (_ACTION["decoder"], _ACTION["encoder"]))
                return [c for c, _ in ranked[:samples]]
            out.append(v2.qpos(caption, rng))  # kinematic reference; the sim bridge tracks it once
            continue
        if v2 is not None:
            tokens = control_rate(v2.sample(caption, rng, n=1)[0])
        else:
            tokens = _ACTION["motion"].action(caption, rng)
        out.append((rollout(tokens, _ACTION["model"], _ACTION["decoder"]), 50))
    return out


class LearnedAction:
    """Generate new native references from the tutor's physical description (in a separate worker process).

    INSTRUCTOR_ACTION_V2=<bundle folder> selects action diffusion v2 instead of the v1 edge-motion model.
    """
    supports_keyframes = False

    def __init__(self, scratch):
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        v2 = os.environ.get("INSTRUCTOR_ACTION_V2") or None
        self.engine = f"action diffusion v2 ({Path(v2).name})" if v2 else "local text-conditioned action diffusion"
        self.pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"), initializer=_action_init,
                                        initargs=(str(scratch / "action-worker"), v2))
        self.pool.submit(_action_generate, "stand still", 0, 1).result(timeout=180)  # load and warm up

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)

    def generate(self, texts, seconds, start, final, *, samples, job_id, keyframes=()):
        if keyframes:
            raise ValueError("This local action model expects a free-text motion description.")
        caption = " ".join(texts)
        began = time.monotonic()
        tracks = self.pool.submit(_action_generate, caption, int(job_id[:16], 16), samples).result(timeout=60)
        candidates = [(qpos, rate, hashlib.sha256(qpos.astype("<f8").tobytes()).hexdigest()) for qpos, rate in tracks]
        timing = dict(engine=self.engine, id=job_id, description=caption, seconds=time.monotonic()-began)
        return candidates, timing


def serve_thread(stack, server, *, already_open=False):
    if not already_open:
        stack.enter_context(server)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    stack.callback(worker.join, 4)
    stack.callback(server.shutdown)


def preview(display, sim, stack, *, page=None, current_sim=None):
    """Show the same measured poses the recorder receives."""
    state = SimpleNamespace(requested=0., jpeg=b"")
    stop = threading.Event()
    renderer = subprocess.Popen(
        [sys.executable, "-B", "-m", "professor_action.rehearsal_camera"],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=WINDOWLESS,
    )

    def camera():
        try:
            while not stop.wait(.1):
                if time.monotonic() - state.requested > 1.:
                    continue
                source = current_sim() if current_sim else sim
                feed = getattr(source, "scene_feed", None)
                if feed is not None:
                    frame = feed.read()
                    if frame is None:
                        state.jpeg = b""
                        continue
                    pose = np.asarray(frame.qpos, dtype="<f8").tobytes()
                else:
                    with source.lock:
                        pose = np.asarray(source.live.data.qpos, dtype="<f8").tobytes()
                renderer.stdin.write(pose)
                renderer.stdin.flush()
                header = renderer.stdout.read(4)
                if len(header) != 4:
                    break
                length = int.from_bytes(header, "little")
                if not 0 < length <= 2_000_000:
                    break
                frame = renderer.stdout.read(length)
                if len(frame) != length:
                    break
                state.jpeg = frame
        except (BrokenPipeError, OSError):
            pass
        finally:
            state.jpeg = b""

    worker = threading.Thread(target=camera, daemon=True)
    worker.start()

    def stop_camera():
        stop.set()
        worker.join(1)
        if worker.is_alive():
            renderer.terminate()
        renderer.stdin.close()
        try:
            renderer.wait(timeout=3)
        except subprocess.TimeoutExpired:
            renderer.kill()
            renderer.wait()
        worker.join(1)
        renderer.stdout.close()

    stack.callback(stop_camera)
    base = display.RequestHandlerClass

    class Demo(base):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path not in ("/", "/robot.jpg"):
                return super().do_GET()
            if not self.admitted(url):
                return
            if url.path == "/":
                body = (PAGE.replace("{prompt}", PROMPT) if page is None else page).encode("utf-8")
                kind = "text/html; charset=utf-8"
            else:
                state.requested = time.monotonic()
                body, kind = state.jpeg, "image/jpeg"
                if not body:
                    self.reply(503, {"status": "Starting the G1 preview"})
                    return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    display.RequestHandlerClass = Demo


def check_wave(sim, result, archive):
    motion_id = result["motion_turn"]
    with np.load(archive / "session.npz", allow_pickle=False) as trace:
        active = (trace["owners"] == "kimodo") & (trace["turns"] == motion_id)
        poses = trace["poses"][active]
        times = trace["clock"][active]
    if len(poses) < 60:
        raise ValueError("Missing executed motion frames")
    joints = body_metrics(sim.model, poses)["points"]
    right = joints[:,5,2] - joints[:,3,2]
    left = joints[:,4,2] - joints[:,2,2]
    peaks = find_peaks(right, prominence=.035, distance=11, height=.04)[0]
    metrics = summarize(sim.model, poses)
    if not (.10 < right.max() and right.max() > left.max()+.07 and len(peaks) >= 2
            and right[-1] < -.15 and metrics["min_pelvis_m"] > .70):
        raise ValueError(f"Recorded right wave failed its pose check: {metrics}, peak frames {peaks}")
    return dict(metrics, sweeps=len(peaks), duration_s=round(float(times[-1]-times[0]),3),
                ended_at=float(times[-1]))


def capture(uno, relay, voice, sim, scratch, output):
    key = "right-hand-wave"
    media = scratch / "capture"
    media.mkdir()
    wavs, _ = questions(media, "", contents={key:PROMPT})
    wav = wavs[key]
    observed = {}
    original = display_check.reply_audio_metrics

    def browser_clock(base, turn, clips, *args, **kwargs):
        observed["clips"] = clips
        return original(base, turn, clips, *args, **kwargs)

    epoch_offset = time.time() - sim.clock()
    display_check.reply_audio_metrics = browser_clock
    try:
        display_check.browser_check(SimpleNamespace(
            out=scratch, uno=uno, input_wav=wav, prompt=PROMPT, voice_media=relay,
            expect_preview=False, native_asr=True, asr_threads=3, playback="prepared",
            face=None, interrupt=False, expect_voice_fallback=False, pause_source=None))
    finally:
        display_check.reply_audio_metrics = original

    info = json.loads((scratch / "display.json").read_bytes())
    result = http(uno, "/api/state")["last"]
    required = ["move", "speak"]
    calls = [call["name"] for call in result["tools"] if call["completed"]]
    if result["state"] != "done" or calls != required or not info["display_voice_verified"]:
        raise ValueError(f"The Uno did not complete the wave and spoken reply in order: {result}")
    if "see you next class" not in result.get("reply","").lower().replace(",",""):
        raise ValueError("The tutor did not produce the requested sign-off")
    observed_complete = sim.clock()
    time.sleep(1.23)
    sim.snapshot()
    motion = check_wave(sim,result,scratch/"physics")
    print("Documented",motion["sweeps"],"right-arm sweeps",flush=True)
    pcm = sample_audio(wav)
    heard_end = float(info["recognizer"]["speechEndEpochMs"]) / 1000. - epoch_offset
    q_at = heard_end - len(pcm)/AUDIO_RATE
    played = []
    clip_start = None
    for part in observed["clips"]:
        source = voice.clip(info["speech_turn"],part["part"])
        relative = f"{key}/{part['part']}"
        save = media / relative
        save.mkdir(parents=True,exist_ok=True)
        for name in ("voice.wav", "face.json", "voice.json"):
            (save / name).write_bytes((source / name).read_bytes())
        metadata = json.loads((save/"voice.json").read_bytes())
        face = json.loads((save/"face.json").read_bytes())
        sha = hashlib.sha256((save/"voice.wav").read_bytes()).hexdigest()
        if sha != face["source_sha256"] or sha != metadata["output_sha256"]:
            raise ValueError("Voice and facial animation diverged")
        start = float(part.get("outputEpoch",part["epoch"])) - epoch_offset
        clip_start = start if clip_start is None else min(start,clip_start)
        played.append(dict(source=relative,start=start,seconds=part["seconds"],offset=part["offset"]))
    if clip_start is None or clip_start <= motion["ended_at"]:
        raise ValueError("The sign-off did not follow the wave")
    take = dict(case=key, start=q_at, completed=observed_complete, question_s=len(pcm)/AUDIO_RATE,
                input_transport="scripted digital audio", prompt=PROMPT, result=result, captured_clips=played,
                first_audible_seconds_after_input=round(clip_start-heard_end,3))
    (scratch/"report.json").write_text(json.dumps(dict(turns=[take])),encoding="utf-8")
    output.mkdir(parents=True,exist_ok=True)
    original_caption = stack_recording.status_for

    def label(turn, elapsed, ready, owner, ended, shortened):
        if owner == "kimodo":
            return "Requested right-hand wave"
        if ready:
            return "Professor voice"
        if elapsed >= motion["ended_at"]-take["start"] and not ended:
            return "Wave complete"
        if shortened and elapsed >= take["question_s"] and not ended:
            return "Initial wait shortened"
        return original_caption(turn,elapsed,ready,owner,ended,shortened)

    stack_recording.status_for = label
    try:
        stack_recording.record(media,scratch,output)
    finally:
        stack_recording.status_for = original_caption
    video = json.loads((output/"videos.json").read_bytes())
    (output/"wave-verification.json").write_text(json.dumps(dict(
        input=PROMPT,heard=info["transcript"],tools=required,reply=result["reply"],motion=motion,
        model=result["motion"]["worker"]["engine"],native_action=result["motion"]["worker"],
        actual_audio_gap_after_motion_s=round(clip_start-motion["ended_at"],3),
        voice=str(VOICE.name),video=video),indent=2),encoding="utf-8")


def connect_tutor(stack, scratch, board, port, *, board_tools=False):
    """Forward the boot-managed Uno Q tutor to a loopback port on the laptop."""
    log = stack.enter_context((scratch / "uno-tutor.log").open("a", encoding="utf-8"))
    options = ["-N", "-T", "-o", "ExitOnForwardFailure=yes",
               "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=4",
               "-L", f"127.0.0.1:{port}:127.0.0.1:{UNO_TUTOR_PORT}"]
    if board_tools:
        options += ["-L", "127.0.0.1:18490:127.0.0.1:18490"]
    child = subprocess.Popen([*board[:-1], *options, board[-1]], stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, creationflags=WINDOWLESS)

    def stop():
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=8)

    stack.callback(stop)
    origin = f"http://127.0.0.1:{port}"
    until = time.monotonic() + 45
    while time.monotonic() < until:
        if child.poll() is not None:
            detail = (scratch / "uno-tutor.log").read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(f"The Uno Q tutor stopped during startup. {detail[-500:]}")
        try:
            if http(origin, "/health", timeout=1).get("status") == "ok":
                return child
        except (OSError, ValueError):
            pass
        time.sleep(.25)
    raise TimeoutError("The Uno Q tutor did not become ready")


def start_board_relay(board, log):
    # A heartbeat ends the remote SSH session even after a laptop shutdown or Wi-Fi loss.
    watchdog = "exec bash -c 'while IFS= read -r -t 20 heartbeat; do :; done; kill -TERM \"$PPID\"'"
    return subprocess.Popen([*board[:-1], "-T", "-o", "ExitOnForwardFailure=yes",
                             "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
                             "-R", "127.0.0.1:18485:127.0.0.1:18485", board[-1], watchdog],
                            stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=WINDOWLESS)


def stop_board_relay(child):
    if child is not None:
        try:
            child.stdin.close()
        except OSError:
            pass
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def start_laptop_instructor(stack, scratch, port, tutor, relay, *, preview_tutor, telemetry=None, board_io=None):
    root = scratch / "instructor"
    welcome = root / "turns/welcome"
    welcome.mkdir(parents=True)
    (welcome / "voice.wav").hardlink_to(ROOT / "runs/uno-face/turns/welcome/voice.wav")
    (welcome / "face.json").hardlink_to(ROOT / "runs/uno-face/turns/welcome/face.json")
    (root / "calibration.npz").hardlink_to(ROOT / "runs/uno-face/build/capture/calibration.npz")
    os.environ.update(
        INSTRUCTOR_TUTOR_LOCAL_SERVER=tutor,
        INSTRUCTOR_KIMODO_BRIDGE=relay,
        INSTRUCTOR_MOTION_SEGMENTS="1",
        INSTRUCTOR_DISPLAY_VOICE="1",
        INSTRUCTOR_DISPLAY_ASR="1",
        INSTRUCTOR_STREAM_TUTOR="1",
        INSTRUCTOR_TUTOR_PREVIEW=str(int(preview_tutor)),
        INSTRUCTOR_SENTENCE_SPEECH="0",
        INSTRUCTOR_FAST_PHRASES="1",
        INSTRUCTOR_SENTENCE_CONTINUATIONS="adaptive",
    )
    app = Instructor(SimpleNamespace(home=root, name="codrin", telemetry=telemetry, mic_device=None,
                                      matrix_dir=root / "matrix", sonic_bind=None, mqtt=False),
                     tutor_connection=Future(), show_tutor_decisions=True)
    app.board_io = board_io
    stack.callback(app.models.shutdown, wait=False, cancel_futures=True)
    stack.callback(app.voice_worker.shutdown, wait=False, cancel_futures=True)
    stack.callback(app.kimodo.speech_worker.shutdown, wait=False, cancel_futures=True)
    server = ThreadingHTTPServer(("127.0.0.1", port), instructor_handler(app))
    serve_thread(stack, server)
    return app


def maintain_tutor(app, scratch, port, on_connected, *, stopped=None):
    origin = f"http://127.0.0.1:{port}"
    stopped = stopped or threading.Event()

    def idle():
        preview = app.tutor_preview.pending if app.tutor_preview else None
        return not (app.active or app.jobs.unfinished_tasks or (preview and not preview.closed))

    while not stopped.is_set():
        relay = None
        try:
            with ExitStack() as link:
                board = connect_board()
                child = connect_tutor(link, scratch, board, port, board_tools=bool(app.board_io))
                app.tutor.prime_ordered()
                app.tutor_warmup.set_result(None)
                print("Uno Q tutor connected", flush=True)
                on_connected()
                relay_retry = 0
                health_failures = 0
                next_health = time.monotonic() + 5
                relay_log = link.enter_context((scratch / "uno-mqtt-relay.log").open("a", encoding="utf-8")) if app.board_io else None
                while child.poll() is None and not stopped.wait(2):
                    if app.board_io:
                        if relay is not None and relay.poll() is not None:
                            stop_board_relay(relay)
                            relay = None
                        if relay is None and time.monotonic() >= relay_retry:
                            relay_retry = time.monotonic() + 8
                            try:
                                relay = start_board_relay(board, relay_log)
                            except OSError as error:
                                print(f"Uno Q MQTT relay: {error}", flush=True)
                        if relay is not None:
                            try:
                                relay.stdin.write(b"\n")
                                relay.stdin.flush()
                            except OSError:
                                stop_board_relay(relay)
                                relay = None
                        try:
                            app.mqtt_connected = http("http://127.0.0.1:18490","/health",timeout=1)["mqtt"]
                        except (ValueError, OSError):
                            app.mqtt_connected = False
                    if time.monotonic() < next_health:
                        continue
                    with app.lock:
                        if not idle():
                            health_failures = 0
                            continue
                    try:
                        healthy = http(origin, "/health", timeout=3).get("status") == "ok"
                    except (OSError, ValueError, HTTPException):
                        healthy = False
                    next_health = time.monotonic() + 5
                    with app.lock:
                        # A failed application probe only gates new turns. SSH owns transport liveness.
                        if healthy:
                            health_failures = 0
                            if not app.tutor_warmup.done():
                                app.tutor_warmup.set_result(None)
                                print("Uno Q tutor application responding again", flush=True)
                        elif idle():
                            health_failures += 1
                            if health_failures >= 3 and app.tutor_warmup.done():
                                app.tutor_warmup = Future()
                                print("Uno Q tutor application unavailable; keeping SSH tunnel open", flush=True)
                        else:
                            health_failures = 0
                if stopped.is_set():
                    return
                print(f"Uno Q tutor tunnel closed ({child.returncode}). Reconnecting.", flush=True)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            print(f"Uno Q tutor connection: {error}", flush=True)
        finally:
            stop_board_relay(relay)
            with app.lock:
                if app.board_io:
                    app.mqtt_connected = False
                if app.tutor_warmup.done():
                    app.tutor_warmup = Future()
        stopped.wait(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8774)
    parser.add_argument("--service-port",type=int,default=18485)
    parser.add_argument("--bridge-port",type=int,default=18486)
    parser.add_argument("--tutor-port",type=int,default=UNO_TUTOR_PORT)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--kimodo-spool", help="Private request directory of an already running Kimodo-G1 worker")
    parser.add_argument("--kimodo-socket", default="/home/useru/.ssh/sockets/professor-voice")
    args = parser.parse_args()
    instructor = f"http://127.0.0.1:{args.service_port}"
    relay = f"http://127.0.0.1:{args.bridge_port}"
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(TemporaryDirectory(prefix="virtual-instructor-wave-")))
        if args.kimodo_spool:
            wsl = ["wsl.exe","-d","Ubuntu-24.04","--exec"] if os.name == "nt" else []
            command = [*wsl,"ssh","-T","-S",args.kimodo_socket,"-o","BatchMode=yes","hpc"]
            actions = Spool(command,args.kimodo_spool)
        else:
            actions = LearnedAction(scratch)
        voice = DisplayVoice(VOICE)
        stack.callback(voice.close)
        sim = Simulation(actions, scratch / "physics", cospeech=CoSpeech(SPEECH_BUNDLE),
                         preflight=False, mix_speech=True)
        stack.callback(sim.close)
        serve_thread(stack, ThreadingHTTPServer(("127.0.0.1",args.bridge_port),handler(sim,voice)))
        tutor = f"http://127.0.0.1:{args.tutor_port}"
        app = start_laptop_instructor(stack, scratch, args.service_port, tutor, relay,
                                      preview_tutor=args.output is None)
        output = args.output

        def record_once():
            nonlocal output
            if output is not None:
                destination, output = output.resolve(), None
                try:
                    capture(instructor, relay, voice, sim, scratch, destination)
                except Exception:
                    import traceback
                    traceback.print_exc()
                    print("Wave capture retained at", scratch, flush=True)

        display, _ = serve(WEB, instructor, "127.0.0.1", args.port,
                           recognizer=LocalWhisper.for_laptop(WEB), voice_media=relay)
        preview(display, sim, stack)
        serve_thread(stack, display)
        print(f"Private wave demo at http://127.0.0.1:{args.port}/ with language inference on the Uno Q", flush=True)
        maintain_tutor(app, scratch, args.tutor_port, record_once)


if __name__ == "__main__":
    main()
