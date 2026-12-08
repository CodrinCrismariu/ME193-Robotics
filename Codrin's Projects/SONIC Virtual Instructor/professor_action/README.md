# professor_action: the laptop side of the professor

This package runs everything on the laptop: the demo page, the live G1 simulation, action generation and selection, and the G1 presentation. The board-side and shared runtime (voice, face, speech recognition, turn logic) is in [`head_display/`](../head_display/README.md). Earlier experiments from this folder are in [`archive/professor_action/`](../archive/README.md); the previous README is [docs/history/professor_action-README.md](../docs/history/professor_action-README.md).

**Start here:** [`live_demo.py`](live_demo.py) → [`wave_demo.py`](wave_demo.py) → [`head_display/live_turn.py`](../head_display/live_turn.py).

## Live demo

| File | What it does |
|---|---|
| [`live_demo.py`](live_demo.py) | Entry point (`python -m professor_action.live_demo`, or **Start Live Demo.cmd**). Connects to the Uno Q tutor, starts the voice, the action worker, the G1 simulation and the page server on port 8774. |
| [`live_page.html`](live_page.html) | The page: face on the left, G1 on the right, "Under the hood" strip below. `?record=1` / `?record=audio` add the recording mode used for the README video. |
| [`wave_demo.py`](wave_demo.py) | Shared plumbing: tunnel to the board (`maintain_tutor`), `LearnedAction` (text-to-motion in a worker process), the simulation loop. |
| [`action_select.py`](action_select.py) | Best-of-N: samples 10 candidate motions, keeps those that pass the action family's kinematic test, picks the largest margin. See [docs/motion](../docs/motion/README.md). |
| [`hybrid_motion.py`](hybrid_motion.py), [`human_cospeech.py`](human_cospeech.py) | Co-speech gestures and the smooth handoff between speech gestures and commanded actions. |
| [`bow_recovery.py`](bow_recovery.py) | Guard for the return to standing after a bow. |
| [`rehearsal_camera.py`](rehearsal_camera.py), [`sim_scene.py`](sim_scene.py) | Renders the MuJoCo G1 for the page. |
| [`make_fillers.py`](make_fillers.py) | Pre-renders the "Hmm." / "Okay." fillers (with mouth tracks) that play right after "Hey Chris, …". |
| [`display_voice.py`](display_voice.py) | Runs the professor voice (Pocket TTS) beside the display. |

## Action model data and benchmarks

| File | What it does |
|---|---|
| [`kimodo_teacher.py`](kimodo_teacher.py) | Generates teacher demonstrations with NVIDIA Kimodo (on the cluster). |
| [`action_captions.py`](action_captions.py) | Teacher prompts and the casual spoken aliases the student is trained on. |
| [`kimodo_v2_data.py`](kimodo_v2_data.py) | Filters teacher takes through SONIC physics and encodes the keepers into `data/action-v2.npz`. |
| [`action_bench.py`](action_bench.py) | Held-out benchmark: N requests per action, counts right action + balanced. |
| [`contact_sheet.py`](contact_sheet.py), [`novel_eval.py`](novel_eval.py), [`contact_protocol.py`](contact_protocol.py) | Visual checks and label audits. |
| [`stack_bench.py`](stack_bench.py), [`silence_audit.py`](silence_audit.py), [`silence_review.py`](silence_review.py), [`stack_recording.py`](stack_recording.py) | Timing and quiet-motion audits of recorded runs. |

## G1 presentation and hardware

Used by [g1_presentation/](../g1_presentation/README.md) (iPhone face + laptop + real or simulated G1).

| File | What it does |
|---|---|
| [`g1_session.py`](g1_session.py), [`rehearsal_session.py`](rehearsal_session.py) | Owns the G1 motor session; picks the network link. |
| [`g1_wire.py`](g1_wire.py), [`jetson_motion_link.py`](jetson_motion_link.py), [`g1_feedback_plant.py`](g1_feedback_plant.py) | DDS transport to the robot and SONIC reference streaming using measured joint/IMU feedback. |
| [`g1_dds_simulator.py`](g1_dds_simulator.py) | MuJoCo G1 behind the same DDS interface, for loopback rehearsal. |
| [`presentation_sim.py`](presentation_sim.py), [`presentation_phone.py`](presentation_phone.py), [`presentation_pairing.py`](presentation_pairing.py), [`presentation_start.ps1`](presentation_start.ps1), [`presentation_observer.html`](presentation_observer.html) | Phone-driven presentation: pairing QR, HTTPS API, observer page. |
| [`kimodo_bridge.py`](kimodo_bridge.py), [`kimodo_board_demo.py`](kimodo_board_demo.py), [`echo_coordinator.py`](echo_coordinator.py), [`reach_benchmark.py`](reach_benchmark.py), [`reach_transfer.py`](reach_transfer.py) | Earlier motion paths still used by the presentation and its recordings. |

## Tests

```powershell
.venv\Scripts\python -m pytest professor_action head_display
```
