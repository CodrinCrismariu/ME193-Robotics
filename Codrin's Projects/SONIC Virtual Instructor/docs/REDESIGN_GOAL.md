# Redesign goal: walk-up conversational professor (laptop + Uno Q, sim only)

Agreed 2026-12-06. Restore point: `git checkout baseline-2026-12-06` (local repo, never push: private material).

## What it should do

A student walks up to the laptop and says **"Hey Chris, ..."**. The professor answers in his own voice and
way of speaking, while the simulated Unitree G1 moves naturally, and performs any action requested in the
same breath ("That's a great question. Now I will bow." -> bows while continuing the explanation -> returns
to co-speech body language).

- One browser page on the laptop: camera-tracking face (BlazeFace gaze, blinks, eye drift, breathing,
  lip sync) on the left, live MuJoCo G1 on the right, collapsible "under the hood" strip below.
- Wake phrase "Hey Chris", accepted only while a face is close to the camera. One question per wake phrase.
  No follow-up window, no barge-in; mic gated while the professor speaks.
- Uno Q runs the LLM (LFM2.5-1.2B, llama-server): the single brain for spoken questions and MQTT.
  Speech is streamed with inline action calls. Answer length fits the question. Out-of-skill requests get
  a polite refusal, never garbage.
- Laptop runs ASR, Pocket TTS voice, co-speech motion, live text-to-motion for commanded actions,
  SONIC and MuJoCo. iPhone app untouched. Cluster for training only, never inference.
- MQTT spec (ws://test.mosquitto.org:8080, `ME193/q/codrin/cmd`): LED matrix, reply on topic `codrin`
  ("I am done"), `/status` with current activity, requested info such as yaw (simulated G1 IMU).
- Professor-style LoRA (from curated Chris-only text, names and contacts stripped) ships only if it
  matches or beats the base model on the tool and action tests. Adapter stays private.

## Acceptance criteria (iterate until all pass)

| # | Criterion | Bar |
|---|---|---|
| A1 | Wake phrase in a quiet room, face present | >= 19/20 detected, 0 false wakes in 10 min of normal talk nearby |
| A2 | Time from end of question to first audible sound (filler) / first real word | <= 0.7 s / <= 3.5 s median |
| A3 | Commanded actions (bow, wave, high five, point, nod, shrug, clap, beckon), generated live | >= 19/20 per action: right action, balanced, on the spoken cue |
| A4 | Action with speech, then return to co-speech motion | smooth: joint step at each handoff tick <= 3 deg and no isolated spikes (> 3 deg and > 2x both neighbours); timing follows the request: "bow while you explain" -> speech never pauses; "bow and then explain" (or no timing word) -> no speech during the action, reply resumes after it |
| A5 | Scripted 20-turn conversation (questions, commands, mixed, out-of-domain) | 20/20 sensible; out-of-domain requests politely refused |
| A6 | MQTT spec commands incl. `/status`, LED, "I am done", yaw | 10/10 |
| A7 | SONIC tick deadline under full load | p95 tick interval <= 22 ms, robot never falls |
| A8 | LoRA (if shipped) | >= base model on A5 and tool-call fixture |

Any action that cannot meet A3 after real effort falls back to a physics-checked preset, and is reported.

## Work order

0. Snapshot (done: tag `baseline-2026-12-06`).
1. Single laptop page + launcher without phone pairing (build on `professor_action/wave_demo.py`).
2. Wake phrase + face gate.
3. Inline action calls in the tutor stream (Uno) + executor that overlaps action and speech.
4. Live text-to-motion benchmark (both learned models) -> iterate to A3.
5. MQTT/status integration on the shared brain.
6. Speed: warm prefix, filler, phrase streaming, thread budget, per-stage timing in the strip.
7. Professor-style LoRA on the cluster -> evaluate on Uno -> ship or not.
8. Full acceptance run; iterate on failures.

Note on A4 (2026-12-06): the first wording (no step > 5 deg/tick anywhere) also failed plain co-speech, whose fast
elbow gestures run at 5-7 deg/tick for ~10 ticks. That is speed, not a discontinuity, so A4 measures handoffs and spikes.

## Status log

- 2026-12-06: Live page works end to end in headless Chrome with a fake mic and webcam: chatter without the wake phrase
  ignored, "Hey Chris, ..." accepted with a face near, reply streamed from the Uno and played (first audio 2.2-2.4 s
  after the command reaches the laptop, plus ~1 s browser Whisper). Scripted inline `move(Bow)` mid-reply: generated in
  1.1 s, started on its word, torso pitch 33 deg, handoffs 0.3 / 1.3 deg, no spikes (A4 pass for this case). MQTT plumbing
  (scripted tutor): /status, LED + single "I am done" on a custom topic, yaw value in the reply JSON all pass.
  Open: a 3.6 s audio gap after a short first phrase (long second sentence + CPU shared with action generation);
  the base Uno model writes markdown/emoji (now stripped) and never calls tools (LoRA pending); v1 action model was
  trained only on arms-up/bow/squat/spread/turn/wave, so point/clap/nod/beckon/shrug fail (v2 data generation pending).
- 2026-12-06 (later): starving-buffer phrase split + action generation in a worker process: post-action audio gap
  2.05 s -> 0.8-1.1 s; bow still starts on its word. Fillers ("Hmm." / "Okay." / "Ah, okay." / "Mm, let me think.",
  professor voice, `professor_action/make_fillers.py`) play when the wake phrase + question is accepted: 1.23 s after
  speech end (Whisper small.en decode ~1.0 s dominates; A2 filler target 0.7 s still open). Wake regex now needs a
  greeting or vocative ("Chris, ..."): synthetic-voice proxy 20/20 detected, 0/20 false wakes on near-miss chatter
  (not yet a real-mic test). A7: tick p95 20.8 ms, one 122 ms hiccup, no fall (speech-only window).
  Cluster chain (preempt partition, --nice, one GPU at a time): LLM dataset -> LoRA train -> Kimodo v2 takes;
  estimated start ~2026-12-07 23:00. Then: `professor_action.kimodo_v2_data` (physics + judge filter, encode),
  `training/train_action_v2.py`, bench with `action_bench --generator v2 --captions heldout --samples 20`.
- 2026-12-07: Cluster work ran in parallel on free preempt GPUs (user allowed several). Kimodo v2: round 1 (169
  captions x 8) showed the teacher ignores bare verbs ("Shrug" 0/8) but follows body-level wording ("Lift both palms
  and shrug" 7/8). Round 2 = body-level teacher prompts only (`action_captions.TEACHER`, 46 x 24); the student is
  trained on casual spoken aliases attached to every accepted take (`ALIASES`, sampled per step). 2972 examples.
  Token-target student (v2-30k) on held-out phrasings: bow 20, shrug 20, nod 19, high five 16, beckon 16, point 8,
  clap 5, wave 2 /20. Cause found: tokens -> rollout -> tracked again = two SONIC passes, which damp repeats
  (accepted waves 10/10 -> 3/10 through that path; 9/10 when 25 Hz joint frames are tracked once). Switched the
  student to kinematic frames (`head_display/motion_features.py`, `--target motion`); the live worker and bench
  now hand those frames to the tracker directly.
  LoRA: teacher = Qwen3-32B-AWQ (RTX 6000s were 230x slower than A100s with vLLM's fallback attention). 1216 train /
  64 val. Behaviour eval (`cluster/llm/eval_replies.py`), base -> chris-v1 (3 epochs): tool call when needed 0/25 ->
  24/25, no tools in plain talk 44/44 -> 43/44, first sentence <= 7 words 41/72 -> 71/72, stage directions 51 -> 0,
  median 126 -> 34 words. On the Uno: 7.6 tok/s. Installed as `models/chris-v1-Q4_0.gguf` via systemd drop-in
  `sonic-instructor-tutor.service.d/model.conf` (rollback: delete it, daemon-reload, restart). Model invents a yaw
  number after read_yaw (4/16 training examples did): runtime `YawGuard` drops those sentences; dataset now rejects them.
  Motion-target student + runtime best-of-6 (`professor_action/action_select.py`: family from the description's
  nearest training caption, candidates ranked by kinematic margin over the family test), held-out /20:
  30k: bow 20, shrug 20, high five 18, clap 18, nod 17, point 13, beckon 12, wave 6.
  60k: bow 20, shrug 20, nod 20, high five 17, clap 17, beckon 15, point 14, wave 12. Generation 1.3 s (6 candidates,
  4 threads). Next: v-prediction retrains (`--pred v`, `--diff-weight`), blocked on cluster re-login 2026-12-07.
- 2026-12-07 (later): v-prediction (`--pred v`) fixed the damped repeats: v2mv-30k best-of-6 held-out wave 6 -> 20,
  beckon -> 20. Runtime "snap" (blend the description's embedding with its nearest training caption) fixed odd
  phrasings for point. Settings were tuned on HELDOUT, so the frozen setup (v2mv-30k, snap, 10 candidates, 12 steps,
  1.8 s) was confirmed once on a fresh set `HELDOUT2`: bow 20, wave 20, point 20, nod 20, shrug 20, beckon 20,
  high five 19, clap 17 /20 -> A3 passes for 7/8; clap open. Live page with the fine-tuned Uno tutor + this setup:
  spoken "bow" and "clap" requests -> tool call, motion done, physics check clean, first audio ~2.0 s (a pre-redesign
  rule dropped the opening "Sure thing!", leaving 4.5 s of silence; kept now in live turns). Open: live generation
  2.6-2.9 s, so the move starts 1.0-1.3 s after its anchor word while speech continues.
- 2026-12-07 (evening): Action timing now follows the request (user preference, A4 reworded): "bow while you
  explain" keeps talking (action starts on its word); anything else ("bow and then explain", "bow") voices the words
  before the call, holds the reply during the action and releases it 2 s before the planned end
  (`live_turn.actions_during_speech`, `phrases.FLUSH`). Scripted live page: sequential bow/clap -> 0 s of speech during
  the movement (the next phrase starts ~0.25 s before the return to rest ends); "while" -> speech continues.
  Selection (`action_select.choose`): 8 denoising steps, 10 candidates; clap candidates are simulated (top 3, in rank
  order) because the kinematic clap test does not predict tracking (hands meet at ~5.5 cm, fast closes lost at
  random; `runs/action-bench/margin-calib*.json`). Tuned on HELDOUT (beckon 13: one phrasing, "Tell me to come closer
  with your hand", is nearer to clap captions than any beckon alias - needs first-person aliases + retrain), then
  confirmed once on HELDOUT2: bow 20, wave 20, high five 20, point 19, nod 20, shrug 20, clap 19, beckon 20 -> A3 passes
  8/8 on HELDOUT2. Bench generation 1.0-1.2 s (clap 2.9 s); on the live page with the headless test browser
  (software WebGL) 1.9-3.5 s (clap 7.6-9.5 s). An "adaptive" variant (4 first, early stop at calibrated margins,
  0.4 s) was worse on point/beckon and is off (`INSTRUCTOR_ACTION_FIRST`, `STRONG`).
  A4 during speech: speech takes over the action's final hold after 0.3 s (was 0) so the tracker settles first.
  Handoff velocity change 1.0-1.8 deg/tick (p99 of plain co-speech 1.45-1.9), no isolated spikes, 4/4; the literal
  "step <= 3 deg at the handoff tick" still fails ~1/3 of runs because co-speech gestures move at 3-5 deg/tick when
  the action takes over (speed, not a jump). Uno Q unreachable this evening (no adb, no answer at its IP); cluster
  login expired.
- 2026-12-07 (night), real Uno tutor + spoken requests through the page (headless test browser): sequential replies
  now synthesize the next phrase during the action but hold its playback until the body's final 0.3 s
  (`Turn.hold_until`): "bow and then explain" -> answer starts 0.38 s before the bow ends, "clap and then ..." 0.42 s;
  "nod/wave while you ..." -> 5.3-5.9 s of speech during the action. "While" actions now start as soon as they are
  generated (the tutor sometimes puts the call at the end of the reply). Clap check simulates up to 15 frames into the
  return (HELDOUT clap still 20/20, 2.7 s bench); live clap generation 3.7 s (was 5.4). Open: for "explain X while you
  bow" the fine-tune once put the call at the end and once omitted it -> next LoRA round needs "X while you <action>"
  examples; beckon first-person aliases; both need the cluster.
- 2026-12-07 (late): user tried the live demo with the real Uno tutor and is satisfied with the current state; current
  pauses before sequential actions accepted. Fixes: thinking fillers now carry a mouth track (make_fillers writes
  filler-N.json; laptop_voice plays it through the face; served bundle runs/uno-face/web/face.js rebuilt via
  head_display.package.build_face_player); live robot camera faces the G1 head-on (rehearsal_camera azimuth 180).
  Iteration paused at the user's request. Still open if resumed: LoRA round ("X while you <action>", beckon aliases),
  A2 filler latency, A1 real-mic/false-wake, A5 20-turn, A7 tick timing, A6 10/10, A4 metric decision.
- 2026-12-07 (night, MQTT check): real fine-tuned tutor over ws://test.mosquitto.org:8080, ME193/q/codrin/cmd, 10
  command types x 2 rounds = 20/20 (status both ways, spec LED + "I am done", custom text/topic/message, yaw on
  topic, casual yaw, yaw + done, bow + done, JSON envelope); 5-12 s per command. Fixes: turns play on the server
  clock when no face page is polling (service.headless_player; before, every MQTT turn failed after 90 s with the
  page closed); "on topic codrin." no longer publishes to "codrin."; acks wait for the LED matrix to confirm and
  carry the measured yaw instead of the tutor's placeholder. Uno relay copy updated
  (~/.local/share/sonic-board-io/mqtt_service.py, backup *.bak-20261207). A6 passes on this set.
