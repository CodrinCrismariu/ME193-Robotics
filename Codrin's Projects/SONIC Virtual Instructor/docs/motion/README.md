# Motion: from a text action to a physically simulated G1

This page explains how a spoken request like *"Hey Chris, take a bow"* becomes a whole-body movement of a
simulated Unitree G1, and how the robot keeps gesturing while it talks. It covers the live path, the co-speech
gestures, how the models were trained, and the measured results.

All numbers come from the code, result files or the project log
([`docs/REDESIGN_GOAL.md`](../REDESIGN_GOAL.md), "Status log"). Each one names its source. Anything not verified
is marked **unverified**.

---

## 1. The idea in three parts

**A diffusion model generates the motion.** A diffusion model starts from pure random noise shaped like a motion
clip. Here that is 100 frames × 35 numbers: 4 s at 25 Hz, each frame holding pelvis tilt and 29 joint angles.
It then removes the noise in a few steps. At every step a neural network looks at the noisy clip and the text
("Bow") and estimates what the clean motion should be. The sampler moves the clip part of the way toward that
estimate. After 8 steps the noise has become a motion that fits the text. A different starting noise gives a
different bow, so the model can produce many variations of one request.
([`motion/action_diffusion_v2.py`](../../motion/action_diffusion_v2.py), [`head_display/action_v2.py`](../../head_display/action_v2.py))

**Generate several candidates and keep the best one.** A generated motion can look like the request and still be
weak: a wave with tiny sweeps, or a clap where the hands never meet. Sampling is cheap, so the laptop generates
10 candidates at once. It scores each one with a simple geometric test for that action (for example "how big
is the second-largest wave sweep") and keeps the best. Clap candidates are also run through the physics
simulator, because the geometric test did not predict whether a clap would survive tracking.
([`professor_action/action_select.py`](../../professor_action/action_select.py))

**SONIC turns the motion into physics.** The generated clip is only a *reference*: a list of target poses with
no forces and no balance. SONIC is NVIDIA's learned whole-body tracking controller for the G1. Every 20 ms
(50 Hz), its **encoder** reads the next 1 s of the reference plus the robot's measured orientation and compresses
them into a 64-number token. Its **decoder** reads that token plus the last 10 ticks of measured joint states and
outputs joint targets. A PD loop turns those targets into torques in MuJoCo. Because only the controller's
torques move the robot, the motion stays physically consistent. If the robot can't follow a reference, it lags
or loses balance, and the checks catch that.
([`motion/sonic.py`](../../motion/sonic.py), [`motion/sonic_reference.py`](../../motion/sonic_reference.py);
observation layout follows NVIDIA's published [GEAR-SONIC G1 demo](https://nvlabs.github.io/GEAR-SONIC/js/policy.js))

---

## 2. Live path at a glance

```mermaid
flowchart LR
    Q["Student: 'Hey Chris, bow<br/>and then explain X'"] --> T["Uno Q tutor (LFM2.5 + chris-v1 LoRA)<br/>streams text + move(description='Bow')"]
    T --> LT["live_turn.run_live<br/>anchor = words spoken so far<br/>sequential vs 'while'"]
    LT -->|"description"| W["LearnedAction worker process<br/>(wave_demo.py)"]
    subgraph Gen["Text-to-motion (laptop CPU, ONNX)"]
      W --> E["MiniLM sentence embedding<br/>(action_text.CaptionEncoder)"]
      E --> S["Snap: blend with nearest<br/>training caption (FamilyIndex)"]
      S --> D["Action diffusion v2<br/>10 candidates, 8 denoising steps"]
      D --> R["Rank by family's kinematic test<br/>(action_bench.judge)<br/>clap: simulate top 3"]
    end
    R --> A["kimodo_bridge.assemble<br/>approach 0.6 s + motion + return + hold"]
    A --> P["Simulation.prepare<br/>reference check (balance, joint steps)"]
    P --> SIM["Simulation.run, 50 Hz<br/>SONIC encoder -> decoder -> PD -> MuJoCo"]
    LT -->|"phrases + FLUSH / hold_until"| V["Voice (Pocket TTS) + face"]
    V -->|"speech wav + word times"| CS["CoSpeech block diffusion<br/>(hybrid-cospeech)"]
    CS --> SIM
```

Owners of the robot at any moment (one of three, chosen per tick in `Simulation.run`): **kimodo** (a commanded
action), **speech** (co-speech gestures), **listening** (standing stance). Each switch uses a measured-state
join, described in section 4.

---

## 3. The live path step by step

### 3.1 Tool call → description

The fine-tuned tutor on the Uno Q streams a reply with inline tool calls, for example
`That's a great question. Now I will bow. <|tool_call_start|>[move(description="Bow")]<|tool_call_end|> ...`
([`head_display/live_turn.py`](../../head_display/live_turn.py) docstring). `run_live` counts the words already
spoken and attaches that count to the call as its *anchor*. It then submits `LiveActions.request(description,
anchor_words, sequential)`.

### 3.2 Text → candidate motions (action diffusion v2)

| Step | What happens | Where |
|---|---|---|
| Embed | The description is lower-cased and embedded with the frozen **all-MiniLM-L6-v2** sentence model (384 numbers, mean-pooled, unit length). The same encoder built the training set, so train and runtime always match. | [`head_display/action_text.py`](../../head_display/action_text.py) |
| Snap | `FamilyIndex.lookup` finds the nearest of the 198 training captions by cosine similarity. If similarity ≥ 0.55, it (a) reads off the action *family* (bow, wave, …) and (b) conditions on the normalized sum of the description's embedding and that caption's embedding. This pulls odd wording toward wording the model knows. Below 0.55: no family, own embedding only. | [`professor_action/action_select.py`](../../professor_action/action_select.py) |
| Denoise | `ActionV2.sample`: DDIM-style sampler, batch of N candidates. **Classifier-free guidance** with scale 2.0: each step runs the network with the text and with a learned "no caption" vector, then pushes the result further in the direction the text adds (`uncond + 2.0 × (cond − uncond)`). | [`head_display/action_v2.py`](../../head_display/action_v2.py) |
| Decode | Output = 100 frames × 35 channels (6 numbers for pelvis tilt relative to the start heading + 29 joint angles) at 25 Hz, converted to G1 `qpos` with a fixed standing root height of 0.789 m. | [`head_display/motion_features.py`](../../head_display/motion_features.py) |

Live settings (environment variables read in [`professor_action/wave_demo.py`](../../professor_action/wave_demo.py)):

| Variable | Default | Meaning |
|---|---|---|
| `INSTRUCTOR_ACTION_V2` | `checkpoints/action-v2mv-30k` when started through `live_demo` (set it empty to get the older v1 edge-motion model) | Folder of the v2 bundle, e.g. `checkpoints/action-v2mv-30k` |
| `INSTRUCTOR_ACTION_CANDIDATES` | 10 | Candidates sampled per request |
| `INSTRUCTOR_ACTION_STEPS` | 8 | Denoising steps |
| `INSTRUCTOR_ACTION_FIRST` | 0 (off) | "Adaptive" mode: sample this many first, the rest only if none is confident. Off because it was worse on point/beckon (REDESIGN_GOAL 2026-12-07 evening). |

Generation runs in a separate worker process (`LearnedAction`, a `ProcessPoolExecutor` with one spawned process).
This keeps its Python/MuJoCo work from blocking the voice thread. The REDESIGN log (2026-12-06, later) reports
that this cut the post-action audio gap from 2.05 s to 0.8–1.1 s.

### 3.3 Candidate selection: kinematic test, then physics for clap

`action_select.scored` replays each candidate's *reference* poses (no physics) and grades them with
`action_bench.judge` for the family found by the snap:

| Family | "Right action" test (body frame, pelvis-relative) | Margin used for ranking |
|---|---|---|
| bow | torso pitch peak ≥ 15°, final pitch < 10° | peak pitch |
| nod | ≥ 1 pitch peak (height 3°, prominence 2.5°), max pitch < 25° | largest pitch prominence |
| wave | raised wrist ≥ 0.05 m above shoulder, ≥ 0.07 m above the other, ≥ 2 sideways sweeps | size of the 2nd-largest sweep |
| beckon | wrist ≥ 0.25 m forward, ≥ 2 forward/back pulls | size of the 2nd-largest pull |
| high five | active wrist rise > 0.12 m, > 0.15 m above the other, > 0.15 m forward | rise difference between hands |
| point | reach > 0.40 m for ≥ 25 frames, hand roughly level | frames held + 100 × extra reach |
| clap | ≥ 2 hand closures in front of the body | number of closures |
| shrug | hands spread > 0.10 m and both wrists lift > 0.08 m | smaller of the two excesses |

Every action must also be **balanced**: pelvis never below 0.60 m, no joint step > 18° per frame, final torso
pitch < 12°. ([`professor_action/action_bench.py`](../../professor_action/action_bench.py) `judge`)

Ranking: passing candidates first, then the largest margin, then the smallest joint step. The margin comes first
because, as the code comments say, "preferring smooth candidates picked the weakest motions".
If no family was found, only balance is checked.

**Clap is special** (`VERIFY = {"clap"}`). The hands' collision shapes meet at about 5.5 cm, so fast closures are
lost at random during tracking. For clap, the top 3 passing candidates are simulated with SONIC in rank order. The
first one whose *simulated* motion still claps moves to the front. The simulation stops 15 frames into the return
to rest. (`action_select.verify`; calibration files `runs/action-bench/margin-calib*.json`)

### 3.4 Retarget and reference assembly

There is no separate retargeting step: the model already outputs G1 joint angles, because it was trained on G1
motions from Kimodo. `kimodo_bridge.assemble` ([`professor_action/kimodo_bridge.py`](../../professor_action/kimodo_bridge.py))
then:

1. Resamples to 50 Hz (`reference_track.to_control_rate`, linear joints + quaternion slerp) and rotates the
   heading to match the robot's current heading.
2. Rejects the clip if any joint goes more than 0.14 rad past its limit, otherwise clips to limits.
3. Adds a 0.6 s smooth **approach** from the current pose, a 0.6 s **return** to the rest pose `REST`, and a 0.6 s
   stationary **hold**. Both use the quintic ease `t³(10 − 15t + 6t²)`.

For a 4 s clip this gives 30 + 200 + 30 + 30 = 290 ticks ≈ **5.8 s** of robot motion. This is derived from the
code, not measured.

`Simulation.prepare` then grades the assembled reference (balance, joint-step limit, action-specific checks in
`assess`). In the live demo the bridge is built with `preflight=False, mix_speech=True`
([`professor_action/live_demo.py`](../../professor_action/live_demo.py)). That means the bridge checks the
*reference* kinematically and does not run a second full simulation. The physics check for clap happens earlier,
in selection. If the check flags a problem, `live_turn` cancels the action with "motion check failed".

### 3.5 SONIC tracking in MuJoCo

`Simulation.run` is the 50 Hz control loop. `next_policy_tick` sleeps to a 20 ms deadline. On each tick it:

1. picks the owner (action plan, speech track or listening stance);
2. builds the encoder observation for the current reference frame: 10 future frames, 5 ticks apart (a 1 s
   look-ahead), of joint positions, joint velocities and orientation relative to the *measured* base
   (`Reference.token`, `sonic_reference.reference_inputs`);
3. runs the SONIC encoder → 64-number token, then the decoder (token + 10 ticks of measured history: gyro,
   joints, velocities, previous action, gravity) → joint targets around `REST`;
4. applies PD torques (`KP`, `KD`, clipped to per-joint limits) for `1/(50·dt)` MuJoCo substeps
   (`G1Simulation.step` in [`motion/sonic.py`](../../motion/sonic.py)).

[`motion/reference_track.py`](../../motion/reference_track.py) is the offline version of the same idea: it warms the
controller into the first pose over 55 ticks, then tracks a whole clip.

### 3.6 Timing with speech: sequential vs "while"

The user's request (not the tutor's) decides the timing ([`head_display/live_turn.py`](../../head_display/live_turn.py)):

- `actions_during_speech(request)` is true if the request contains *while*, *as you (are)*, *during*,
  *at the same time*, *simultaneously* or *meanwhile*.
- **"While" action** ("nod while you explain"): the action starts as soon as it is generated. Speech never pauses.
  It does not wait for its anchor word, because the tutor sometimes puts the call at the end of its reply.
- **Sequential action** (everything else: "bow", "bow and then explain"): the source generator yields
  `phrases.FLUSH`. That forces the voice to speak every word held before the call
  ([`head_display/phrases.py`](../../head_display/phrases.py)). The action starts once all those words have
  played (`_start_time(..., sequential=True)`). `wait_until_nearly_done` lets the next phrase be synthesized
  during the last 3 s of the action. `stream.hold_until = ends_at − 0.3` holds its playback until the body
  reaches its final stationary 0.3 s.

During a "while" action, `mix_speech` lets co-speech gestures continue in the **quiet arm**
(`hybrid_motion.free_speech_arm`). If one arm does the action (90th-percentile excursion ≥ 0.32 rad) and the
other moves less than half as much, the quiet arm follows 55% of the speech gesture's offset, smoothed per tick.
At the end, speech may take over the action's last 0.6 s hold after 0.3 s (15 ticks), so the tracker settles
before the handoff (`Simulation.run`).

---

## 4. Co-speech gestures and the listening stance

**What it does.** While the professor talks, a second, smaller diffusion model generates upper- and lower-body
gestures from the speech audio and the meaning of the words. It produces short blocks one after another, so the
gestures follow the voice.

**How** ([`professor_action/hybrid_motion.py`](../../professor_action/hybrid_motion.py) `CoSpeech`,
[`head_display/block_runtime.py`](../../head_display/block_runtime.py), [`motion/block_motion.py`](../../motion/block_motion.py)):

- Input features at 12.5 Hz: word-meaning features over the timed words (`speech_features.Meaning`) plus acoustic
  features of the 16 kHz audio. Features are zeroed where no voice is audible.
- `BlockMotion` is a conditional diffusion model over the **next 4 frames** (`BLOCK=4`), conditioned on the
  features and the **last 8 generated frames** (`PAST=8`). It also has a "continuation" head (a guess of the next
  frames from the recent past) and a "voicing" head (how much speech activity calls for motion).
- The deployed bundle outputs 93 channels: 64 SONIC-token channels + 29 G1 joints
  (`checkpoints/professor-action/hybrid-cospeech/provenance.json`: 1,179,884 parameters, "Tufts training 7646252,
  original 93-channel full-body export"; the file also lists SHA-256 hashes of the four exported files).
  `CoSpeech` uses the 29 joint channels.
- Post-processing: Gaussian smoothing in joint space (σ = 0.72 frames). `stabilize_support` runs a small inverse
  kinematics (IK) solve on the legs so both feet stay flat and planted while the pelvis shifts a little (≤ 1.7 /
  2.3 / 1.2 cm). Then PCHIP interpolation to 50 Hz and clipping to joint limits.
- The random seed is the hash of the speech waveform, so the same audio always gives the same gestures.

**Handoffs between owners** (`hybrid_motion.Entry`). When the owner changes (speech → action, action → speech,
anything → listening), the controller doesn't jump to the new reference. It measures the current joint position
and velocity error against the new reference, then fades that error out over `JOIN_TICKS = 27` ticks (0.54 s)
with a smooth polynomial weight. The first ticks of the new reference therefore start where the robot really is.

**Listening stance.** When nobody owns the robot, `Simulation.run` tracks a one-frame `stance` reference: the
`REST` pose with the robot's current upright heading. With a `CoSpeech` attached, it goes through the same encoder
and join as everything else. (`Simulation.__init__` copies leg joints from `cospeech.stance` when that attribute
exists. `CoSpeech` as written doesn't define it, so the live stance is `REST`. **Unverified at runtime.**)

**Measured smoothness** (REDESIGN_GOAL, 2026-12-07 evening): handoff velocity change 1.0–1.8°/tick against a p99 of
1.45–1.9 for plain co-speech, no isolated spikes, 4/4 runs. The strict "step ≤ 3° at the handoff tick" wording
of criterion A4 still failed about 1/3 of runs, because co-speech gestures already move at 3–5°/tick when the
action takes over (speed, not a jump). The A4 metric is still listed as an open decision.

---

## 5. Worked example: "bow" from tool call to robot

1. **Request.** "Hey Chris, bow and then explain …". No *while* word, so the bow is **sequential**.
2. **Tool call.** The tutor streams "Sure thing! Now I will bow." then `move(description="Bow")`. `run_live`
   records the anchor (words so far) and yields `FLUSH`, so "Sure thing! Now I will bow." is spoken.
3. **Generation (worker process).** "Bow" is embedded and snapped to its nearest training caption (the training
   aliases include "Bow" itself), so family = bow. 10 candidates × 8 denoising steps are sampled in one batch.
   Each is scored on torso pitch peak (≥ 15°) and recovery (< 10°). The deepest balanced bow wins.
   One bench example of a chosen bow: peak torso pitch 57.5°, final 0.7°, max joint step 3.0°, lowest pelvis
   0.74 m (`runs/action-bench/v2mv-30k-frozen-heldout2/report.json`, first row, caption "Bow for the audience
   please").
4. **Assembly.** 0.6 s approach + 4 s bow + 0.6 s return + 0.6 s hold ≈ 5.8 s (from the code).
5. **Start.** Once the spoken words before the call have played, `/overlay` arms the plan. SONIC tracks it at
   50 Hz, and the co-speech owner hands over through the 27-tick join.
6. **Resume.** The next phrase is synthesized during the bow. Its playback is held until 0.3 s before the bow's
   planned end.

**Measured timings** (all from the REDESIGN_GOAL status log):

| What | Value | Date / conditions |
|---|---|---|
| First scripted inline `move(Bow)`: generation, torso pitch, handoff steps | 1.1 s, 33°, 0.3° / 1.3°, no spikes | 2026-12-06, earlier v1 model, scripted tutor |
| Bench generation, frozen v2 setup (most actions) | 1.0–1.2 s (clap 2.9 s) | 2026-12-07 evening, laptop CPU |
| Generation on the live page (headless test browser, software WebGL) | 1.9–3.5 s (clap 7.6–9.5 s, later 3.7 s) | 2026-12-07 evening / night |
| Sequential bow: speech during the movement | 0 s; next phrase starts ~0.25 s before the return to rest ends | 2026-12-07 evening, scripted live page |
| "Bow and then explain" with the real Uno tutor: answer resumes | 0.38 s before the bow ends | 2026-12-07 night |
| "Nod/wave while you …": speech during the action | 5.3–5.9 s | 2026-12-07 night |
| First audio after a spoken "bow"/"clap" request (fine-tuned Uno tutor) | ~2.0 s | 2026-12-07 (later) |

---

## 6. How the motion models were trained

All training runs on the Tufts cluster (one low-priority GPU, `--nice=10000`), as required by
[`AGENTS.md`](../../AGENTS.md). Datasets, teacher weights and intermediate checkpoints stay there. Only the
selected bundles come back to the laptop.

### 6.1 Teacher data: Kimodo takes, filtered through SONIC physics

- **Teacher.** NVIDIA's [Kimodo](https://github.com/nv-tlabs/kimodo) text-to-motion diffusion model for the G1
  (`professor_action/kimodo_teacher.py`, 40 sampling steps, 8 samples per row by default in
  `cluster/kimodo-v2.sbatch`). It outputs G1 `qpos` trajectories with metadata (text, side, fps, seed).
- **Captions** ([`professor_action/action_captions.py`](../../professor_action/action_captions.py)).
  Round 1 (169 captions × 8) showed the teacher ignores bare verbs ("Shrug" 0/8) but follows body-level wording
  ("Lift both palms and shrug" 7/8). Round 2 therefore prompts the teacher only with body-level `TEACHER`
  captions (46 × 24). The student is trained on casual spoken **aliases** (`ALIASES`, e.g. "Give a friendly
  wave", "Up high, give me five") attached to every accepted take of that family (REDESIGN_GOAL 2026-12-07).
- **Physics filter** ([`professor_action/kimodo_v2_data.py`](../../professor_action/kimodo_v2_data.py)).
  Every take is assembled exactly as in the live path, tracked by SONIC in MuJoCo from standing, and graded with
  `action_bench.judge` (the demo families) or on balance only (other families). A take that asks for one hand
  must use that hand. Keepers are resampled and **mirrored** left↔right (with "left"/"right" swapped in the
  caption).

Accepted / generated takes per demo family (`data/action-v2.report.json`): bow 96/96, wave 167/376, high five
114/128, point 224/384, nod 122/216, shrug 153/240, clap 101/216, beckon 90/368. The resulting set
(`data/action-v2.npz`) holds **2,972 examples** over **198 captions**, each stored as 50 SONIC tokens
(64-d) *and* as 100 kinematic frames (35-d).

### 6.2 Action diffusion v2 ([`training/train_action_v2.py`](../../training/train_action_v2.py), [`cluster/action-v2.sbatch`](../../cluster/action-v2.sbatch))

- **Network.** A 6-layer transformer, width 256, 8 heads, over the 100 frames. Text and diffusion time are
  injected via FiLM (a learned per-layer scale and shift). About 5.09 M parameters (counted from
  `checkpoints/action-v2mv-30k/action-v2.pt`).
- **Noise schedule.** Cosine: noisy = cos(θ)·clean + sin(θ)·noise.
- **Training loss.** One caption is sampled per example per step from its alias list. The embedding gets small
  noise (0.02). The caption is dropped 10% of the time (that trains the "no caption" vector used for
  guidance). 24% of samples use very high noise levels (t ∈ [0.90, 0.998]). On top of the main loss there is
  a frame-to-frame **velocity loss** (`--diff-weight`, default 0.20).
- **Validation.** 10% of caption groups are held out whole, including all their samples and mirrors. The best
  validation loss is checkpointed. After training, the model is exported to two ONNX files: `action2-cond.onnx`
  (text → condition) and `action2-denoise.onnx` (one denoising step).
- **AdamW**, lr 4e-4, 500-step warm-up then cosine decay, batch 128, seed 193.

**Why "motion" target and v-prediction** (REDESIGN_GOAL 2026-12-07):

1. *Tokens → motion.* The first student predicted SONIC tokens. Those had to be rolled out by SONIC and then
   tracked again: two controller passes, which damp fast repeats. Accepted waves dropped from 10/10 to 3/10
   along that path, versus 9/10 when 25 Hz joint frames are tracked once. So the student now predicts kinematic
   frames (`--target motion`).
2. *x0 → v-prediction.* Predicting the clean motion directly still blurred fast back-and-forth motion.
   With **v-prediction** the network predicts `v = cos·noise − sin·clean`, a mix of noise and signal, and the
   clean estimate is recovered from it. This keeps fast repeats sharp. Best-of-6 held-out wave went from 6 to
   20/20 and beckon to 20/20.

Checkpoint configs (read from the `.pt` files; "step" = step of best validation loss):

| Bundle | Target | Prediction | Best step | Val loss |
|---|---|---|---|---|
| `action-v2-30k` | tokens | x0 | 22,000 | 0.122 |
| `action-v2m-30k` | motion | x0 | 24,500 | 0.127 |
| `action-v2m-60k` | motion | x0 | 30,500 | 0.132 |
| **`action-v2mv-30k`** (selected) | motion | v | 21,500 | 0.153 |
| `action-v2mv-60k` | motion | v | 17,000 | 0.158 |
| `action-v2mvd-60k` | motion | v | 19,000 | 0.158 |

Validation losses are not comparable across targets and prediction types. The `--diff-weight` used for `v2mvd`
is not recorded in the checkpoint (**unverified**).

### 6.3 Co-speech block model ([`training/train_block_motion.py`](../../training/train_block_motion.py), [`cluster/stream-motion.sbatch`](../../cluster/stream-motion.sbatch))

Trained on prepared, speaker-split [BEAT2](https://pantomatrix.github.io/EMAGE/) talking-motion retargets
(`data/cospeech.npz`). The training windows over-sample the moments that matter for a live speaker: speech
**ending**, **quiet** stretches, speech **resuming**, and the **terminal** silence at the end of a clip.
AdamW, lr 7e-4 with 100-step warm-up and cosine decay, batch 192, 8,000 steps by default, seed 193. The deployed
bundle comes from Tufts job 7646252 (per its `provenance.json`). The exact dataset version and flags for that job
are **unverified**.

---

## 7. Results: commanded actions on held-out phrasings

Criterion **A3**: ≥ 19/20 per action, with the right action, balanced, on the spoken cue
([`docs/REDESIGN_GOAL.md`](../REDESIGN_GOAL.md)). The bench generates the motion, tracks it with SONIC in MuJoCo
from standing, and grades the *simulated* motion with `action_bench.judge`. `HELDOUT` and `HELDOUT2` are
phrasings that are not in the training captions or aliases. `HELDOUT2` was written after all settings were
tuned on `HELDOUT` and used once to confirm the frozen setup.

| Setup (date) | Set | bow | wave | high five | point | nod | shrug | clap | beckon |
|---|---|---|---|---|---|---|---|---|---|
| v2-30k tokens, 1 sample (2026-12-07) | HELDOUT | 20 | 2 | 16 | 8 | 19 | 20 | 5 | 16 |
| v2m-30k motion, best-of-6 (2026-12-07) | HELDOUT | 20 | 6 | 18 | 13 | 17 | 20 | 18 | 12 |
| v2m-60k motion, best-of-6 (2026-12-07) | HELDOUT | 20 | 12 | 17 | 14 | 20 | 20 | 17 | 15 |
| v2mv-30k, snap, 10 cand. (2026-12-07 later) | HELDOUT2 | 20 | 20 | 19 | 20 | 20 | 20 | 17 | 20 |
| **v2mv-30k, snap, 10 cand., 8 steps, clap simulated (2026-12-07 evening)** | **HELDOUT2** | **20** | **20** | **20** | **19** | **20** | **20** | **19** | **20** |

All values are /20, from the REDESIGN_GOAL status log. The last row is **A3: 8/8 on HELDOUT2**. Its numbers match
`runs/action-bench/v2mv-30k-sel3-all10-h2/report.json`; the matching folder name is my inference. The fourth row
matches `runs/action-bench/v2mv-30k-frozen-heldout2/report.json`. On HELDOUT, the same final setup still had
beckon 13/20: one phrasing ("Tell me to come closer with your hand") is closer to clap captions than to any
beckon alias.

---

## 8. Commands

### Live demo (laptop)

```powershell
# live_demo selects checkpoints/action-v2mv-30k by default; set INSTRUCTOR_ACTION_V2 to try another bundle
.venv\Scripts\python.exe -m professor_action.live_demo        # then open http://127.0.0.1:8774/
# Testing without the board's MQTT/LED relay, or with scripted "#script [...]" replies:
.venv\Scripts\python.exe -m professor_action.live_demo --no-board-io --scripted
```

`Start Live Demo.cmd` runs the same module, so it gets the same default.

### Benchmark (laptop, CPU)

```powershell
python -m professor_action.action_select --data data/action-v2.npz --bundle checkpoints/action-v2mv-30k   # builds family-index.npz
python -m professor_action.action_bench --generator v2 --bundle checkpoints/action-v2mv-30k `
    --captions heldout2 --samples 20 --candidates 10 --snap --iterations 8 --out runs/action-bench/my-run
```

### Training (Tufts, from the private project checkout)

```sh
# 1. Teacher captions -> Kimodo takes (resumable; ROWS / OUTDIR / SAMPLES override the defaults)
python -m professor_action.action_captions --out data/professor-action/kimodo-v2-rows.jsonl
SAMPLES=24 sbatch cluster/kimodo-v2.sbatch
# 2. Physics filter + encode (tokens and 25 Hz motion frames, mirrors, alias matrix)
python -m professor_action.kimodo_v2_data --takes data/professor-action/kimodo-v2 --out data/action-v2.npz
# 3. Action diffusion v2 (the selected bundle used the motion target and v-prediction)
sbatch cluster/action-v2.sbatch --data data/action-v2.npz --target motion --pred v --steps 30000 --out checkpoints/action-v2mv-30k
# 4. Co-speech block model
sbatch cluster/stream-motion.sbatch
```

Step 1's `SAMPLES=24` matches "46 × 24" in the log. Whether round 2 was launched exactly this way, and the exact
flags for step 3 (`--steps 30000`, `--diff-weight`), are inferred from the bundle name and checkpoint config
(**unverified**). Copy only the selected ONNX bundle (`action2-cond.onnx`, `action2-denoise.onnx`, `action2.npz`,
`family-index.npz`) back to the laptop, and check free space first.

---

## 9. Files

| File | Role |
|---|---|
| [`motion/action_diffusion_v2.py`](../../motion/action_diffusion_v2.py) | Action diffusion v2 network (PyTorch), noise schedule, v-prediction, sampler |
| [`training/train_action_v2.py`](../../training/train_action_v2.py) | Training loop and ONNX export |
| [`head_display/action_v2.py`](../../head_display/action_v2.py) | Laptop ONNX runtime: caption → N candidate motions |
| [`head_display/action_text.py`](../../head_display/action_text.py) | MiniLM caption embedding (shared by training data and runtime) |
| [`head_display/motion_features.py`](../../head_display/motion_features.py) | 35-channel kinematic frame ↔ G1 `qpos` |
| [`professor_action/action_select.py`](../../professor_action/action_select.py) | Family lookup + snap, candidate ranking, clap physics check, `family-index.npz` builder |
| [`professor_action/action_bench.py`](../../professor_action/action_bench.py) | Geometric action tests (`judge`), caption sets, benchmark CLI |
| [`professor_action/wave_demo.py`](../../professor_action/wave_demo.py) | `LearnedAction` worker process and live settings |
| [`professor_action/kimodo_bridge.py`](../../professor_action/kimodo_bridge.py) | `assemble` (approach/return/hold), `Simulation` (plans, owners, 50 Hz loop) |
| [`motion/sonic.py`](../../motion/sonic.py), [`motion/sonic_reference.py`](../../motion/sonic_reference.py) | SONIC encoder/decoder wrappers, PD gains, MuJoCo stepping, reference observation |
| [`motion/reference_track.py`](../../motion/reference_track.py) | Offline tracking of a whole reference with warm-up |
| [`head_display/live_turn.py`](../../head_display/live_turn.py) | Tool-call handling, anchors, sequential vs "while" timing |
| [`head_display/phrases.py`](../../head_display/phrases.py) | Phrase splitting for the voice; `FLUSH` marker |
| [`professor_action/hybrid_motion.py`](../../professor_action/hybrid_motion.py) | `CoSpeech`, foot stabilization, quiet-arm mixing, measured-state joins |
| [`motion/block_motion.py`](../../motion/block_motion.py), [`training/train_block_motion.py`](../../training/train_block_motion.py) | Co-speech block diffusion model and training |
| [`professor_action/kimodo_teacher.py`](../../professor_action/kimodo_teacher.py) | Kimodo teacher generation and round-1 caption catalogue |
| [`professor_action/action_captions.py`](../../professor_action/action_captions.py) | Round-2 teacher prompts and spoken aliases |
| [`professor_action/kimodo_v2_data.py`](../../professor_action/kimodo_v2_data.py) | Physics filter, mirroring, dataset encoding |
| [`cluster/kimodo-v2.sbatch`](../../cluster/kimodo-v2.sbatch), [`cluster/action-v2.sbatch`](../../cluster/action-v2.sbatch), [`cluster/stream-motion.sbatch`](../../cluster/stream-motion.sbatch) | Tufts Slurm jobs |
| [`professor_action/live_demo.py`](../../professor_action/live_demo.py) | Live walk-up demo entry point |

Note: [`professor_action/README.md`](../../professor_action/README.md) describes the earlier token-based design on
the Uno Q (390 Kimodo trajectories, autoregressive token model). The live demo described here instead generates
actions on the laptop with action diffusion v2.

---

## 10. Open items (from the REDESIGN_GOAL log)

- Beckon phrasings in the first person ("Tell me to come closer…") need more aliases and a retrain.
- For "explain X while you bow", the fine-tuned tutor sometimes puts the call at the end or leaves it out. That
  needs a new LoRA round.
- A4 metric decision (handoff step vs velocity change). A7 tick timing under full load: p95 20.8 ms with one
  122 ms hiccup, measured on a speech-only window on 2026-12-06.
