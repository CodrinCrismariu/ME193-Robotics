# The face: 3D head, lip sync, blinking and gaze

The professor appears as a 3D head in a laptop browser page. It moves its mouth in time with the cloned voice, blinks, breathes and turns toward whoever is standing in front of the laptop camera.

The design is simple:

- **The head is a single 3D model file** (`professor.glb`). It contains ten "morph targets": pre-baked versions of the face with one feature moved, such as "jaw open" or "eyes closed". The browser blends these shapes each frame. It never runs a physics simulation or a skeleton.
- **The lip sync is computed ahead of time, per phrase, from the audio.** Whenever the system produces a phrase of speech, it also writes a small `face.json`: nine mouth numbers per frame at 25 frames per second. The browser plays the WAV and reads the matching row of numbers from the audio clock.
- **Blinks, breathing, idle drift and gaze are generated live in the browser.** A small camera face detector supplies the gaze target.

This page covers the live system. It also points out older experiments that are still in the repo.

---

## 1. The big picture

```mermaid
flowchart LR
  subgraph Offline["Offline, once (modeling workstation)"]
    V["Vincent character<br/>(Blender Studio, CC BY 4.0)<br/>edited in character/human_base/"] --> NB["Vincent-professor-neutral.blend"]
    NB -->|"Blender: head_display/capture.py<br/>pokes each mouth control"| CAP["runs/uno-face/build/capture/<br/>native.npz + calibration.npz"]
    CAP -->|"head_display/build_face.py<br/>(human_base/portable.py)"| GLB["professor.glb<br/>9 mouth morphs + Blink"]
    BEAT2["BEAT2 speech + facial capture"] -->|"character/clay_portrait/bind_train_acoustics.py"| AC["portrait-acoustic-face.npz"]
    VID["consented speaker video"] -->|"character/human_base/measure_speaker.py<br/>character/human_base/fit_speaker.py"| MP["vincent-reference-mouth.npz"]
  end
  subgraph PerPhrase["Per spoken phrase (Uno Q or laptop)"]
    WAV["voice.wav + voice.json"] --> T["head_display/articulation.py<br/>timeline()"]
    AC --> T
    MP --> T
    CAP --> T
    T --> FJ["face.json<br/>25 fps x 9 weights"]
  end
  subgraph Browser["Laptop browser (/talk)"]
    FJ --> PL["player.js<br/>Web Audio clock"]
    WAV --> PL
    CAM["webcam"] --> AT["attention.js<br/>BlazeFace + PortraitAttention"]
    PL --> PS["portrait_scene.js<br/>three.js render"]
    AT --> PS
    GLB --> PS
  end
```

---

## 2. Live files

| File | Role |
| --- | --- |
| [`head_display/face.js`](../../head_display/face.js) | Page entry point. Wires up the scene, the audio player, the camera and the microphone, then runs the draw loop. |
| [`head_display/portrait_scene.js`](../../head_display/portrait_scene.js) | three.js scene: loads `/professor.glb` and sets up the camera, lights and neck pivot. `render()` applies mouth weights, head pose, eye rotation and blink. |
| [`head_display/player.js`](../../head_display/player.js) | `PhrasePlayer`: fetches `voice.wav` + `face.json` for each phrase and schedules them on one Web Audio clock. It reports which clip is playing and how far into it. |
| [`head_display/attention.js`](../../head_display/attention.js) | `AudienceCamera` (MediaPipe BlazeFace detector on the webcam), `chooseFace`, and `PortraitAttention` (blinks, breathing, idle drift, gaze easing). |
| [`head_display/laptop_voice.js`](../../head_display/laptop_voice.js) | Microphone, "Hey Chris" wake phrase, the face gate, and "thinking" filler clips that also carry a mouth track. |
| [`head_display/index.html`](../../head_display/index.html) | The page shell (canvas, buttons). |
| [`head_display/package.py`](../../head_display/package.py) | `build_face_player()` bundles the JS with esbuild into `runs/uno-face/web/`. `main()` builds the full Uno Q tarball. |
| [`head_display/articulation.py`](../../head_display/articulation.py) | `timeline(wav, calibration)` turns audio into the `face.json` track. |
| [`character/clay_portrait/bind_acoustics.py`](../../character/clay_portrait/bind_acoustics.py) | Acoustic model: audio, then phonemes and mouth channels at 50 Hz. |
| [`character/human_base/mouth_profile.py`](../../character/human_base/mouth_profile.py) | Speaker-specific readout: phoneme/acoustic features, then 7 mouth measurements plus contact and teeth terms. |
| [`head_display/capture.py`](../../head_display/capture.py) | Blender script: samples the face's mouth controls and eyelids into `native.npz` and `calibration.npz`. |
| [`head_display/build_face.py`](../../head_display/build_face.py) | Writes the face-only `professor.glb` with the sampled morph targets. |
| [`character/human_base/portable.py`](../../character/human_base/portable.py), [`portable_capture.py`](../../character/human_base/portable_capture.py), [`vincent_lips.py`](../../character/human_base/vincent_lips.py) | Helpers used by the two scripts above. These are the GLB writer, the Blender mesh capture and the mouth-rig solver. |
| [`films/explainer/face_frames.py`](../../films/explainer/face_frames.py) | Renders the same face lip-syncing the explainer film's narration. |
| [`g1_presentation/ios/`](../../g1_presentation/ios/README.md) | Native iPhone client that renders the same GLB with SceneKit. |
| [`professor_action/live_page.html`](../../professor_action/live_page.html) | Walk-up demo page. It embeds the face as an iframe: `/talk?welcome=off&playback=prepared&wake=chris`. |

Checkpoints used at runtime are bundled by `package.py` (`weights` list). They are `checkpoints/portrait-acoustic-face.npz`, `portrait-cmudict.dict.gz`, `portrait-phoneme-shapes.npz` and `vincent-reference-mouth.npz`. The rig calibration is `runs/uno-face/build/capture/calibration.npz`.

---

## 3. How the face is built and served

### 3.1 The browser bundle

`face.js` imports the other four modules plus three.js. `build_face_player()` in [`package.py`](../../head_display/package.py) bundles them:

- It runs `node` with esbuild from `assets/tools/spark-renderer` (that folder's `node_modules` supplies esbuild and three). It feeds `head_display/face.js` on stdin and writes one minified `runs/uno-face/web/face.js`.
- It copies `index.html` and `speech_input.js` (as `speech-input.js`), and copies `asr_worker.js` to `web/display/asr-worker.js`.
- It does **not** produce `professor.glb`. That file comes from the asset pipeline below and already sits in `runs/uno-face/web/`.

The laptop server maps `/talk` → `index.html`, `/face.js`, `/professor.glb` and `/speech-input.js` to those files ([`display_server.py`](../../head_display/display_server.py) `STATIC`, and [`service.py`](../../head_display/service.py) on the board). The page variants are chosen by URL:

| URL | Behaviour (from `face.js`) |
| --- | --- |
| `/talk` | Laptop mode: microphone on, face, playback. |
| `/talk?wake=chris` | Wake-phrase mode: the camera starts with the mic and the face gate is active. |
| `/talk?output=face` | Face-only display (e.g. a mounted iPad). No mic. The camera can be enabled for gaze. |
| `/talk?output=ipad` | Microphone-only view. It does not play replies. |
| `?near=0.008` | Face-gate threshold (face area as a fraction of the camera frame). Default `.008`. |
| `?playback=prepared\|early\|continuous\|responsive\|buffered` | Player buffering strategy (`player.js`). |

### 3.2 Rendering (`portrait_scene.js`)

`createPortrait(canvas)` loads the GLB and does the following:

- **Collects the parts it will move.** It takes every mesh with morph targets, every mesh whose morph dictionary contains `Blink`, and the meshes with material `vincent_eyeball` (the eyes rotate as rigid balls).
- **Frames the head.** It computes bounds from the actual vertices, not the glTF bounding box, because signed morphs inflate the box. It places a neck **pivot** at 21% of the head height from the bottom, then crops below the jaw so the neck runs off the screen edge.
- **Uses an orthographic camera.** This avoids perspective distortion, so the face reads like a portrait. Lighting is a soft "room" environment, a hemisphere light and three directional lights (one shadowed key light) with AgX tone mapping. The exact intensities are in the file.
- **`render(data, seconds, attention)`** runs each frame:
  1. Mouth: `f = seconds * data.fps`. It linearly interpolates rows `floor(f)` and `floor(f)+1` of `data.weights` and writes them into `morphTargetInfluences`.
  2. Head: it rotates the pivot by `attention.yaw/pitch/roll` and raises it by `attention.rise` (breathing).
  3. Eyes: it rotates each eyeball by `eyeYaw/eyePitch` relative to its neutral orientation.
  4. Blink: it sets the `Blink` morph to `attention.blink`.

The draw loop in `face.js` runs on `requestAnimationFrame` but skips frames closer than 30 ms apart, so it renders at most about 33 fps. It also pauses when the tab is hidden.

### 3.3 How the GLB was produced (asset pipeline)

**Intuition.** The professor's face is an edited version of a professionally rigged Blender character, Blender Studio's **Vincent** ([source](https://studio.blender.org/characters/vincent/v1/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Its full rig is far too heavy for a browser: [character/human_base/README.md](../../character/human_base/README.md) reports 2,263 bones and 57 shape-key blocks. The pipeline therefore measures the rig once and keeps only what speech needs. Each mouth control is moved by a small step, and the resulting change in the face surface is saved. That set of surface changes is the morph targets.

**How.**

1. **Sculpt / likeness edit** ([`character/human_base/`](../../character/human_base/README.md), e.g. `sculpt_vincent.py`, `paint.py`, `materials.py`). The work happens on Vincent's own mesh, guided by the clay artwork. The result is `runs/phrasing-review/human-base/Vincent-professor-neutral.blend`.
2. **Capture** ([`head_display/capture.py`](../../head_display/capture.py), runs inside Blender):
   - It evaluates the head, hair and both eyeballs (subdivision level 1) and saves their geometry.
   - It builds `VincentLips` ([`character/human_base/vincent_lips.py`](../../character/human_base/vincent_lips.py)). This drives **9 controls**: jaw rotation plus 8 lip/corner/chin bone groups. It also measures 9 lip and chin landmark distances and records the rig's **response matrix**, i.e. how each landmark moves per unit of each control.
   - For each control, it applies a step (jaw 0.13, others 0.006) and stores the surface change in `native.npz`. The jaw uses a one-sided difference and the others use a symmetric difference.
   - It moves the donor rig's upper and lower eyelid controls to close the eyes and stores 0.72× that change as the **Blink** target. A comment notes that the lids meet at this blend.
   - It writes `calibration.npz` (rest landmarks, response matrix, step scales, chin limits). The lip-sync code reuses this file.
3. **Export** ([`head_display/build_face.py`](../../head_display/build_face.py)). `TabletFace` extends `human_base.portable.Professor` (the general GLB writer). It attaches the sampled differences as glTF morph targets named `Jaw, Upper lip, Lower lip, Width, Protrusion, Left aperture, Right aperture, Corners, Chin, Blink`.

The metadata [`runs/uno-face/web/professor.json`](../../runs/uno-face/web/professor.json) records the source `Vincent-professor-neutral.blend`, 6 meshes and 7 images, with no animation.

**Rebuild commands** (from [head_display/README.md](../../head_display/README.md#rebuild), run from the repo root):

```powershell
# 1. Sample the rig in Blender (only needed after changing the sculpt)
& './assets/tools/blender-4.5.3-windows-x64/blender.exe' -b runs/phrasing-review/human-base/Vincent-professor-neutral.blend -t 3 --python-exit-code 1 -P head_display/capture.py -- runs/uno-face/build/capture
# 2. Write the face GLB
python -m head_display.build_face runs/uno-face/build/capture runs/uno-face/web/professor.glb
# 3. Rebundle the browser code (needed after any edit to the JS files)
python -c "from head_display.package import build_face_player; build_face_player()"
# 4. Optional: full Uno Q tarball (also rebuilds the welcome clip's face.json)
python -m head_display.package
```

Step 1 also regenerates `calibration.npz`. Every `face.json` depends on that file, so re-capturing without regenerating cached `face.json` files could leave old timelines that no longer match the model (inferred from the code, not tested).

### 3.4 The iPhone native client ([`g1_presentation/ios/`](../../g1_presentation/ios/README.md))

This is a SwiftUI + SceneKit app. It bundles its own `Resources/professor.glb` and parses it with a small GLB reader (`NativeProfessorFace.swift`). It maps the morph targets to `SCNMorpher`s, writes the 9 mouth weights to targets 0–8 and the blink to target 9. It uses the same orthographic framing (camera at `focus + (0, 0.008, 2.5)`) and the same blink and breathing constants as `attention.js`. `FaceSession.swift` validates each downloaded face track: `fps` in 1–120, every row 9 finite numbers, at most 72,000 rows. It interpolates the track against the phone's playback clock. The phone does speech recognition with Apple Speech, and the tutor/voice run on the Uno Q and laptop (see that README).

[`bake-portrait.py`](../../g1_presentation/ios/bake-portrait.py) bakes the browser portrait's lighting into the phone GLB. *Unverified:* its output path is `ROOT/"ios/Professor/Resources/professor.glb"` with `ROOT = parents[2]`. That resolves to the repo root, where no `ios/` folder exists, so the script looks stale since the app moved under `g1_presentation/`. I did not run it.

---

## 4. Lip sync: from audio to mouth shapes

### 4.1 Intuition

You can tell a lot about a mouth from the sound it makes. An "ah" needs an open jaw. "oo" needs rounded, forward lips. "m", "b" and "p" need the lips pressed shut. "f" and "v" put the lower lip on the upper teeth. The pipeline first works out **which sound is happening when**, then **how this particular speaker's mouth moves for those sounds**, then **which combination of the 3D face's 9 controls produces that mouth**. The output is a table: one row every 40 ms, 9 numbers per row.

### 4.2 How, step by step

All of this runs inside `timeline(wave, calibration)` in [`articulation.py`](../../head_display/articulation.py). The steps below are in the order they run.

**Step 1: Sound features at 50 Hz** (`bind_acoustics.audio_features`)
- The audio is resampled to 16 kHz mono and cut into 25 ms windows (400 samples) every 20 ms (320 samples), giving 50 frames per second.
- Each window becomes 40 log-mel energies, a coarse "how loud is each pitch band" summary.
- Each band is shifted by its own 70th percentile over the take. This removes microphone colouring and overall loudness.

**Step 2: Which phoneme is it?** (`forward_frames`, `phonetics`)
- A small two-layer network reads each frame plus neighbours at offsets −4, −2, −1, 0, +1, +2, +4 frames (±80 ms). It outputs probabilities over **41 phones**: the CMU dictionary's ARPAbet set plus `SIL` (silence) and `SPN` (unknown word). This was checked by loading the checkpoint's `phones` array.
- The spoken text is known from `voice.json` (`spoken_text`). Each word is looked up in the CMU pronouncing dictionary (`portrait-cmudict.dict.gz`, licence in [`character/clay_portrait/CMUdict-LICENSE.txt`](../../character/clay_portrait/CMUdict-LICENSE.txt)). Simple suffix rules cover missing words (-er, -ing, -ed, -s).
- **Forced alignment** (`align_phone_frames`) is a Viterbi pass. It slides the known phone sequence across the frames, left to right, and finds the most probable start and end time for each phone. If word time spans exist, they act as soft anchors. The result is a list of events such as `{phone: "M", word: "imagine", start: 1.22, end: 1.30}`.

**Step 3: Generic mouth channels** (`AcousticTake`)
- A second head on the same network predicts 27 mouth-related channels (indices 22–48 of a 51-channel facial capture). It is trained on the BEAT2 dataset ([`bind_train_acoustics.py`](../../character/clay_portrait/bind_train_acoustics.py) docstring; [BEAT2/EMAGE](https://github.com/PantoMatrix/PantoMatrix)). Its input is the network's hidden features plus the aligned phones 60 ms before, at and after each frame.
- Three hand-built signals are added:
  - **seal**: a smooth 0→1 bump for lip closure during `B/P/M` (and longer silences).
  - **dental**: the probability of `F/V`.
  - **geometry**: per-phoneme average lip shapes from [`bind_phone_shape.py`](../../character/clay_portrait/bind_phone_shape.py) (`portrait-phoneme-shapes.npz`), played through each phone's duration.

**Step 4: This speaker's mouth** ([`character/human_base/mouth_profile.py`](../../character/human_base/mouth_profile.py))
- **Identity check first.** `targets()` only runs if `voice.json`'s `reference_sha256` matches the profile's registered voice reference. It also checks `output_sha256` against the WAV when that field is present. Otherwise `timeline()` raises *"The voice metadata does not match…"*. The exception is `dubbed=True`, which `streaming.py` uses for a selected stock voice.
- A **linear readout** (531 input features → 7 outputs) predicts the measurements listed in the checkpoint's `dimensions` array: `opening, width, centre_below_corners, forward, chin_below_nose, left_half_opening, right_half_opening`. It was fitted from mouth landmarks that MediaPipe measured on a consented speaker video ([`measure_speaker.py`](../../character/human_base/measure_speaker.py), [`fit_speaker.py`](../../character/human_base/fit_speaker.py)). The checkpoint stores `training_end_s = 9.2` and `validation_start_s = 9.48`. [character/human_base/README.md](../../character/human_base/README.md) describes this as 276 frames of the recorded interview.
- Clean-ups:
  - Gaussian smoothing (σ = 0.6 frames, from the checkpoint).
  - Learned resting shapes during pauses longer than 0.18 s.
  - Easing to rest at the start, at the end, and after the audio stops.
  - **Lips forced shut** at `B/P/M`. If the 25 fps sampling would miss a short "p", the strongest contact is kept on the nearest frame.
  - **Lower lip to upper teeth** for `F/V`.
  - A **jaw envelope** (σ = 0.075 s): the jaw starts opening slightly before the lips part and stays open through a brief lip seal.
- The output is 11 columns per frame: the 7 measurements, contact, upper/lower teeth display and jaw clearance.

**Step 5: Convert measurements to face controls** (`articulation.native_weights`)
- `calibration.npz` holds the rig's response matrix from capture: how each of the 9 landmark measurements changes per unit of each of the 9 controls.
- The code builds the 9 desired landmark values from the 11 targets and **solves the linear system** `response · Δcontrol = desired − rest`.
- The jaw is clipped to 0–0.28 rad. If clipping changed it, the other 8 controls are re-solved by least squares. The chin is clipped to `chin_limit` (25% of the donor's lip-to-chin height, `vincent_lips.py`).
- Each control is divided by its capture step (`scales`), which gives the value to write into the matching morph target. A weight of 1.0 on `Jaw` reproduces the 0.13 step sampled in `capture.py`.

**Step 6: Write `face.json`**
- The track is sampled at **25 fps**, with `1 + ceil(duration·25)` rows.
- The output is `{"word_starts": {...}, "fps": 25, "seconds": ..., "weights": [[9 numbers], ...]}`, rounded to 5 decimals.

### 4.3 Where `face.json` is made and served

- **Per streamed phrase** on the board ([`streaming.py`](../../head_display/streaming.py), `timeline(... ,root/"calibration.npz")`), or reused from the phrase cache ([`phrases.py`](../../head_display/phrases.py)).
- **On the laptop** when the laptop synthesizes the voice ([`professor_action/display_voice.py`](../../professor_action/display_voice.py), `CALIBRATION = runs/uno-face/build/capture`) and in [`kimodo_turn.py`](../../head_display/kimodo_turn.py).
- **Thinking fillers** carry their own track ([`professor_action/make_fillers.py`](../../professor_action/make_fillers.py), served under `/display/fillers/`). `laptop_voice.fillerClip()` feeds it to the same `render()`.
- **Welcome clip and voice cache** are pre-built in `package.main()`.

The browser fetches `/turn/<id>/<part>/face.json` together with `voice.wav` (`player.fetchClip`). It schedules the WAV with `AudioBufferSourceNode.start(at, offset)`. Each frame it calls `render(clip.data, player.outputTime() - clip.at)`. Mouth and sound therefore share one clock: the browser's audio output timestamp, not wall time. When a clip ends and nothing else is playing, `neutral()` zeroes every morph.

### 4.4 Concrete example: the packaged welcome clip

Values below were read from `runs/uno-face/turns/welcome/face.json`:

- `fps` = 25, `seconds` = 9.68, so the track has **243 rows × 9 weights**. 1 + ceil(9.68 × 25) = 243 ✓.
- The first word starts at 0.14 s and the second at 0.24 s (`word_starts`).
- At t = 0.40 s (row 10) the row is `Jaw 1.328, Upper lip 0.06, Lower lip −0.382, Width 0.306, Protrusion 0.628, L-aperture −1.227, R-aperture −0.98, Corners 0.508, Chin 1.572`. This is near the clip's largest jaw value (max 1.332 at 0.36 s). A Jaw weight of 1.328 means about 1.33 × 0.13 ≈ 0.17 rad of jaw rotation in the rig. This assumes the capture step is in radians, which `vincent_lips.move` suggests because it subtracts the value from the jaw bone's `rotation_euler.x`.
- If the browser is 0.413 s into this clip, then `f = 10.33`. It shows 67% of row 10 blended with 33% of row 11.

The text spoken in that clip is not recorded next to it (no `voice.json` in that folder), so I can't say which word that is.

---

## 5. Blinks, breathing, idle motion and gaze

All of this is `PortraitAttention.step(now, target, speaking)` in [`attention.js`](../../head_display/attention.js). The iPhone app copies the same constants. Angles are in radians. "Ease" is a smoothstep curve.

| Behaviour | What the code does |
| --- | --- |
| **Blink** | The next blink is scheduled 2.8–5.9 s after the last. The lids close over 55 ms, start reopening at 80 ms and are open again by about 205 ms. It drives the `Blink` morph. Blinks continue during speech. |
| **Breathing** | The head pivot rises and falls as a sine wave at 1.41 rad/s (about a 4.5 s cycle). The amplitude is 0.0022 scene units when idle and half that while speaking. These are millimetres if the GLB is in metres, which is assumed and not checked. |
| **Idle drift** | Slow, out-of-phase sine waves on head yaw (amplitude 0.019, or 0.007 when someone is being watched), head pitch (0.010), head roll (0.011) and eye yaw/pitch (0.013/0.008). Roll also leans slightly opposite to yaw. |
| **Greeting nod** | When a face first appears, the head pitch makes a small 0.028 rad nod over 0.75 s. |
| **Gaze** | Target head yaw = 0.26·x and pitch = 0.14·y. Target eye yaw = 0.36·x and pitch = 0.18·y, where x, y ∈ [−1, 1] is the viewer's position in the camera image. The eyes turn further than the head. |
| **Smoothing** | Exponential easing with rate 4.8 /s for the head (about a 0.2 s time constant) and 14 /s for the eyes (about 0.07 s). The eyes snap toward a new viewer quickly and the head follows more slowly, roughly like a real person. |
| **Reduced motion** | If the OS requests reduced motion, blinks, drift and breathing are switched off. Gaze still works. |

### 5.1 The camera face detector

`AudienceCamera` asks for a small front-camera stream (ideal 320×240, 15 fps). It loads MediaPipe's **BlazeFace short-range** detector from local files (`/display/camera/blaze_face_short_range.tflite`, WASM on CPU, confidence ≥ 0.61). See [MediaPipe Face Detector](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector/web_js).

- It runs the detector at most every 125 ms.
- If no face has been seen for 680 ms, the target is dropped and the head eases back to idle.
- **Choosing whom to look at** (`chooseFace`): each face scores `sqrt(area) × confidence`, boosted up to 3× for being close to the previously tracked face. Big, clear and "the same person as before" wins, so the gaze doesn't flick between people. The x axis is mirrored so the avatar looks *toward* the viewer. y is taken 43% down the box, roughly eye level.

Camera use needs a secure context (localhost or trusted HTTPS). The **Enable gaze** button toggles it. In wake mode it starts automatically with the microphone.

### 5.2 The face gate

In wake-phrase mode (`?wake=chris`), `face.js` marks someone as **near** when a detected face covers at least `near` = 0.8% of the camera frame. It then sets:

```js
laptop.faceGate = () => !gaze.stream || performance.now() - lastNear < 2500;
```

In `laptop_voice.js`, each recognized utterance is accepted only if it contains "Hey Chris" (or a misspelling the regex allows, e.g. "Kris") **and** the gate is open, meaning a near face was seen in the last 2.5 s. If the wake phrase was heard but nobody is near, the page shows *"Step a little closer and say "Hey Chris" again"*. A bare "Hey Chris" opens a 7 s window for the question. If the camera is off, the gate is open: it fails open, so the system still works without a camera. The page reports gaze state to the parent demo page every 250 ms (`laptop.emit('gaze', …)`). [docs/REDESIGN_GOAL.md](../REDESIGN_GOAL.md) states the target of ≥ 19/20 wake detections and 0 false wakes in 10 min of nearby talk, and logs an end-to-end headless test on 2026-12-06. I did not re-run it.

---

## 6. The face in the explainer film

[`films/explainer/face_frames.py`](../../films/explainer/face_frames.py) renders **the same `professor.glb`, `portrait_scene.js` and `attention.js`** in a headless browser (through `head_display.record_simulation.portrait_server`). It saves JPEG frames at 30 fps in a 16:10 800×500 pane.

- For each narration beat, it copies `audio/beatN.wav` and writes a `voice.json` tagged with the registered reference hash, so the identity check in §4.2 accepts it. It then calls the same `timeline()`.
- **`--track` mode** follows the whole film clock (`audio/film_clock.json`). It switches to whichever beat is speaking. Blink timing is made deterministic by seeding `Math.random` (`20261207`). It adds a bit more life than the live display: yaw and roll ×1.6, and a small nod that follows the jaw (`pitch += 0.05·jaw`).

```powershell
.venv/Scripts/python -m films.explainer.face_frames OUT_DIR [beat ...]   # per-beat frames
.venv/Scripts/python -m films.explainer.face_frames OUT_DIR --track      # whole-film track
```

Run `films.explainer.narrate` first so that `audio/` exists.

---

## 7. History (short)

The face went through several likeness attempts before settling on the edited Vincent rig:

- **Archived** ([`archive/`](../../archive/)):
  - [`da3_head`](../../archive/da3_head/README.md): multiview Depth Anything 3 fused into a mesh from nine clay illustrations.
  - [`tripo_clay`](../../archive/tripo_clay/README.md): single-image TripoSR reconstruction.
  - [`view_likeness`](../../archive/view_likeness/README.md): view-dependent depth layers.
- **Partly live folders:**
  - [`character/likeness/`](../../character/likeness/README.md): photo-textured FLAME head, optional.
  - [`character/external_likeness/`](../../character/external_likeness/README.md): generator and splat reconstructions of the clay design.
  - [`character/stylized/`](../../character/stylized/README.md): an earlier skinned clay instructor.
  - [`character/clay_portrait/`](../../character/clay_portrait/README.md): an earlier fitted clay figure. Its **`bind_acoustics.py`, `bind_train_acoustics.py` and `bind_phone_shape.py` are still the live lip-sync model.**
  - [`character/human_base/`](../../character/human_base/README.md): the current Vincent edit. **`portable.py`, `portable_capture.py`, `vincent_lips.py`, `mouth_profile.py`, `measure_speaker.py`, `fit_speaker.py` are live.** Most other scripts there build full-body Blender performances.

See [archive/README.md](../../archive/README.md) for details.

---

## 8. Not verified

- I did not run any build, the demo, the iPhone app or the board. Commands are copied from the code and READMEs.
- `archive/README.md` did not exist when this page was written, so that link may be broken.
- `g1_presentation/ios/bake-portrait.py` output path looks stale (§3.4).
- Units: jaw step in radians is inferred from `vincent_lips.move`. Breathing amplitude in mm assumes the GLB is in metres.
- The wake/face-gate accuracy targets are quoted from `docs/REDESIGN_GOAL.md`, not re-measured.
