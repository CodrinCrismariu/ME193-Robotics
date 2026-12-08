# Voice: speech in and speech out

This guide covers how the professor **hears** a student and how he **talks back** in the live demo
(`python -m professor_action.live_demo`, page at `http://127.0.0.1:8774/`). It also covers the second,
offline voice used to narrate the explainer film.

Everything here runs on the **laptop**. The Arduino UNO Q only turns the question text into reply text.

| Direction | What runs | Where |
| --- | --- | --- |
| Speech in | Microphone → simple loudness-based "is someone talking?" detector → Whisper speech recognition → wake phrase + face check | Browser (detector) + laptop Python (Whisper) |
| Speech out, live | Reply text from the UNO Q → cut into short phrases → **Pocket TTS** (small, fast, fine-tuned to sound like the professor) → WAV + mouth timing → browser plays it | Laptop CPU |
| Speech out, film | **Qwen3-TTS 1.7B** clones the voice from a short reference recording; 3 takes per sentence, Whisper picks the best | Tufts GPU (takes), laptop (picking + assembly) |

The professor's reference recording, the fine-tuned weights and the listening results are **private**
(see [AGENTS.md](../../AGENTS.md)). This guide names their paths but does not reproduce them. `runs/` and
`checkpoints/` are git-ignored, so links into them only work on the laptop.

---

## The whole path at a glance

```mermaid
flowchart LR
  subgraph Browser["Browser (face page, ?wake=chris)"]
    MIC[Microphone] --> WK["AudioWorklet endpointing<br/>speech_input.js"]
    CAM[Webcam face size] --> GATE{"Face near<br/>in last 2.5 s?"}
    WK -- "utterance (after 1.2 s quiet)" --> ASRC[client_asr.js]
    ASRC -- "transcript" --> WAKE{"wakePhrase()<br/>laptop_voice.js"}
    WAKE --> GATE
    GATE -- yes --> FILL["Play a thinking filler<br/>fillers/filler-N.wav + .json"]
    PLAY[Play phrase WAVs<br/>+ mouth track]
  end
  subgraph Laptop["Laptop Python"]
    WHISPER["LocalWhisper<br/>faster-whisper small.en<br/>(fallback: tiny.en)"]
    PHR["speakable() + voice_groups()<br/>phrases.py"]
    TTS["DisplayVoice → Pocket TTS INT8<br/>pocket-full-half-history"]
    MOUTH["finalize_audio → timeline()<br/>articulation.py / bind_acoustics.py"]
  end
  UNO["UNO Q tutor<br/>(streams reply text)"]
  ASRC -- "POST /display/asr/recognize" --> WHISPER
  WHISPER -- text --> ASRC
  GATE -- "POST /api/cmd (question)" --> UNO
  UNO -- "reply text, token by token" --> PHR
  PHR -- "one phrase at a time" --> TTS
  TTS -- voice.wav --> MOUTH
  MOUTH -- "voice.wav + face.json" --> PLAY
```

---

## 1. Speech in

### 1.1 Intuition

The page should only react when someone deliberately talks to the professor. Three filters do that, cheapest first:

1. **Is anyone talking?** A loudness detector in the browser decides when an utterance starts and ends.
2. **What did they say?** Whisper turns the finished utterance into text on the laptop.
3. **Were they talking *to Chris*?** The text must start with "Hey Chris" (or "Chris, …"), and the webcam
   must have seen a face close to the screen in the last 2.5 s.

Anything that fails a filter is dropped quietly and the page keeps listening.

### 1.2 Endpointing: when does an utterance start and stop?

File: [`head_display/speech_input.js`](../../head_display/speech_input.js) (an AudioWorklet, i.e. a small
audio-processing script the browser runs on its own audio thread).

It cuts the microphone stream into **20 ms blocks** and measures each block's loudness (RMS). All numbers below are
constants in that file:

| Rule | Value in code | Meaning |
| --- | --- | --- |
| Speech threshold | `min(0.06, max(0.006, 3 × noise floor))` | A block is "speech" if it is ~3× louder than the room's background level. The background level is tracked slowly (`floor = 0.985·floor + 0.015·rms`) only while nobody is talking. |
| Start | 3 loud blocks in a row (60 ms) | Then the utterance begins. The previous 14 blocks (280 ms) are kept so the first consonant is not cut off. |
| End | 60 quiet blocks (**1.2 s**) | Long enough that a pause between a question and its follow-up stays in one turn. |
| Hard cap | 745 blocks (~14.9 s) | An utterance is sent even if the room never goes quiet. |
| Too short | fewer than 7 loud blocks (140 ms) | Discarded as a noise burst. |
| Trailing silence kept | 9 blocks (180 ms) | |
| **Preview decode** | after 17 quiet blocks (340 ms; 10 blocks in `listen-early` mode) | A *tentative* copy of the utterance is sent to Whisper early. If the speaker stays quiet until the 1.2 s end, the preview's transcript is reused (`reuse: true`), so most of Whisper's time is hidden inside the 1.2 s wait. If they start talking again, the preview is thrown away (`resumed`). |

The microphone is only armed while the professor is idle. [`laptop_voice.js`](../../head_display/laptop_voice.js)
`sync()` calls `listen(available)` with `available` false while a reply is pending, being transcribed or playing,
so the professor does not hear himself.

### 1.3 Recognition on the laptop

File: [`head_display/display_asr.py`](../../head_display/display_asr.py), class `LocalWhisper`.
The live demo builds it with `LocalWhisper.for_laptop(WEB)` ([`professor_action/live_demo.py`](../../professor_action/live_demo.py)).

| Choice | Model | Runtime | When |
| --- | --- | --- | --- |
| Primary | Whisper **small.en** (`Systran/faster-whisper-small.en`) | faster-whisper, CPU, INT8, 4 threads, beam size 3, temperature 0 | If the checkpoint is already in the Hugging Face cache |
| Fallback | Whisper **tiny.en** INT8 | Sherpa-ONNX, files in `runs/uno-face/web/display/asr/` | If small.en is missing |
| Last resort | the same tiny.en in a browser Web Worker (WASM) | [`client_asr.js`](../../head_display/client_asr.js) | If the laptop endpoint fails or the page is served on the LAN (the native recognizer is only exposed on loopback, [`display_server.py`](../../head_display/display_server.py)) |

Two small fixes live in `display_asr.py`:

- `ShortClipWhisper.encode` trims Whisper's fixed 30 s input window to the actual audio plus ~1 s, so short questions decode faster.
- `collapse_repeats` deletes a sentence that exactly repeats the previous one (a known Whisper looping failure).
  A comment notes that a "hotword" vocabulary prompt was tried and removed because it made small.en loop.

Setup: `python -m pip install faster-whisper==1.2.1` ([head_display/README.md](../../head_display/README.md)).

### 1.4 Wake phrase "Hey Chris"

File: [`head_display/laptop_voice.js`](../../head_display/laptop_voice.js), `WAKE` regex and `wakePhrase()`.
The demo page loads the face with `?wake=chris` ([`live_page.html`](../../professor_action/live_page.html)), which turns this on.

Whisper does not reliably spell the name "Chris", so the regex accepts the spellings it actually produces:
`chris, kris, cris, christ, krist, crist, kriss, chriss, krish, chrissy`. It matches either

- a **greeting + name**: `hey|hay|hi|hiya|okay|ok|yo|hello|a|eh` then the name ("Hey Kris, what is torque?"), or
- the **name used to address him**, followed by punctuation or the end ("Chris, what is torque?").

The match must begin within the first **24 characters** of the transcript. "Chris said…" or "Kris Kringle" in passing
chatter does not match.

Example:

| Whisper heard | Result |
| --- | --- |
| "Hey Kris, what is a PID controller?" | Question = "What is a PID controller?" → filler plays, sent to the UNO Q |
| "Hey Chris." (nothing after) | Wakes for **7 s** ("Yes? I'm listening…"); the next utterance is taken as the question without needing the wake phrase |
| "Chris said the lab is closed" | Ignored |
| "Hey Chris, bow" but nobody near the camera | "Step a little closer and say 'Hey Chris' again" |

### 1.5 Face gating

File: [`head_display/face.js`](../../head_display/face.js). The webcam face detector reports the face's size as a
fraction of the frame. A face counts as **near** if its size is at least `near` (URL option, default **0.008**). The gate
passes if a near face was seen in the last **2.5 s**. If the camera is off, the gate is open
(`!gaze.stream`), so the demo still works without a webcam.

### 1.6 "Stop listening" button

Files: [`professor_action/live_page.html`](../../professor_action/live_page.html) (`#micStop`) and
[`head_display/face.js`](../../head_display/face.js) (message handler).

The button on the demo page sends `{source: 'professor-page', kind: 'mic', on: false}` to the face frame.
The face frame calls `LaptopVoice.stop()`, which stops the microphone tracks and disconnects the worklet:
**nothing is recorded or transcribed** while it is off. The button then reads "● Resume listening", and the banner reads
"Not listening · press Resume listening". Pressing it again restarts the microphone. The button is disabled for 1.5 s
after each press to avoid double clicks.

### 1.7 Measured (from the status log)

From [docs/REDESIGN_GOAL.md](../REDESIGN_GOAL.md) (2026-12-06 entries):

| Measurement | Result | Note |
| --- | --- | --- |
| Wake phrase detected | 20/20 | synthetic-voice proxy, **not a real-microphone test** |
| False wakes on near-miss chatter | 0/20 | same proxy |
| Filler starts after speech ends | 1.23 s | goal A2 is ≤ 0.7 s, **still open**; Whisper small.en decode (~1.0 s) dominates |

---

## 2. Speech out: the live professor voice

### 2.1 Which TTS, and where

The live demo voice is the bundle
`checkpoints/professor-action/pocket-full-half-history/`, set as the constant `VOICE` in
[`professor_action/wave_demo.py`](../../professor_action/wave_demo.py) and loaded by `DisplayVoice(VOICE)` in
[`professor_action/live_demo.py`](../../professor_action/live_demo.py).

**Pocket TTS** is a small text-to-speech model from Kyutai that runs in real time on a CPU. The bundle runs Kyutai's
standalone `pocket-tts` executable (`runtime_release: v4.0.1` in `display-pocket.json`) with INT8 quantization.

What is in the bundle (read from its files):

| File | Role |
| --- | --- |
| `model.safetensors` | Pocket weights, **fine-tuned** (see 2.6). `display-pocket.json` → `training.algorithm: "partially generated acoustic history"`, `merged_weight: 0.5` |
| `voice-state.safetensors` | The encoded professor reference ("whose voice to speak in") |
| `config.yaml` | Model shape: 6-layer transformer (width 1024) that predicts audio frames; Mimi audio codec at **24 kHz**, **12.5 frames/s**; `default_temperature: 0.3` |
| `tokenizer.json`, `pocket-tts.exe` | Text tokenizer and runtime |
| `output-filter.npz` | A short fixed audio filter applied after synthesis (a mild treble shelf, see head_display/README.md) |
| `display-pocket.json` | SHA-256 hashes of every file above and of the approved reference recording |

So "pocket-full-half-history" means: the **full** Pocket model (not the earlier small distilled one), fine-tuned with
partially generated acoustic **history**, then blended at **half** strength with the original weights.

**Safety check at startup.** [`professor_action/display_voice.py`](../../professor_action/display_voice.py) hashes
every bundle file and `assets/voice/private/reference.wav`. If anything differs from `display-pocket.json`, it refuses
to start ("The Pocket bundle or the approved voice reference changed").

**How it runs.** [`head_display/pocket.py`](../../head_display/pocket.py) `Pocket.start()` launches
`pocket-tts serve --quantize` on a free loopback port with 4 threads and waits for `/health`. `synthesize()` POSTs the
text to `/tts` and reads back 16-bit mono PCM in 80 ms chunks. For the first phrase of a reply it trims leading silence
but keeps 45 ms before the first audible sample.

After synthesis, `DisplayVoice._render` (display_voice.py):

1. `trim_pocket_padding`: cuts quiet edges (10 ms RMS windows, threshold ≈ −64 dBFS), keeping 65 ms before the speech,
   and 140 ms after it if the phrase ends a sentence (65 ms otherwise).
2. `filter_voice`: applies `output-filter.npz` at equal loudness, with peak headroom.
3. Writes `voice.wav` + `voice.json`, then builds the mouth track (`finalize_audio`, section 2.4).

Measured on the laptop ([`laptop-runtime.json`](../../runs/professor-action/voice-motion-stack/display-polish/voice-history-v2/laptop-runtime.json), private run folder):
2.25 s of speech synthesized in 0.41 s, and 2.57 s in 0.44 s.

### 2.2 Streaming a reply phrase by phrase

**Intuition.** The UNO Q writes its reply word by word, about 7.6 tokens/s ([REDESIGN_GOAL.md](../REDESIGN_GOAL.md)).
Waiting for the whole reply before speaking would mean many seconds of silence. Instead, the laptop speaks as soon as it
has a **natural chunk** of text, and synthesizes the next chunk while the current one plays. The hard part is picking
chunk boundaries that sound natural and never let the audio queue run dry.

**Where.** The live path is `segmented_speech()` in [`head_display/kimodo_turn.py`](../../head_display/kimodo_turn.py).
It feeds the tutor's text through `speakable()` and `voice_groups()` in
[`head_display/phrases.py`](../../head_display/phrases.py), then asks the voice server (`bridge.synthesize_voice`) for each
phrase. Ordered, acknowledged playback is handled by the `Turn` class in
[`head_display/streaming.py`](../../head_display/streaming.py).

**How `speakable()` decides where to cut** (live demo settings from `wave_demo.py`:
`INSTRUCTOR_FAST_PHRASES=1`, `INSTRUCTOR_SENTENCE_CONTINUATIONS=adaptive`):

| Situation | Cut rule |
| --- | --- |
| **Opening phrase** (gets audio out fast) | At a comma/semicolon/colon after ≥ 4 words, or before a conjunction ("and", "but", "because", "which", …) after ≥ 4 words, or at the first sentence end. If ≥ 8 words arrive with none of these, cut after ~7 words, avoiding a weak ending like "the" or "of". |
| Later text, plenty of audio queued | Wait for the whole sentence. "Plenty" means queued audio lasts longer than `max(0.65 s, recent synthesis time + 0.2 s)` (`wait_for_sentence` in kimodo_turn.py). |
| Later text, queue running low | Commit a clause at a conjunction (≥ 6 words before it), or before "by/with/using/through/from/between" (≥ 7 before, ≥ 4 after). |
| **Starving** | If queued audio would end in less than `0.3 + 0.2 × words` seconds, speak the words so far (≥ 5), cutting after a content word, not after "the/of/and…" (`WEAK_ENDINGS`). |
| Very long sentence (> 20 words) | `clauses()` splits it at a comma or conjunction. |
| A body action must run first ("bow, and then explain") | The tutor stream inserts `FLUSH`; held words are spoken immediately. See [`head_display/live_turn.py`](../../head_display/live_turn.py). |
| Sentence ends | Detected with `STOP`, ignoring abbreviations like "Dr." and "e.g." (`ABBREV`). A decimal point is not a sentence end, because the code waits for the next word. |

`voice_groups()` passes the opening phrase through immediately. In live turns it **keeps** a bare opener like "Sure thing!"
(`keep_opener`), because that is the only speech available while an inline tool call streams in.

**Example.** The tutor streams: *"That's a great question. Feedback control means you measure the output and compare it with
the target, and then you correct the error."*

1. "That's a great question." ends a sentence → phrase 0 → synthesized and playing within about half a second (2.1).
2. While it plays (~1.5 s of audio queued), the next sentence is still arriving. As long as the queue stays above the
   margin, `speakable` waits for the whole sentence.
3. If the queue gets low before "error." arrives, the cut is taken at "…compare it with the target," or before
   "and then", whichever comes first.

Measured: first audio ~2.0 s after the command reaches the laptop with the fine-tuned tutor (2.2–2.4 s with the base tutor);
the starving-buffer split cut the post-action audio gap from 2.05 s to 0.8–1.1 s ([REDESIGN_GOAL.md](../REDESIGN_GOAL.md), 2026-12-06/07).

### 2.3 Thinking fillers

**Why.** Even with streaming, the first real word takes ~2 s after the question. A short "Hmm." in the professor's voice
fills that gap the moment the question is accepted.

**What.** [`professor_action/make_fillers.py`](../../professor_action/make_fillers.py) pre-synthesizes six clips with the
same live voice bundle, and saves each clip's mouth track next to it:

| File | Text | Length (s) |
| --- | --- | --- |
| filler-0 | Hmm. | 0.48 |
| filler-1 | Okay. | 0.55 |
| filler-2 | Oh, good one. | 0.85 |
| filler-3 | Ah, okay. | 0.96 |
| filler-4 | Mm, let me think. | 1.25 |
| filler-5 | Oh, nice. | 0.80 |

(Lengths from `runs/uno-face/web/display/fillers/fillers.json`.)

**How they are played** (`loadFillers` / `playFiller` in [`laptop_voice.js`](../../head_display/laptop_voice.js)):

- Served from `/display/fillers/` (→ `runs/uno-face/web/display/fillers/`).
- "Oh, good one." and "Oh, nice." are **excluded** from the live pool (the code filters out `good one|nice`).
- No filler for questions of ≤ 3 words. "Mm, let me think." only for questions of ≥ 8 words.
- Random pick, never the same clip twice in a row. The face animates it from `filler-N.json` like any other clip.

### 2.4 Lip sync: handing off to the face

The browser does not guess mouth shapes from the text. The laptop computes them **from the actual waveform** it
just generated, so lips and sound share one clock.

`finalize_audio()` ([`kimodo_turn.py`](../../head_display/kimodo_turn.py)) calls `timeline(voice.wav, calibration.npz)` in
[`head_display/articulation.py`](../../head_display/articulation.py). That uses `AcousticTake` from
[`character/clay_portrait/bind_acoustics.py`](../../character/clay_portrait/bind_acoustics.py), which aligns the spoken text (`spoken_text` in
`voice.json`) to the audio at **50 Hz**. It produces mouth-shape weights at **25 fps**, written as `face.json` beside
`voice.wav`. `aligned_spoken_words()` can also return per-word start/end times; motion uses these to start gestures on
their word.

The face model, its blend shapes and the calibration are covered in the face guide.

### 2.5 Engines the code still accepts

`DisplayVoice` picks Pocket when the bundle has `display-pocket.json`. Otherwise it falls back to a distilled
Piper/VITS voice (`head_display/vits_voice.py`, engine name `piper70`). The live demo bundle uses Pocket. The Piper/VITS and
Qwen3-TTS 0.6B prototypes are history: see [docs/history/VOICE.md](../history/VOICE.md).

### 2.6 How the live voice was made (cloning, then distillation)

**Intuition.** A big voice-cloning model sounds like the professor but is too slow for live use. A small model is fast
but sounds generic. So the big model acted as a **teacher**: it read hundreds of new lines in the cloned voice, and the
small model (Pocket) was fine-tuned to imitate those recordings (**distillation**).

**Steps** (from [head_display/README.md](../../head_display/README.md) "Full Pocket voice trial" onward, and
`archive/professor_action/tune_pocket_acoustic.py`):

1. **Reference.** A short clip of the professor from a public interview (`assets/voice/private/reference.wav`).
   [docs/history/VOICE.md](../history/VOICE.md) describes how it was isolated and checked: the first 5.55 s were used, and a
   separate excerpt was held out for evaluation.
2. **Teacher recordings.** Qwen3-TTS, cloned from that reference, read the training lines. Only "approved" takes were used.
3. **Fine-tune Pocket** ([`archive/professor_action/tune_pocket_acoustic.py`](../../archive/professor_action/tune_pocket_acoustic.py)):
   - Small low-rank updates (LoRA, rank 8) on the attention and feed-forward output layers of the **last two** transformer
     blocks: 114,688 trained numbers. The audio codec and sampler stay frozen.
   - **640** training clips, **56** development clips, 440 steps, learning rate 1.05e-4
     ([`training.json`](../../runs/professor-action/voice-motion-stack/display-polish/voice-history-v2/training.json), private).
   - **"Partially generated acoustic history."** Pocket speaks one audio frame at a time, each conditioned on the frames
     before it. In normal training those earlier frames are the teacher's perfect audio. At run time they are Pocket's own,
     imperfect output, so small errors can snowball. Here, up to **26 %** of the past frames (`--mix 0.26`, ramped in over
     the first 35 % of training) are replaced with frames nudged toward what the frozen model itself would have produced.
     The model learns to recover from its own mistakes. This is the same idea as *scheduled sampling*
     ([Bengio et al., NeurIPS 2015](https://papers.nips.cc/paper_files/paper/2015/hash/e995f98d56967d946471af29d7bf99f1-Abstract.html)).
   - Loss = match the teacher's audio frames, + a pitch term (0.20), + stay close to the original model (0.14),
     + learn when to stop (0.02).
4. **Half-strength blend.** The fine-tuned weights were mixed 50/50 with the original
   (`merged_weight: 0.5`, `voice-selection.json` → `"selected_for_staging": "Half"`). A 20-line development comparison chose it.

**Held-out results** ([`blend-heldout.json`](../../runs/professor-action/voice-motion-stack/display-polish/voice-history-v2/blend-heldout.json), private; 60 unseen lines, 694 words, scored by reading the audio back with Whisper):

| Voice | Word errors | Technical terms recognized | Median pitch error vs teacher |
| --- | --- | --- | --- |
| Pocket before fine-tune | 27 | 21/24 | 1.14 semitones |
| **Half blend (live)** | **25** | **23/24** | **0.78 semitones** |
| Qwen teacher | 24 | 23/24 | — |

Caveats recorded in `voice-selection.json`: more Whisper "sound annotations" on 12 new replies (4 vs 2 before; the
full-strength model had 10), and higher spectral error vs the Qwen recordings. Median speaker similarity to the real
held-out excerpt is 0.939 (blend) vs 0.943 (Qwen) ([`blend-speaker.json`](../../runs/professor-action/voice-motion-stack/display-polish/voice-history-v2/blend-speaker.json)).

---

## 3. Qwen3-TTS 1.7B voice cloning (film narration and demo recording)

### 3.1 Why a second voice

The film is not live, so speed does not matter, only quality. It uses the larger **Qwen3-TTS 12Hz 1.7B Base**, cloned
from the same private reference. Cloning works "zero-shot": the model gets the reference audio and its transcript as a prompt,
then reads new text in that voice. No training is involved.

### 3.2 How a narration is made

```mermaid
flowchart LR
  S["narrate.py BEATS<br/>(script)"] -- "--lines" --> L["lines.jsonl<br/>3 takes × each spelling"]
  L --> Q["qwen_takes.py on Tufts GPU<br/>cluster/film-qwen.sbatch"]
  R["ref/reference.wav + profile.json"] --> Q
  Q --> T["takes/*.wav"]
  T -- "--qwen DIR" --> P["Whisper small.en reads each take;<br/>keep the closest transcript"]
  P --> B["audio/beatN.wav, timing.json, qwen_picks.json"]
```

1. **Write the job input.** [`films/explainer/narrate.py`](../../films/explainer/narrate.py) `--lines F` writes one row per
   sentence × spelling × take (`TAKES = 3`). Acronyms are spelled out ("M. Q. T. T.") in the script. For Qwen, `ALTS` also
   renders "MQTT", "M Q T T" and "M-Q-T-T", because Qwen reads acronyms differently from Pocket.
2. **Generate takes on the GPU.** [`cluster/film-qwen.sbatch`](../../cluster/film-qwen.sbatch) (preempt partition, 1 GPU,
   `--nice=10000`, 1.5 h) creates a `qwen-tts==0.1.1` env if needed, downloads the model into the project directory, and runs
   [`films/explainer/qwen_takes.py`](../../films/explainer/qwen_takes.py):
   - builds one clone prompt from `reference.wav` + the transcript in `profile.json`;
   - generates in batches of 8, sampling with temperature 0.8, top-p 0.95, seeded per batch;
   - caps length at `max(90, ⌈(0.9·words + 3) × 12.5⌉)` codec frames, and **rejects** empty, silent (peak < 0.005), non-finite
     or length-capped takes (a take that hit the cap probably rambled);
   - skips rows whose WAV already exists, so a preempted job can resume.
3. **Pick the best take** (`narrate.py --qwen DIR`, on the laptop). For every sentence, Whisper small.en transcribes each take.
   The take whose transcript is closest to the script wins (`SequenceMatcher` on letters and digits only, so "MQTT" equals
   "M Q T T"). Ties go to the take closest to the median length. Each pick is trimmed, normalized to the same loudness, and
   joined with 0.24 s gaps (`GAP`) into `beatN.wav`.

Current result (`films/explainer/audio/qwen_picks.json`, `timing.json`): 27 sentences picked, match score min 0.804,
mean 0.965. Total narration 110.8 s, all beats tagged `Qwen3-TTS-12Hz-1.7B-Base`.

Without `--qwen`, `narrate.py` renders the narration with the **live Pocket voice** instead (that is
`Chris_Retirement_Plan_pocket_voice.mp4`).

### 3.3 Recording mode of the demo page

[`professor_action/live_page.html`](../../professor_action/live_page.html) has a scripted recording mode for the README video:

| URL | What it records |
| --- | --- |
| `http://127.0.0.1:8774/?record=1` | The tab (screen + sound) as `.webm`, via `getDisplayMedia` |
| `http://127.0.0.1:8774/?record=audio` | Only the page's sound (Opus `.webm`). A 300 ms white flash in the corner marks the start, to line it up with a separate screen recording. |

How it works:

- The face frame's `getUserMedia` is replaced. The **camera is refused** (so the face gate is open), and the "microphone"
  becomes a virtual stream the page controls.
- Clicking "● Record demo" plays `runs/uno-face/web/display/fillers/question-1.wav`, `question-2.wav`, … into that virtual
  mic, one at a time. It stops at the first missing number. Five exist now.
- Before each question, it waits until the professor is idle and listening. Then it waits for the answer to finish.
  It logs prompt, reply and tool calls to `window.recordTurns`, and finally downloads `chris-demo-….webm`.
- Everything the face plays (voice and fillers) is tapped into the recording mix by patching `AudioNode.connect`.

The question clips must contain the wake phrase, because they go through the normal endpointing → Whisper → wake → face-gate path.

The five questions are spoken in **Codrin's** voice, cloned the same way as the film narration: Qwen3-TTS 1.7B Base on a Tufts GPU, with the first 11.2 s of his voiceover for the LLM film (`films/llm_lora/voice/voiceover.wav`) as the reference, four takes per question. The take was chosen by decoding every take with the **live** recognizer (`LocalWhisper`, small.en, beam 3) and keeping one it hears word for word. An offline check with beam 5 was not enough: it accepted a "bow and then explain torque" take that the live recognizer heard as "Bow in the next plain torque", so the robot bowed but never explained torque. This was a one-off job; its scripts live outside the repo.

---

## 4. File map

| File | Role |
| --- | --- |
| [`head_display/speech_input.js`](../../head_display/speech_input.js) | AudioWorklet: loudness endpointing, preview decode |
| [`head_display/laptop_voice.js`](../../head_display/laptop_voice.js) | Wake regex, face gate use, fillers, mic start/stop, sends the question |
| [`head_display/client_asr.js`](../../head_display/client_asr.js) | Sends audio to the laptop recognizer; browser WASM fallback |
| [`head_display/display_asr.py`](../../head_display/display_asr.py) | `LocalWhisper`: faster-whisper small.en / Sherpa tiny.en |
| [`head_display/face.js`](../../head_display/face.js) | Face-near gate (`near`, 2.5 s), handles the page's mic on/off message |
| [`professor_action/live_page.html`](../../professor_action/live_page.html) | Demo page: "Stop listening" button, status strip, `?record=` mode |
| [`professor_action/live_demo.py`](../../professor_action/live_demo.py) | Starts everything: `DisplayVoice(VOICE)`, `LocalWhisper.for_laptop` |
| [`professor_action/wave_demo.py`](../../professor_action/wave_demo.py) | `VOICE`, `WEB` constants; phrase-streaming env settings |
| [`professor_action/display_voice.py`](../../professor_action/display_voice.py) | `DisplayVoice`: bundle hash check, synthesis, trim, filter, mouth track |
| [`head_display/pocket.py`](../../head_display/pocket.py) | Runs and talks to the `pocket-tts` executable |
| [`head_display/phrases.py`](../../head_display/phrases.py) | `speakable`, `clauses`, `voice_groups`, `FLUSH` |
| [`head_display/kimodo_turn.py`](../../head_display/kimodo_turn.py) | `segmented_speech` (live streaming loop), `finalize_audio` |
| [`head_display/streaming.py`](../../head_display/streaming.py) | `Turn`: ordered, acknowledged phrase playback |
| [`head_display/articulation.py`](../../head_display/articulation.py), [`character/clay_portrait/bind_acoustics.py`](../../character/clay_portrait/bind_acoustics.py) | Audio → mouth timeline / word times |
| [`professor_action/make_fillers.py`](../../professor_action/make_fillers.py) | Generates thinking fillers |
| [`films/explainer/narrate.py`](../../films/explainer/narrate.py) | Film script; Pocket narration; Qwen job input and take picking |
| [`films/explainer/qwen_takes.py`](../../films/explainer/qwen_takes.py), [`cluster/film-qwen.sbatch`](../../cluster/film-qwen.sbatch) | Qwen3-TTS 1.7B takes on the GPU |
| [`archive/professor_action/tune_pocket_acoustic.py`](../../archive/professor_action/tune_pocket_acoustic.py) | Pocket fine-tune (history) |
| `checkpoints/professor-action/pocket-full-half-history/` | Live voice bundle (private, not in git) |

---

## 5. Commands

Run from the repo root on the laptop (`.venv`). These load the voice bundle and may take a minute.

**Thinking fillers** (writes `runs/uno-face/web/display/fillers/filler-N.wav`, `filler-N.json`, `fillers.json`):

```powershell
python -m professor_action.make_fillers
```

To redo only the mouth tracks for existing filler WAVs (no voice model), call `add_faces()`:

```powershell
python -c "from professor_action.make_fillers import add_faces; add_faces()"
```

If the face player itself changed, rebuild the served bundle with `head_display.package.build_face_player`
([REDESIGN_GOAL.md](../REDESIGN_GOAL.md), 2026-12-07 late).

**Film narration, live Pocket voice** (writes `films/explainer/audio/beatN.wav`, `timing.json`):

```powershell
.venv/Scripts/python -m films.explainer.narrate          # all beats
.venv/Scripts/python -m films.explainer.narrate 3 5      # only beats 3 and 5
```

**Film narration, Qwen3-TTS 1.7B** (three steps):

```powershell
# 1. laptop: write the job input
.venv/Scripts/python -m films.explainer.narrate --lines lines.jsonl
```

```bash
# 2. Tufts (via WSL `ssh hpc`), from $B/sonic-virtual-instructor.
#    Needs $B/film-qwen/lines.jsonl and $B/film-qwen/ref/{reference.wav,profile.json}.
sbatch cluster/film-qwen.sbatch          # writes $B/film-qwen/takes/*.wav
```

```powershell
# 3. laptop: copy takes/ back (e.g. to a scratch folder), then pick and assemble
.venv/Scripts/python -m films.explainer.narrate --qwen path\to\takes
```

**Recognizer** (optional, for small.en):

```powershell
python -m pip install faster-whisper==1.2.1
```

---

## 6. Not verified

- **Which Qwen3-TTS size taught Pocket.** [docs/history/VOICE.md](../history/VOICE.md) describes the 0.6B Base prototype,
  and the README calls the teacher recordings "approved Qwen recordings". The exact model used for the 640-clip training set
  was not confirmed from a results file.
- **Exact blend formula.** "Half strength" / `merged_weight: 0.5` is read as a 50/50 mix of the original and fine-tuned
  weights. The merge script itself was not found.
- **How `ref/` and `lines.jsonl` get to the cluster** for `film-qwen.sbatch`. The job expects them, but the copy step is not
  scripted in the repo.
- Wake-phrase accuracy is from a synthetic-voice proxy, **not a real microphone**. Goal A2 (filler ≤ 0.7 s) is open.
- `head_display/README.md` links the training code at `professor_action/tune_pocket_acoustic.py`. That file now lives
  under `archive/`.
- Nothing here was run. All values are read from code, metadata and result files.
