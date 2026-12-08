# Chris's Retirement Plan

**A walk-up robotics professor.** Say *"Hey Chris, …"* to a laptop. A 3D professor answers in his own voice and way of speaking, while a simulated Unitree G1 humanoid gestures along and performs any action you ask for: *"Bow and then explain torque."* The language model runs on an Arduino UNO Q; everything else runs on the laptop.

ME193 Robotics, Tufts University · Codrin Crismariu

![Demo: five spoken questions, answered live](docs/media/demo.gif)

A screen recording of the live page, shortened to 46 s; the captions are what was said. The five questions are spoken in a voice clone of me and go through the normal microphone path, so nothing is scripted. The full 1:45 recording with sound is kept on the project laptop (`docs/media/demo.mp4`, not in git).

| "Can you wave at me and say hi?" | "Bow and then explain torque." | "What is a PID controller?" |
|---|---|---|
| ![wave](docs/media/wave.png) | ![bow](docs/media/bow.png) | ![pid](docs/media/pid.png) |

Two narrated explainer films (the whole system, and how the LLM and LoRA work) were made from the code in [films/](films/README.md).

---

## What happens when you ask a question

```mermaid
flowchart TB
  mic[🎤 Microphone] --> asr["Whisper small.en<br/>+ 'Hey Chris' + face check"]
  cam[📷 Camera] --> gate[BlazeFace<br/>gaze + face gate]
  gate --> asr
  asr -- question text --> llm["UNO Q: chris-v1<br/>LFM2.5 1.2B + LoRA, Q4_0<br/>llama-server"]
  llm -- "streamed words + tool calls" --> turn[Turn executor]
  turn -- phrases --> tts["Pocket TTS<br/>professor voice"] --> face["3D face<br/>lip sync, blinks"]
  turn -- "move('bow gracefully')" --> t2m["Text-to-motion diffusion<br/>best of 10 candidates"]
  turn -- "display / mqtt_ack" --> board[UNO Q LED matrix + MQTT]
  tts -- speech timing --> cos[Co-speech gestures]
  t2m --> sonic["SONIC controller 50 Hz<br/>G1 in MuJoCo"]
  cos --> sonic
```

1. **Listening.** The browser detects when someone speaks; the laptop transcribes it with Whisper. A turn starts only on a greeting like *"Hey Chris"* and only while a face is near the camera, so chatter in a loud room is ignored. A short filler (*"Hmm."*, *"Okay."*) plays about 1.2 s after you stop talking. → [docs/voice](docs/voice/README.md)
2. **Thinking (on the UNO Q).** The question goes over an SSH tunnel to the board, where a 1.2B-parameter language model fine-tuned on the professor's writing style streams back a short spoken reply. When an action is needed it emits a tool call (`move`, `display`, `mqtt_ack`, `read_yaw`) inside the text. → [cluster/llm](cluster/llm/README.md), [board/](board/README.md)
3. **Speaking.** Each phrase is synthesized by Pocket TTS, a small voice model fine-tuned to sound like the professor, together with a mouth track the 3D face plays in sync. → [docs/voice](docs/voice/README.md), [docs/face](docs/face/README.md)
4. **Moving.** While he talks, co-speech gestures follow the rhythm of the voice. A `move("bow gracefully")` call goes to a text-to-motion diffusion model: it samples 10 candidate motions, keeps the ones that pass a physical check for that action, and hands the best to NVIDIA's SONIC controller, which balances the G1 in MuJoCo physics at 50 Hz. *"Bow and then explain"* holds the speech during the bow; *"bow while you explain"* keeps talking. → [docs/motion](docs/motion/README.md)

## How well it works

All numbers come from the status log in [docs/REDESIGN_GOAL.md](docs/REDESIGN_GOAL.md).

| What | Result |
|---|---|
| Fine-tuned tutor vs. base model: calls a tool when one is needed | 24/25 vs. 0/25 |
| Fine-tuned tutor: first sentence ≤ 7 words (fast first audio) | 71/72 vs. 41/72 |
| Tutor speed on the UNO Q | 7.6 tokens/s |
| Text-to-motion, fresh held-out phrasings, per action (bow, wave, high five, point, nod, shrug, clap, beckon) | 19–20 / 20 for all eight |
| MQTT class protocol (status, LED, "I am done", yaw), real tutor | 20/20 |
| First audible answer after a spoken "bow" request | ~2.0 s |
| Wake phrase (synthetic voice test, not yet a real mic) | 20/20 detected, 0/20 false wakes |

Still open: filler latency (1.23 s vs. a 0.7 s goal), a real-microphone false-wake test, and *"explain X while you bow"* phrasings, which the fine-tune sometimes gets wrong.

## Run it

You need the laptop's `.venv`, the model bundles in `checkpoints/` and `runs/` (private, not in git), and the UNO Q on the network with its tutor service running.

1. Double-click **`Start Live Demo.cmd`**, or run `.venv\Scripts\python -m professor_action.live_demo`.
2. Wait for "Uno Q tutor ready". The page opens at http://127.0.0.1:8774/.
3. Click the page to allow sound and the microphone, stand in front of the camera, and say *"Hey Chris, …"*. **Stop listening** releases the microphone.

Useful options: `--no-board-io` (no MQTT/LED relay), `--scripted` (canned replies for testing). Add `?record=1` (video) or `?record=audio` to the URL for the recording mode that made the demo above.

## How it was built

| Piece | How | Details |
|---|---|---|
| **Tutor LLM** | Liquid AI's LFM2.5-1.2B-Instruct, LoRA-fine-tuned (rank 32) on 1,216 question → reply examples written by a Qwen3-32B teacher in the professor's style (from his own writing, which stays private). Merged, quantized to 4 bits (Q4_0) and served on the UNO Q by llama.cpp. | [cluster/llm](cluster/llm/README.md) |
| **Voice** | Qwen3-TTS (big, GPU) cloned the professor's voice to make hundreds of training clips; Pocket TTS (small, CPU) was fine-tuned on them so it runs live on the laptop. | [docs/voice](docs/voice/README.md) |
| **Face** | Blender Studio's Vincent character, edited into the professor; 9 mouth shapes + blink baked into one `glb`; lip sync from audio; gaze from a camera face detector. | [docs/face](docs/face/README.md) |
| **Actions** | NVIDIA Kimodo generated teacher motions for 46 body-level prompts × 24 samples; takes SONIC couldn't track were thrown out, leaving 2,972 training examples; a small diffusion model learned them from casual phrasings ("take a bow"). | [docs/motion](docs/motion/README.md) |
| **Body control** | NVIDIA's SONIC whole-body controller (pretrained) tracks every reference in MuJoCo at 50 Hz. | [docs/motion](docs/motion/README.md) |
| **Training compute** | Tufts HPC, one low-priority GPU at a time. Nothing runs on the cluster at demo time. | [cluster/](cluster/README.md) |

## Repository map

| Folder | What's in it |
|---|---|
| [`Start Live Demo.cmd`](Start%20Live%20Demo.cmd) | **Start here**: launches the live demo |
| [`professor_action/`](professor_action/README.md) | Laptop side: demo page, simulation, action selection, G1 presentation |
| [`head_display/`](head_display/README.md) | Shared runtime: voice, face, speech recognition, turns, board services |
| [`board/`](board/README.md) | UNO Q: LED sketch, services, config snapshots |
| [`cluster/`](cluster/README.md) | Tufts HPC jobs; [`cluster/llm/`](cluster/llm/README.md) is the tutor fine-tune |
| [`docs/`](docs/) | Guides for [voice](docs/voice/README.md), [motion](docs/motion/README.md) and [face](docs/face/README.md); [`REDESIGN_GOAL.md`](docs/REDESIGN_GOAL.md) (spec + status log); `media/`; `history/` |
| [`films/`](films/README.md) | The two Manim explainer films and their sources |
| [`g1_presentation/`](g1_presentation/README.md) | Real-G1 classroom presentation with the iPhone face |
| `motion/` | Shared G1 motion code: SONIC rollouts, text-to-motion and co-speech models, speech-aligned features (see [docs/motion](docs/motion/README.md)) |
| `voice/` | Speech synthesis helpers: the cloned professor voice (Qwen3-TTS), Piper fallback, voice setup |
| `language/` | The first-generation on-board language model, still shipped in the board bundle |
| `character/` | The professor's 3D character: the edited Vincent head (`human_base/`), the clay portrait, face reconstruction experiments, rig, clothes and export (see [docs/face](docs/face/README.md)) |
| `training/` | Training and data-preparation scripts (`python -m training.<name>`, usually through [cluster/](cluster/README.md)) |
| `setup/` | Download and verify the pinned public assets (`python -m setup.fetch_assets`) and their manifests |
| [`archive/`](archive/README.md) | Earlier designs, kept for history |

| If you want to… | Look at |
|---|---|
| change what the professor says or how | [cluster/llm](cluster/llm/README.md), [head_display/live_turn.py](head_display/live_turn.py) |
| add a new action | [docs/motion](docs/motion/README.md), [professor_action/action_captions.py](professor_action/action_captions.py) |
| change the voice or fillers | [docs/voice](docs/voice/README.md), [professor_action/make_fillers.py](professor_action/make_fillers.py) |
| change the page layout | [professor_action/live_page.html](professor_action/live_page.html), [head_display/face.js](head_display/face.js) |
| update the board | [board/](board/README.md), [head_display/package.py](head_display/package.py) |
| run something on the cluster | [cluster/](cluster/README.md) |

## Privacy

The professor's voice, likeness and derived weights stay on the laptop and the Tufts project directory (`checkpoints/`, `runs/` and `data/` are git-ignored). The fine-tuning text and style notes are private and are not in this repository; the docs describe them without quoting them.

## Built on

[LFM2.5](https://huggingface.co/LiquidAI) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) · [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [GEAR-SONIC](https://nvlabs.github.io/GEAR-SONIC/) · [Kimodo](https://github.com/nv-tlabs/kimodo) · [MuJoCo](https://mujoco.org/) · [Blender Studio "Vincent"](https://studio.blender.org/) (CC BY 4.0) · [MediaPipe](https://developers.google.com/mediapipe) · [Manim](https://www.manim.community/) · [Arduino UNO Q](https://www.arduino.cc/)

The first version of this project (scratch-trained language models, rendered films) is described in [docs/history/README-v1.md](docs/history/README-v1.md).
