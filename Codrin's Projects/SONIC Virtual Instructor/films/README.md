# Explainer films

Two short films made with [Manim](https://www.manim.community/) (the animation library behind 3Blue1Brown's videos).

| Film | Length | Narration | What it shows |
|---|---|---|---|
| [**Chris's Retirement Plan**](explainer/Chris_Retirement_Plan.gif) | 1:56 | The professor's voice, cloned with Qwen3-TTS 1.7B | The whole system: speech → Uno Q tutor → tool calls → text-to-motion → SONIC on the G1, with the professor's 3D face lip-syncing the narration |
| [**How the LLM and LoRA work**](llm_lora/LLM_and_LoRA.gif) | 3:02 | Codrin's own recording | Inside the tutor: tokens, the 16-block hybrid stack, attention (Q, K, V, softmax, causal mask, 32 heads), next-token sampling and tool-call tokens, then LoRA (W + BA, rank 32), training data, merging and 4-bit export |

The linked GIFs are silent fast-forward previews (6× speed). The full films with sound (`*.mp4`, including earlier cuts) are kept on the project laptop and are not in git; render them with the commands below.

## `explainer/`: the system film

| File | Role |
|---|---|
| [`pipeline.py`](explainer/pipeline.py) | The Manim scene (`Pipeline`). One beat per stage of the system; waits on narration timing. |
| [`narrate.py`](explainer/narrate.py) | Builds the narration: writes the Qwen job input (`--lines`), then picks the best of several takes per sentence with Whisper and assembles `audio/beatN.wav` + `audio/timing.json` (`--qwen DIR`). |
| [`qwen_takes.py`](explainer/qwen_takes.py) | Runs on a Tufts GPU ([`cluster/film-qwen.sbatch`](../cluster/film-qwen.sbatch)): Qwen3-TTS 1.7B Base voice clone, several takes per line. |
| [`face_frames.py`](explainer/face_frames.py) | Renders the professor's 3D face lip-syncing the narration (same face and mouth model as the live demo; see [docs/face](../docs/face/README.md)). |
| [`check_frames.py`](explainer/check_frames.py) | Contact sheet of frames from a rendered video, for checking layouts. |
| `audio/` | The assembled narration beats and timing. |

```powershell
.venv\Scripts\python -m films.explainer.narrate --qwen <takes dir>        # assemble narration
.venv\Scripts\python -m films.explainer.face_frames <out> --track          # face track
cd films\explainer
.venv\Scripts\python -m manim -qh --media_dir C:\temp\manim pipeline.py Pipeline
```

## `llm_lora/`: the LLM and LoRA film

| File | Role |
|---|---|
| [`llm_film.py`](llm_lora/llm_film.py) | The Manim scene (`LLMFilm`), 9 scenes. Every animation waits on the spoken word it illustrates (`cue(word)`), so the picture follows the recording. |
| [`transcribe.py`](llm_lora/transcribe.py) | Whisper word timestamps for the voiceover → `voice/timing.json`. |
| [`tex.py`](llm_lora/tex.py) | LaTeX-looking math without a LaTeX install: matplotlib mathtext (Computer Modern) → SVG → Manim. |
| [`script.md`](llm_lora/script.md) | The narration script with visual notes and a fact sheet with sources. |
| `voice/` | The voiceover recording and its word timing. |

```powershell
.venv\Scripts\python -m films.llm_lora.transcribe                          # from the repo root
cd films\llm_lora
..\explainer\.venv\Scripts\python -m manim -qh --media_dir C:\temp\manim llm_film.py LLMFilm
```

**Notes.** Manim lives in its own environment at `films/explainer/.venv` (not tracked). Render with `--media_dir` outside the project path: the apostrophe in "Codrin's Projects" breaks Manim's ffmpeg concat step. The next-token percentages and the loss curve in the LLM film are illustrative and labelled so on screen; every other number comes from the model files or [docs/REDESIGN_GOAL.md](../docs/REDESIGN_GOAL.md).
