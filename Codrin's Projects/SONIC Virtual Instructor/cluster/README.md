# Tufts HPC jobs

Training and offline generation run on the Tufts cluster; the live demo never does inference there. Submit every job
from the repo checkout inside the project directory, so the relative paths (`data/`, `checkpoints/`, `logs/`) land there.
Older v1 jobs live in [archive/cluster/](../archive/cluster/).

## Jobs

| Job | What it trains / produces | Submit | Outputs |
|---|---|---|---|
| [llm/](llm/README.md) | Tutor language model: teacher dataset, LoRA fine-tune of LFM2.5-1.2B, GGUF Q4_0 for the UNO Q, behaviour eval | see [llm/README.md](llm/README.md#11-reproduce) | `data/llm/`, `checkpoints/llm/<name>/`, `logs/llm-*-<job>.out` |
| [action-v2.sbatch](action-v2.sbatch) | Text-conditioned action diffusion v2 ([training/train_action_v2.py](../training/train_action_v2.py)), then its two ONNX stages | `sbatch cluster/action-v2.sbatch --out <dir> [--steps N ...]` | the `--out` directory; `logs/action-v2-<job>.out` |
| [kimodo-v2.sbatch](kimodo-v2.sbatch) | Kimodo teacher motion takes for live text-to-motion v2 ([professor_action/kimodo_teacher.py](../professor_action/kimodo_teacher.py)); resumable, finished takes are skipped | `ROWS=... OUTDIR=... SAMPLES=8 sbatch cluster/kimodo-v2.sbatch` (all optional) | `data/professor-action/kimodo-v2/`; `logs/kimodo-v2-<job>.out` |
| [stream-motion.sbatch](stream-motion.sbatch) | Co-speech motion policy ([training/train_block_motion.py](../training/train_block_motion.py)) from `data/cospeech.npz` | `sbatch cluster/stream-motion.sbatch` | `checkpoints/block-motion.pt`; `logs/instructor-stream-<job>.log` |
| [film-qwen.sbatch](film-qwen.sbatch) | Explainer-film narration takes with Qwen3-TTS 1.7B Base cloned from the private professor reference ([films/explainer/qwen_takes.py](../films/explainer/qwen_takes.py)) | `sbatch cluster/film-qwen.sbatch` | `$B/film-qwen/takes/`; `logs/film-qwen-<job>.out` |

`$B` = `/cluster/tufts/c26fa1me0193/ccrism01`. Each job activates its own env there (`llm-env`, `kimodo-env`,
`qwen-tts-env`, `mujoco-env`).

## House rules

- **Private project directory only:** envs, model downloads, caches, datasets, checkpoints and renders go under
  `/cluster/tufts/c26fa1me0193/ccrism01`, never `$HOME` (quota). Jobs set `umask 077` where they handle private data.
- **One low-priority GPU at a time** for this project: `--nice=10000`, preferably the `preempt` partition with
  `--requeue`. `kimodo-v2`, `stream-motion`, `llm/dataset` and `llm/train` request the `gpu` partition as committed;
  add `--partition=preempt --requeue` when submitting. Leave other jobs under the account alone.
- **Never store tokens** (Hugging Face or other) in scripts, env files or logs. The LLM jobs run with
  `HF_HUB_OFFLINE=1` against an already-populated cache.
- The professor's voice, likeness, text, derived weights and listening ratings are private. Bring back to the laptop only
  the selected working bundles, after checking free space. Recovery receipts for older local experiments are in
  [storage-archive-20261130/](storage-archive-20261130/).
