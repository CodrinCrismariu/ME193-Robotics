# Archive

The project went through three designs before the current one. This folder keeps the code from the earlier ones, so the history is readable, without it cluttering the live tree. **Nothing the live demo, the board bundle, the G1 presentation or the films use lives here**, with one exception (below).

Every file keeps its original relative path under `archive/`. For example `action_head/train.py` is now `archive/action_head/train.py`, so old docs and commands still make sense if you add `archive/` in front. The tree before the move is tagged **`pre-reorg-2026-12-08`** (`git checkout pre-reorg-2026-12-08`).

## What is here

| Path | Generation | What it was |
|---|---|---|
| `demo.py`, `engine.py`, `app.py`, `render.py`, `showcase.py`, `Launch Instructor.cmd` | v1: workstation instructor | Type a question, get a rendered Blender/MuJoCo film of the professor and the G1. Scratch-trained 1.9M/11M language models, SemTalk co-speech, Vincent clay character. Its README is [docs/history/README-v1.md](../docs/history/README-v1.md). |
| `train_*.py`, `prepare_*.py`, `evaluate*.py`, `language.py`, `teaching_examples.py`, … | v1 | Training and evaluation for the scratch language models, intent and phrasing classifiers and the gesture models. |
| `world_*.py`, `hunyuan_shape.py`, `make_model_viewer.py`, `tripo_clay/`, `da3_head/`, `view_likeness/` | v1 | Face and character reconstruction experiments (TripoSR, Depth Anything 3, World Labs, Hunyuan). The face that shipped is described in [docs/face](../docs/face/README.md). |
| `pack_uno.py`, `pack_project.py`, `uno_q/` | v1 board | First App Lab app for the UNO Q (NumPy language model on the board). Replaced by [`head_display/package.py`](../head_display/package.py). |
| `action_head/` | v2: on-board action head | Speech-and-action token head that ran on the board, with its trials, audits and exports. Replaced by laptop-side text-to-motion ([docs/motion](../docs/motion/README.md)). |
| `professor_action/` (157 files) | v2/v3 | Earlier versions of the professor pipeline: voice tuning (`tune_pocket_acoustic.py`, …), offline rehearsals, reviews and benchmarks. The live files stayed in [`professor_action/`](../professor_action/README.md). |
| `cluster/train.sbatch`, `submit.sh`, `action-head*.sbatch` | v1/v2 | Cluster jobs for the archived training. Current jobs are in [cluster/](../cluster/README.md). |

## The one live dependency

`head_display/mqtt_service.py serve --role worker` (the old workstation worker that renders a film per MQTT request) imports `demo` and `engine` from here. `legacy_path()` in `head_display/mqtt_service.py` adds `archive/` to `sys.path` just for that role and for `simulate()`. The live demo and the board use other roles and do not touch it.

## Known loose ends

A few legacy files inside `character/` import modules that are now here. They are not used by the live system; run them with `archive` on `PYTHONPATH` if you need them.

Archived code still imports the shared modules by their old top-level names (`import sonic`, `import speech`). Those now live in `motion/`, `voice/`, `language/`, `training/`, `setup/` and `character/`; `mqtt_service.legacy_path()` puts those folders on the path for the worker role.
