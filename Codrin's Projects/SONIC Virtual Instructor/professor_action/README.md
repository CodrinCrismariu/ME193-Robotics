# Decoupled professor and SONIC action model

The Uno Q hosts the 1.2B tutor, speech synthesis, face, and action generation. Each pair of generated motion tokens expands to four 64-dimensional SONIC references over 80 ms. The laptop runs the G1 controller and MuJoCo. The current professor voice is the single-speaker Piper model trained on the approved Qwen takes. The laptop keeps the deployed `piper-070` voice and `state-native` action bundle. The private Tufts archive holds the earlier Pocket students. Its [recovery receipts](../cluster/storage-archive-20261130/) list the archive paths and SHA-256 hashes.

The [offline training and G1 tests](offline_training.md) cover the subsequent voice refresh, previously unseen contact instructions, and replay estimates for the disconnected Uno Q.

## Spoken cues and measured joint state

The word model learns from 390 Kimodo trajectories paired with speech, 84 additional annotated descriptions, and unrelated speech. The original pairing procedure used named cue words as weak training labels. The deployed timing model scores contextual word embeddings. It can delay each stage until its phrase is heard. The 1.2B tutor generates each conversational reply. Source trajectories and example replies serve only as training or evaluation material.

The native VITS export exposes the phoneme durations used to synthesize the utterance. The motion generator uses those durations when it can map them to the spoken words and otherwise aligns the finished waveform. The tablet schedules the resulting motion against Web Audio playback. A separate Uno process receives simulated joints, joint velocities, gravity, and angular velocity on UDP 5557 and sends corrected references on TCP 5556. The 50 Hz simulator keeps running while the tutor is thinking, between sentences, and between turns. A physical G1 needs the corresponding onboard feedback source. Hardware motion has been evaluated in simulation only.

Run training and model comparisons from the private project checkout on Tufts. Keep the training datasets, teacher weights and experimental checkpoints there. From that checkout, these commands reproduce the two trained additions using the prepared motion datasets and the same whole-action prior described below.

```sh
python -m professor_action.transition_data --out data/professor-action/transition-states-v2
python -m professor_action.train_cues --out checkpoints/professor-action/state-native
python -m professor_action.state_decoder --data data/professor-action/transition-states-v2 --out checkpoints/professor-action/state-native --native-grid --clean-fraction 0.68
python -m professor_action.split_vits checkpoints/professor-action/piper-070
```

The retained `state-native` bundle includes `action-tokens.onnx`, `action-config.npz`, `action-plan.onnx`, and `action-plan.npz`. Their training source is the `action-guided` directory in the private Tufts archive. The final service uses `INSTRUCTOR_ACTION_HEAD=tokens`, `INSTRUCTOR_TOKEN_BUNDLE=tokens-native`, `INSTRUCTOR_STATE_DECODER=tokens-native`, `INSTRUCTOR_PARTIAL_OPENING=1`, and `INSTRUCTOR_VITS_BUNDLE=piper-professor-070-clock`. The reference voice and distilled weights are private course materials.

The novel-action benchmark freezes all learned weights and fixes each physical criterion before testing. It screens 715 motion tracks for a qualifying 280 ms hold and checks reachability inside the simulated G1's joint limits. The tracked palm and body landmarks are evaluation instruments. The deployment does not load the test prompts or pose criteria. The two fixed protocols are in [the first action holdout](unseen_actions.json) and [the geometric holdout](unseen_geometry.json). The [final validation folder](../runs/professor-action/final-validation/) contains the microphone inputs, browser audio, controller traces, checkpoints' hashes, and scores.

## Motion sources and reproduction

1. The bow comes from episode 126 of the public [Kimodo G1 trajectory dataset](https://huggingface.co/datasets/cagataydev/kimodo-g1-motion-v1). The handshake uses performer A in CMU take 18_01, and the high five uses performer A in take 20_11. Place each actor's ASF and the corresponding AMC in `assets/teachers/cmu`. The recordings and actor descriptions are available from the [CMU motion library](https://mocap.cs.cmu.edu/search.php).
2. Use the existing BEAT2 pose, word, and audio manifests. From the project root run `python -m professor_action.oracle` for the source-versus-controller movie. Run `python -m professor_action.native_data` to reconstruct all training and evaluation token streams directly at 50 Hz. Every four-frame target comes from the source at its native timeline. [BEAT2](https://pantomatrix.github.io/EMAGE/)
3. For the larger command set, install NVIDIA's official Kimodo package and stage the G1 weights, both LLM2Vec adapters, and authorized Meta-Llama-3-8B-Instruct weights. `kimodo_teacher` runs the full G1 diffusion model. It saves the text, side, source frame rate, sample index, and seed next to the qpos trajectory. `validate_teacher` replays each trajectory through the actual SONIC controller and records reasons for rejected samples. `paired_actions` aligns spoken explanations at measured word boundaries. [Kimodo](https://github.com/nv-tlabs/kimodo)
4. `train_motion` learns a two-stage residual vocabulary and a causal transformer using training speakers only. Its held-out loss and code accuracy are teacher-forced metrics. `evaluate_motion` uses free-running tokens and measures the resulting robot motion. `calibrate_motion` selects decoding temperature using training speakers.
5. To use a selected export, install `action-tokens.onnx` and `action-config.npz` in `assets/edge-motion/tokens` on the Uno and select `INSTRUCTOR_ACTION_HEAD=tokens` for the instructor service. Select `previous` to replay the earlier decoupled baseline. The normal playback endpoint maintains token history across clauses. Deliberate actions are generated by the same causal policy in tokens mode.

## Voice sources and reproduction

The clone conditions on `private/reference.wav` and the exact reference transcript in `profile.json`. Reserve `held-out.wav` for evaluation. Keep the professor recordings, synthetic training corpus, and reference-conditioned checkpoints in the private project.

1. `voice_lines` builds the 200-line pilot. `scale_text` produces the additional grounded robotics lines. `teacher_voice` renders the text using Qwen3-TTS 0.6B Base with the consented original audio and transcript. The Qwen checkpoint and transcript are required to exactly reproduce the conditioning. Sampling can differ between CPU and GPU. [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
2. `audit_voice` checks decoded speech against the written line with a separate wav2vec2 model and aligns words using CTC. The pilot also undergoes a text suitability check. The acoustic loss uses normalized latents from the original Pocket Mimi encoder.
3. In an environment with the official Pocket Python source under `assets/teachers/pocket`, run `python -m professor_action.train_voice --base assets/voice/private/pocket-cache/pocket-2m --out checkpoints/professor-action/pocket-2m-overfit32 --manifest data/professor-action/overfit32.jsonl --lines 32 --steps 250`. Larger runs use a different output and manifest. `training.json` records the exact row IDs, stock and adapted weight hashes, trainable parameter count, and fixed-seed training loss. [Pocket TTS](https://github.com/kyutai-labs/pocket-tts)
4. Install a candidate under a distinct `models/pocket-2m-...` or `models/pocket-7m-...` directory on the Uno. `board_voice` uses the board's installed Pocket binary to export a new reference state, synthesize unseen lines, and measure time to audible PCM. Use `python -m head_display.pocket --size SIZE --bundle NAME` to select a tested bundle. The service caches speech by checkpoint digest, reference digest, and exact text.
5. The digital conversation test sends WAVs into the real board input endpoint, captures the browser Web Audio mix, and records the controller packets in the laptop simulator. `scripted_questions.ps1` makes the ten input WAVs on Windows. First-word timing starts at the last audible input sample. The board's PCM microbenchmark measures a different interval.

The Slurm scripts use one GPU, nice value 10000, and a shared singleton job name. Submit dependent stages in order and exclude the nodes currently holding the user's unrelated runs. The interactive demos target the laptop simulation. Tests on the physical robot require its Jetson to be online.

## Listening-guided distillation

The first blind panel randomizes 2M, 7M, and Qwen independently on every line. On the first three lines the listener selected C, A, and B. Each decoded to the original Qwen teacher. Keep that listening result alongside the independent word-error and speaker-embedding scores.

The second curriculum adds short instructions, conversational corrections, rising questions, and varying emphasis. Run `more_voice.sbatch` from the private training root, then submit `speaker_students.sbatch` with an `afterok` dependency on the generation and audit job. The latter reads 4,000 distinct accepted training examples and renders the separate 30-line second test set. Both students start from their own first-round weights and use the same random seed for training-row selection.

`speaker_distill.py` updates the upper acoustic layers, the one-step noise network, and the learned projection of the real voice reference. It runs the same end-of-pause preprocessing used by the native Pocket reference exporter. A portion of each batch is decoded to audio. The loss compares Qwen ECAPA speaker embeddings, spectral envelopes, and periodicity on matched utterances. Short free-running student sequences provide acoustic histories that the student actually produces during playback. The 7.72-second original held-out excerpt is reserved for evaluation.

`conditioning_examples.py` constructs the alternate conditioning recordings entirely from accepted Qwen training lines and the original 5.55-second input. `board_voice.py --reference FILE --label NAME` renders an isolated reference without changing the running service profile. `codec_voice.py` measures what is lost when Qwen audio is encoded and decoded with an unchanged Pocket codec. `decoder_distill.py` trains the final decoder layers on paired Qwen audio, validates on separate calibration lines, and can apply the resulting decoder patch to either acoustic checkpoint of the matching size. `compare_timbre.py` reports pitch, speaking time, and spectral differences between recordings of the same text with Praat and SciPy.

## Training a single-speaker Piper voice

Piper learns the professor's voice from paired transcripts and Qwen audio. Its phoneme encoder, duration predictor, acoustic flow and waveform generator are trained together. The initial weights come from the 22,050 Hz Hi-Fi TTS reader 92 checkpoint. Keep its U.S. English phoneme map and five merged diphthongs for training and inference. The upstream model card credits Cori Samuel and the NVIDIA Hi-Fi Multi-Speaker English TTS Dataset under CC BY 4.0. [Base checkpoint and model card](https://huggingface.co/datasets/rhasspy/piper-checkpoints/tree/main/en/en_US/hifi_tts_92/medium) · [Piper training guide](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md)

1. Clone `OHF-Voice/piper1-gpl` into `assets/tools/piper-trainer` at commit `ed9beda3d9c9afab03f6b61e06eb76b2d56e03dc`. Place the upstream training checkpoint at `assets/teachers/piper-hifi92/base.ckpt` and the matching `config.json` and `MODEL_CARD` in that directory.
2. Use a dedicated Linux environment named `piper-env` with CUDA PyTorch, SoundFile, librosa, ONNX, Lightning 2.5, Cython 3, pysilero-vad and Piper 1.8.0. The run used PyTorch 2.11.0+cu128. Install the pinned source's Python modules alongside the wheel's compiled eSpeak bridge and data. From the private training root, run the following in Bash.

   ```sh
   export PATH="$PWD/piper-env/bin:$PATH"
   package_dir=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
   rsync -r --include='*/' --include='*.py' --exclude='*' assets/tools/piper-trainer/src/piper/ "$package_dir/piper/"
   bash assets/tools/piper-trainer/build_monotonic_align.sh
   ```

3. `piper_student.sbatch` runs the 35-epoch first fit on 1,920 audited candidate lines. The exact optimizer, validation and calibration splits are written with the checkpoint. `piper_articulation.sbatch` starts with those weights, adds Qwen examples and doubles the waveform training window. Submit the latter with an `afterok` dependency on the first job. Each job uses one GPU. The eight lines in `voice-transfer-test.jsonl` are separate from the training corpus.
4. Export a snapshot with `python -m professor_action.piper_student export --checkpoint PATH --out BUNDLE/professor.onnx` and copy the training run's `professor.onnx.json` beside it. `python -m professor_action.split_vits BUNDLE` splits the vocoder from the acoustic model and checks that overlapping chunks of identical latents reconstruct the full waveform. The test records the maximum sample error in `streaming.json`.
5. Put the files in a directory under the Uno instructor's `models`. The board uses its ONNX Runtime install with the Piper 1.8.0 aarch64 wheel and pathvalidate in `vendor/piper-1.8.0`. Use `python -m professor_action.board_vits --bundle NAME --lines FILE --out DIR` for timed synthesis. Set the service environment variable `INSTRUCTOR_VITS_BUNDLE=NAME` to use that bundle for live answers. The live voice cache includes both the model and settings hashes.

## Generating deliberate motion

The autoregressive model uses three causal transformer layers of width 128 with four attention heads. It predicts two residual motion IDs from 256 entries per codebook. In the extended model a text-conditioned diffusion prior samples a trajectory in a PCA basis learned from the 390 validated Kimodo takes. The language model scores token pairs against that generated trajectory at each time step. Speech gestures continue through the same autoregressive model after the deliberate action. The deployed model reads weights, a vocabulary, and the trajectory basis. Each new instruction gets newly generated motion.

To reproduce the optional guidance, run `professor_action.plan_data`, `professor_action.plan_net`, and `professor_action.guided_tokens` after fitting the base motion transformer. Export through PyTorch with ONNX installed. Set `INSTRUCTOR_ACTION_HEAD=tokens` and `INSTRUCTOR_TOKEN_BUNDLE` to the directory holding the guided ONNX models. The independent `evaluate_intent` classifier learns the labeled motion families from the teacher. Its fourth-sample validation measures the classifier's reliability. Viewer recognition and classifier recognition are separate measurements.
