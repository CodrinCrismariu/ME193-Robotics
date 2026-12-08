# Instructor speech

The app can read a new reply in the professor’s reference voice or in a stock neural voice. It synthesizes the waveform before generating movement, so a slower delivery or a pause changes the motion input. The reply on the screen and on MQTT keeps the original numbers and spelling.

| Voice | How the speaker is selected | Where it runs |
| --- | --- | --- |
| Qwen3-TTS 0.6B Base | A recording and the words actually spoken in it condition each new reply. A named-speaker checkpoint can be loaded after supervised fine-tuning. | Desktop CPU in the supplied setup. The model and audio tokenizer are about 2.51 GB of weights on disk. |
| Piper VITS medium | A small, single-speaker ONNX network supplies the voice. Fine-tuning the matching training checkpoint produces another ONNX voice. | Desktop CPU. The ONNX and JSON are also portable to compatible ARM64 runtimes. UNO Q playback and inference have to be measured on the board. |

The Qwen prototype uses the interview with Chris Rogers supplied for this project. The reference is the first 5.55 seconds. I isolated speech from the stereo mix using Hybrid Demucs and checked the reference transcript against the burned-in captions and a local recognizer. The 9.48–17.20 second excerpt is reserved for evaluation. Both excerpts come from the same interview and recording conditions. The model uses the published Base weights. The recording shows a single seated interview and samples only a small part of the professor’s speaking range. [Tufts CEEO interview](https://www.linkedin.com/posts/tuftsceeo_tufts-university-department-of-mechanical-activity-7312458106267979776-Eov8) · [Hybrid Demucs bundle](https://docs.pytorch.org/audio/2.8.0/generated/torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS.html) · [Qwen model](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)

## Set up the reference voice

Run these commands from the instructor project using its main Python environment. Qwen uses its own Python environment so its Transformers version can coexist with the motion encoders. First-time setup downloads the pinned model files. The voice worker loads those files locally at inference.

```powershell
.\.venv\Scripts\python.exe setup_voice.py
```

Start with a WAV file and an exact transcript for the chosen passage. A short clean recording with one speaker, natural delivery and a complete sentence works well for the first test. Use `--separate` on a clip with backing music. That option downloads the torchaudio separation weights on first use. This command recreates the interview profile from the stereo track.

```powershell
.\.voice-env\Scripts\python.exe prepare_voice.py assets/voice/private/stereo.wav --start 0 --end 5.55 --held-out 9.48 17.20 --label "Chris Rogers (synthetic)" --transcript "I believe that all humans, kids and adults, want to be appreciated. They want their opinions valued." --source-url "https://lnkd.in/p/eNBSGR6Q" --separate
```

To extract that stereo track from a local copy of the interview use `ffmpeg -i interview.mp4 -vn -ac 2 -ar 44100 stereo.wav`. To use another recording, supply its actual time bounds and transcript. The generated profile, reference and evaluation excerpt live under `assets/voice/private/`. Each demo writes `voice.wav` and `voice.json` to its run folder. The JSON records the synthesis mode, model and audio checksums. Exact replies and voice settings reuse a local WAV cache.

With a profile installed, the normal app, CLI and MQTT worker load the reference voice automatically. To set an alternative private profile, point `INSTRUCTOR_VOICE_PROFILE` to its JSON. To use the stock model, select Piper explicitly.

```powershell
.\.venv\Scripts\python.exe setup_voice.py --piper-only
$env:INSTRUCTOR_TTS = "piper"
.\.venv\Scripts\python.exe demo.py "Explain feedback control."
```

Piper uses the English Hi-Fi TTS reader 92 model, trained on 27.3 hours of the clean Cori Samuel recordings. Dataset attribution is NVIDIA Corporation, CC BY 4.0. The model card accompanies the downloaded model at `assets/voice/MODEL_CARD`. [Hi-Fi TTS corpus](https://www.openslr.org/109/) · [Piper voice files and card](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/hifi_tts_92/medium)

## Listen and compare

On the same 28-word feedback-control answer, a separate unprompted speech recognizer recovered every word from both neural voices. The older system voice produced three word edits. An independent speaker model compared each waveform with the reserved interview excerpt. The real transcript prompt excerpt scored 0.9673 against the reserved excerpt. A listener who knows the professor should judge the likeness directly. [WavLM speaker model](https://huggingface.co/microsoft/wavlm-base-plus-sv)

| Reading of the same answer | Seconds | Recognizer edits / 28 words | Held-out speaker cosine |
| --- | ---: | ---: | ---: |
| Qwen reference voice | 8.560 | 0 | 0.9408 |
| Stock Piper | 9.834 | 0 | 0.3778 |
| Previous system voice | 9.848 | 3 | 0.8918 |

On a Ryzen 7 PRO 4750U, the first Qwen worker took about 102 seconds from launch to an 8.56-second WAV with four CPU threads. Replaying an exact reply and profile uses the cached PCM. The program reports its model, conditioning and file checksum in the run's `voice.json`. A second unprompted recognizer, Whisper small.en, recovered all 28 words of the feedback answer and all 27 words of a separately generated IMU answer. The greedy recognizer had five edits on the IMU clip. Whisper also recognized all the words from the two comparison voices. See `runs/phrasing-review/voice-whisper-evaluation.json`. The acoustic measurements live in `runs/phrasing-review/voice-evaluation.json` and apply to one clip from one interview. Raw interview excerpts and private speaker files stay out of the source archive.

To repeat the measurement, install the gesture feature environment with `setup_gestures.py`, fetch the independent verification network using `python setup_voice.py --evaluation`, then run the following in the project directory.

```powershell
.\.gesture-env\Scripts\python.exe evaluate_voice.py --reference assets/voice/private/reference.wav --held-out assets/voice/private/held-out.wav --target-text runs/phrasing-review/professor-feedback/reply.txt --candidate professor runs/phrasing-review/professor-feedback/voice.wav --candidate piper runs/phrasing-review/piper-feedback/voice.wav --candidate previous runs/phrasing-review/previous/feedback/voice.wav --output runs/phrasing-review/voice-evaluation.json
```

To cross-check using Whisper, install `faster-whisper==1.2.1` in the evaluation environment and add `--whisper-model /path/to/faster-whisper-small.en` to that command. The released model snapshot used here is `d1d751a5f8271d482d14ca55d9e2deeebbae577f`. [Whisper small.en model](https://huggingface.co/Systran/faster-whisper-small.en/tree/d1d751a5f8271d482d14ca55d9e2deeebbae577f)

## Fine-tune the speaker

For a first pilot, collect about 30 minutes of clean, consented speech across three or more sessions. This is a proposed experiment. Record the professor explaining sensors, using numbers, reading commands and speaking conversationally. Keep a single speaker per clip and correct every transcript. Reserve one complete session for model selection and another for the final listening test. Keep the few-second conditioning recording separate from the target clips. The 22-second interview supports a reference-voice demonstration. It provides too little independent material to evaluate speaker fine-tuning.

The Qwen trainer expects one JSON object per utterance. Use absolute paths and the same reference recording for all rows. Only training-session clips go into `train_raw.jsonl`.

```json
{"audio":"/data/rogers/train/session-01/utt004.wav","text":"Check the encoder after the wheel turns.","ref_audio":"/data/rogers/reference.wav"}
```

Copy the downloaded full `assets/voice/qwen-base` directory to `/data/models/qwen-base` on the training host. The pinned trainer copies that directory when saving each checkpoint and uses CUDA, BF16 and FlashAttention 2. In a Linux environment with compatible CUDA PyTorch, install `qwen-tts==0.1.1`, `tensorboard`, and `flash-attn --no-build-isolation`. The following pilot uses the 0.6B checkpoint and three epochs. Its arguments are a starting point. Periodically synthesize held-out lecture sentences, check the numbers and final words, and listen with the speaker before choosing an epoch. The supplied commands do not submit or alter any cluster job. [Qwen single-speaker training guide](https://github.com/QwenLM/Qwen3-TTS/tree/022e286b98fbec7e1e916cb940cdf532cd9f488e/finetuning)

```bash
git clone https://github.com/QwenLM/Qwen3-TTS.git
cd Qwen3-TTS
git checkout 022e286b98fbec7e1e916cb940cdf532cd9f488e
cd finetuning
python prepare_data.py --device cuda:0 --tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz --input_jsonl /data/rogers/train_raw.jsonl --output_jsonl /data/rogers/train_codes.jsonl
python sft_12hz.py --init_model_path /data/models/qwen-base --output_model_path /data/rogers/output --train_jsonl /data/rogers/train_codes.jsonl --batch_size 2 --lr 2e-6 --num_epochs 3 --speaker_name rogers
```

Point the normal app at the chosen checkpoint and speaker using `INSTRUCTOR_TTS=qwen-finetuned`, `INSTRUCTOR_QWEN_MODEL=/path/to/checkpoint-epoch-N` and `INSTRUCTOR_VOICE_SPEAKER=rogers`. The app then uses Qwen’s named-speaker inference method. The production demo currently uses the Base model with its short audio prompt.

For a compact fine-tuned voice, use 22,050 Hz mono clips and a UTF-8 `filename.wav|Exact transcript.` file. Use the pinned Piper training source below. Its warm start option resets the optimizer and epoch counter. Download the matching medium training checkpoint into a private working folder. The ONNX is for inference. [Piper training guide](https://github.com/OHF-Voice/piper1-gpl/blob/ed9beda3d9c9afab03f6b61e06eb76b2d56e03dc/docs/TRAINING.md) · [Hi-Fi 92 training checkpoint](https://huggingface.co/datasets/rhasspy/piper-checkpoints/tree/3901a993115340e514df25d19f613a4529390f31/en/en_US/hifi_tts_92/medium)

```bash
git clone https://github.com/OHF-Voice/piper1-gpl.git
cd piper1-gpl
git checkout ed9beda3d9c9afab03f6b61e06eb76b2d56e03dc
python3 -m venv .train-env
source .train-env/bin/activate
python3 -m pip install -e '.[train]'
./build_monotonic_align.sh
python3 setup.py build_ext --inplace
python3 -m piper.train fit --data.voice_name rogers --data.csv_path /data/rogers/train.csv --data.audio_dir /data/rogers/train --data.espeak_voice en-us --data.cache_dir /data/rogers/cache --data.config_path /data/rogers/rogers.onnx.json --model.sample_rate 22050 --data.batch_size 16 --model.warmstart_ckpt /data/rogers/base-medium.ckpt --trainer.max_epochs 50
python3 -m piper.train.export_onnx --checkpoint /data/rogers/chosen.ckpt --output-file /data/rogers/rogers.onnx
```

Copy `rogers.onnx` and its adjacent `rogers.onnx.json` to the target system. Set `INSTRUCTOR_TTS=piper` and `INSTRUCTOR_VOICE_MODEL=/path/to/rogers.onnx`. Keep the private references and trained speaker files with the project owner.

