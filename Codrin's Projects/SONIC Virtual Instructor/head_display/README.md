# head_display: the professor's shared runtime

> **Start here.** This package holds the runtime shared by the laptop demo and the UNO Q board: turns, voice, face, speech recognition and the board services. The live demo's entry point is [`professor_action/live_demo.py`](../professor_action/README.md); the project overview is the [root README](../README.md). Topic guides: [voice](../docs/voice/README.md) · [face](../docs/face/README.md) · [motion](../docs/motion/README.md) · [board](../board/README.md). The text below the map is the original guide to the mounted (board-served) professor and is still accurate for that flow; `package.py` ships this file inside the board bundle.

| Area | Files |
|---|---|
| A conversation turn | `live_turn.py` (streams the tutor's reply, runs tool calls, holds speech during actions), `phrases.py` (speech boundaries and phrase cuts), `service.py` (the instructor HTTP service) |
| Talking to the UNO Q | `board_io.py` (MQTT + LED relay client and board side), `bridge_main.py` + `app.yaml` (App Lab entry), `package.py` (builds the board bundle), `setup.sh`, `*.service` |
| Hearing | `display_asr.py` (`LocalWhisper`), `speech_input.js`, `client_asr.js`, `asr_worker.js` |
| Speaking | `pocket.py`, `install_pocket.py` (Pocket TTS), `laptop_voice.js` (plays phrases and fillers through the face), `speech_activity.py`, `playback_cancel.py` |
| The face | `face.js`, `portrait_scene.js`, `player.js`, `attention.js` (gaze), `build_face.py`, `capture.py`, `articulation.py` |
| Motion | `action_v2.py` (text-to-motion sampler), `action_text.py` (MiniLM caption embedding), `motion_features.py`, `live_simulation.py` and `live_session.py` (50 Hz G1 simulation), `listening_control.py` (stance while listening), `streaming.py`, older paths `kimodo_turn.py`, `native_action.py` |
| Laptop display (older flow) | `laptop.py` (**Talk to Instructor.cmd**), `display_server.py`, `display_certificate.py`, `index.html` |
| Tests | `test_*.py`, run with `python -m pytest head_display` |

---

## Mounted professor

The Uno Q runs the tutor, device tools, professor voice and mouth timing. The display runs the camera and microphone models and sends its completed transcript to the Uno Q. The G1 EDU's Jetson runs the SONIC deployment when the robot is connected. The original board page at **http://10.243.94.25:8088/** still serves playback and the Uno's own microphone.

## Talking from the laptop

Run **Talk to Instructor.cmd** to connect through ArduinoApps and open the [laptop display](http://127.0.0.1:8093/talk). Keep the launch window open when it starts the service. Click **Start conversation**, grant microphone access, and speak when the display says **Listening**. Recognition starts during the final pause. The laptop uses the English INT8 Whisper model through native Sherpa ONNX when available. The browser worker runs the same model for iPad and as a fallback. The Uno Q receives the finished text. The page shows what you said and reopens the microphone after playback. **Mute mic** releases the microphone. [Sherpa ONNX](https://k2-fsa.github.io/sherpa/onnx/wasm/index.html)

**Enable gaze** turns on the display's front camera. The local face detector estimates where people are in the frame, then the avatar turns its eyes and head toward the current viewer. It eases back into idle movement when the viewer leaves. The face blinks using the original Blender eyelid rig, including during speech. The toggle releases the camera. [MediaPipe Face Detector](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector/web_js)

**Stop reply** appears on the display playing the current answer. It cancels playback and releases queued SONIC references. The display returns to **Listening** once the Uno Q has ended the turn.

For a voice comparison, [open the stock Piper voice](http://127.0.0.1:8093/talk?voice=piper) while the launcher is running. It uses the Lessac medium voice for that tab. [Microphone-only mode](http://127.0.0.1:8093/talk?output=ipad) sends the local transcript while the board page plays the reply elsewhere. Use one active microphone tab.

To enable native recognition in a fresh Windows project environment, install the tested runtime into the launcher's virtual environment.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: sherpa-onnx==2.0.3
```

## iPad display

Safari needs a trusted HTTPS address to grant the display access to its microphone and camera. The laptop can serve the same display on its Wi-Fi address and forward the finished transcript to the Uno Q. Use a certificate already trusted by the iPad, or issue a short-lived local one with OpenSSL. Replace the example IP with the laptop's current Wi-Fi address.

```powershell
$displayIp = "192.168.1.20"
$certFolder = Join-Path $env:LOCALAPPDATA "SonicInstructor\ipad-display"
python -m head_display.display_certificate --ip $displayIp --out $certFolder
python -m head_display.laptop --listen $displayIp --display-port 8091 --tls-cert (Join-Path $certFolder "display.pem") --tls-key (Join-Path $certFolder "display.key") --no-open
```

Install the public `display-root.cer` on the iPad and enable trust for it in **Settings → General → About → Certificate Trust Settings**. Open the private pairing link printed by the launcher on the iPad. Then tap **Start conversation** and grant access to the device microphone. Gaze uses a separate camera toggle. [Apple certificate trust instructions](https://support.apple.com/en-us/102390)

For a mounted iPad with a separate microphone, run the laptop's microphone view with `--ipad-output` and add `--face-only` to the HTTPS display launch. In face-only mode the iPad plays the reply and can enable its camera without opening a microphone. The private pairing redirect keeps that mode and the playback setting. [Paired browser test](../runs/professor-action/voice-motion-stack/display-polish/decoder-polish/face-only/verified-face-only.json) [Paired Uno Q test](../runs/professor-action/voice-motion-stack/display-polish/decoder-polish/face-only/verified-uno-face-only.json)

To rebuild the laptop assets, use your authorized copy of the three `tiny.en` INT8 Whisper files from `~/sonic-instructor/models/sherpa-onnx-whisper-tiny.en` on the Uno Q.

```powershell
python -m head_display.install_display_assets --whisper "C:\path\to\sherpa-onnx-whisper-tiny.en"
python -c "from head_display.package import build_face_player; build_face_player()"
```

The [private simulator demo](http://127.0.0.1:8774/) uses Faster Whisper with the cached Systran small.en checkpoint on the laptop. Install the optional runtime with `python -m pip install faster-whisper==1.2.1`. The demo uses the bundled tiny.en recognizer if the checkpoint is missing. The Uno Q decisions panel shows the request text, tool calls, and execution results. [Faster Whisper small.en](https://huggingface.co/Systran/faster-whisper-small.en)

## Display and speech timing checks

The laptop browser recognized the two scripted questions and sent one text command per turn. A prerecorded camera feed verified that the avatar followed the viewer in both directions and stopped tracking when the camera was disabled. The browser also passed the local HTTPS pairing check. Safari on the physical iPad still needs a device test.

The recorded viewer test also confirmed that the head returned to its idle pose when the viewer left, reacquired the viewer on return, and stopped tracking when the camera was disabled. Chrome's native and WebAssembly recognizers each sent one final transcript. [Camera and transcript check](../runs/professor-action/voice-motion-stack/display-polish/camera-and-transcript.json).

In the isolated Uno Q service, **Stop reply** cleared the display control in 24–41 ms and rearmed the microphone in 0.77–1.17 s across two scripted trials. A separate scripted reply played to completion. A browser regression check also stopped the output with a later phrase reservation in flight.

On 12 scripted prompts, the browser's median decoding time was 1.59 s with Whisper and 0.67 s with Moonshine Tiny v2. Whisper had 3 word errors over 112 reference words. Moonshine had 11, including errors on the words “bow” and “encoder.” The display uses Whisper. [Sherpa ONNX Moonshine v2 example](https://github.com/k2-fsa/sherpa-onnx/blob/master/nodejs-addon-examples/test_asr_non_streaming_moonshine_v2.js)

The same Whisper model in the laptop's native runtime took a median 0.31 s across those prompts and reproduced all 12 browser transcripts. With native recognition, first audible speech in the isolated Uno Q setup arrived after 7.36 s for feedback control and 5.80 s for stereo disparity. The matched browser-worker runs took 8.50 s and 7.41 s. The native audio request stays on the laptop's loopback interface.

The first feedback-control reply in an isolated Uno Q service reached audible speech in 8.50 s after the question ended, down from 13.09 s with the same phrase settings. Sending plain synthesis jobs directly to the warmed voice worker removed about 4.9 s of first-use overhead from loading the face-analysis libraries in that process. Face timing still derives from the generated audio.

With that change in both profiles, splitting more long phrases shortened the longest silence in the stereo-camera reply from 4.33 to 2.93 s. In the feedback reply the longest silence increased from 2.32 to 2.73 s. The shorter phrases remain an experimental option. These single runs used scripted audio and the laptop simulator. The running Uno Q profile stayed active during the checks.

```powershell
python -m professor_action.cadence_board_compare --profiles threads early --out runs/display-timing-check
```

In a separate Uno Q test, assigning the tutor a lower CPU priority brought first audible speech from 6.97 to 6.64 s for feedback control and from 5.99 to 5.64 s for stereo disparity. Both pairs generated identical text and played the complete first audio clip. The longest between-clip silence fell from 2.84 to 2.40 s and from 3.30 to 2.64 s respectively. A two-thread decoding trial started later and produced different replies. These CPU settings were compared in private services with the laptop simulator.

```powershell
python -m professor_action.cadence_board_compare --profiles own-tutor voice-priority two-decode-threads --native-asr --out runs/display-cpu-check
```

The private preview profile lets the native display send a tentative text transcript while it waits for speech to finish. The Uno begins language generation and keeps the result private to that tentative turn. An identical final transcript and identifier release it to the normal speech and tool path. The browser discarded the first result during a scripted one-second pause, then committed one final command containing both clauses.

With the 200 ms native preview threshold and the same 1.20 s end-of-turn window, the Uno began computing 0.59 s early for feedback control and 0.37 s early for stereo disparity. First audible speech fell from 6.22 to 6.06 s and from 5.45 to 5.26 s in the paired tests. Both generated replies matched the corresponding controls. The longest voiced gaps fell from 2.57 to 2.20 s and from 2.55 to 2.23 s. These were isolated Uno runs with the laptop simulator's standing reference.

A separate comparison kept the active profile's locally generated native motion. Its private copies generated fresh reply audio and left the motion publisher disconnected. Giving the tutor lower CPU priority brought first speech from 9.60 to 9.01 s for feedback and from 6.65 to 6.96 s for stereo, while the longest voiced gap fell in both. Producing a larger first PCM block moved the feedback reply to 8.03 s and increased its longest gap from 0.78 to 2.89 s. [Matched timing traces](../runs/professor-action/voice-motion-stack/polish/legacy-cpu/comparison.json)

```powershell
python -m professor_action.cadence_board_compare --profiles voice-priority preview --native-asr --out runs/display-preview-check
```

With fresh ECHO-G motion active on a private Tufts GPU, the same preview moved feedback from 6.67 to 5.95 s and stereo from 5.54 to 5.85 s. The longest voiced gaps grew from 2.46 to 3.54 s and from 2.57 to 3.97 s. Both pairs produced identical reply text. Every reply drove learned co-speech in the laptop simulator, with a p95 tick interval of about 20.4 ms. Median motion preparation including the private relay took 0.82–0.87 s per chunk. The active settings remain selected after this comparison. [Timing and motion traces](../runs/professor-action/voice-motion-stack/display-polish/echo-preview-board/comparison.json)

```powershell
python -m professor_action.cadence_board_compare --profiles voice-priority preview --native-asr --echo-spool TUFTS_ECHO_SPOOL --echo-job JOB_ID --out runs/display-echo-preview-check
```

The experimental display voice profile runs the same Piper70 graphs on the laptop. The Uno Q sends each committed phrase and receives the clip clock as JSON. The paired display serves the WAV and matching facial timeline, and the motion bridge reads that same waveform. The Uno keeps text and timing records for these turns. The browser sends its microphone transcript as before.

In the first paired test with learned ECHO-G motion, moving synthesis off-board cut the longest voiced gap from 2.31 to 0.28 s for feedback and from 2.41 to 0.52 s for stereo. First speech moved from 6.17 to 5.48 s and from 5.34 to 4.16 s. That feedback run included first-use initialization of the laptop lip renderer. The updated profile warms both the voice model and lip renderer before accepting a question. [Timing and motion traces](../runs/professor-action/voice-motion-stack/display-polish/display-voice-board/comparison.json)

With both components warm, first audible speech took 4.58 s for feedback and 4.16 s for stereo. The longest voiced gaps were 0.25 and 0.56 s. The complete-sentence profile started at 7.40 and 6.22 s, respectively. It also returned one sentence for the feedback prompt's request for two. The split-phrase profile is the experimental timing choice. [Warm comparison and audio transcription](../runs/professor-action/voice-motion-stack/display-polish/display-voice-warm-board/comparison.json)

If laptop synthesis fails mid-reply, the Uno generates the affected clip and the remaining clips. The player selects the audio and face source for each clip separately. An injected failure left a stale second clip on the laptop. The browser played the Uno's replacement and all four clips received fresh learned motion. A healthy follow-up on the same service reached audible speech in 4.27 s. [Failover trace](../runs/professor-action/voice-motion-stack/display-polish/display-voice-failover/comparison.json)

```powershell
python -m professor_action.cadence_board_compare --profiles display-voice-preview display-voice-sentences --native-asr --echo-spool TUFTS_ECHO_SPOOL --echo-job JOB_ID --out runs/display-voice-check
```

The adaptive phrasing profile starts with the same short opening phrase. It waits for later sentence endings when the audio queue has time and can release shorter clauses when the queue runs low. With fresh ECHO-G motion in the simulator, estimated first audible speech arrived at 4.46 s for feedback control, 4.36 s for stereo disparity and 5.13 s for a five-sentence lesson. In the five-sentence comparison, the adaptive profile used eight clips and the fast control used eleven. The longest measured pause was 0.44 s versus 0.62 s. Waiting for sentence endings throughout had produced a 2.84 s pause on the same reply. Whisper checked the full 34.96 s of adaptive audio in two windows, recovered the final sentence and made one word error across 95 reference words. [Adaptive timing, readback and simulation](../runs/professor-action/voice-motion-stack/display-polish/display-voice-adaptive/comparison.json).

On clock-aware profiles, a late playback reservation starts the full clip on the browser's output clock. That clock also controls the face and the motion bridge. Chrome passed delayed-reservation tests for both complete recordings and streamed clips. [Browser playback checks](../runs/professor-action/voice-motion-stack/display-polish/display-voice-continuations/browser-clock.json).

For an existing staged bridge, pass `--display-voice checkpoints/professor-action/piper-070` to the bridge, set `INSTRUCTOR_DISPLAY_VOICE=1` on that Uno profile, and pass the bridge's loopback address to the display through `--voice-media`. The regular launcher uses the Uno's speech path.

A duration-only fine-tune used 720 approved Qwen examples and improved validation alignment error from 0.431 to 0.389 log frames. On 20 separate lines it reduced technical-term recognition from 7 of 13 to 3 of 13. The existing professor voice remains selected.

The next voice trial calibrated quiet punctuation gaps from 158 pauses in 143 approved Qwen clips. It reduced the median paired gap error from 230 to 191 ms in one held-out set and from 150 to 60 ms in the other. Across 44 held-out lines, the calibration retained the same technical-term count and slightly increased the word-error rate. It remains in the private evaluation.

A constrained fit on 456 screened Qwen clips updated 37,056 parameters in the acoustic mean projection. The original vocoder hash and all 44 paired WAV lengths matched. On those held-out lines the mean word-error rate rose from 15.8% to 17.6%, and technical recall went from 15 to 14 of 30. The deployed voice continues to use the previous checkpoint.

An independent Whisper pass counted 45 word errors in 616 reference words with the stock voice and 52 with the constrained fit. In the separate pause-calibration pairs, it counted 57 and 54 respectively. A 120-update recognition-supervised fit selected on 24 development lines scored 50 word errors and 25 of 30 technical terms for both voices across 52 held-out lines. All paired WAV lengths matched. The speaker scores favored the deployed voice.

## Full Pocket voice trial

The display bridge can use the full October 2026 Pocket model in its standalone CPU runtime. The local bundle contains the pinned weights, tokenizer, runtime and reference state. The bridge checks their hashes and the approved recording before generating audio. It runs the model with INT8 quantization. The browser and ECHO-G read the same generated WAV, with the mouth and speech activity rebuilt from that waveform. [Pocket release](https://github.com/kyutai-labs/pocket-tts/releases/tag/v4.0.1)

Across 24 held-out lines, Whisper counted 31 of 306 word errors with Piper70, 40 with the distilled Pocket 7M, 11 with Qwen, 6 with the full Pocket model and 7 with the quantized full model. The standalone INT8 version scored 6 of 310 on a separate set of 20 lines, compared with 26 for Piper70 and 6 for Qwen. It recovered 13 of 14 technical terms and all five numbers. Its median voice embedding similarity to the separate real excerpt was 0.940, compared with 0.935 for Piper70. Its pitch differed from the matched Qwen recording by 1.84 semitones in the median, compared with 1.19 for Piper70. [Private model comparison](../runs/professor-action/voice-motion-stack/display-polish/display-voice-pocket/voice-models.json)

On the laptop, the standalone voice generated two opening phrases in 0.36–0.44 s and produced 7.56 s of speech in 1.22 s. In a staged reply with an injected failure, the first 24 kHz Pocket clip played from the display and the Uno supplied the remaining 22.05 kHz clips. All six clips received learned movement in the simulator and the complete reply had zero Whisper word edits. The switch added a 3.42 s pause. [Laptop runtime check](../runs/professor-action/voice-motion-stack/display-polish/display-voice-pocket/laptop-voice.json) · [Mixed-rate failover](../runs/professor-action/voice-motion-stack/display-polish/display-voice-pocket/failover/comparison.json)

The display trims quiet Pocket padding before preparing the mouth and motion reference. On scripted inputs with the actual Uno Q and learned ECHO-G in the laptop simulator, first audible speech took 4.77 s for feedback, 4.66 s for stereo and 5.32 s for the five-sentence answer. The longest pauses were 0.51, 0.71 and 0.55 s. Before trimming, they were 1.01, 1.26 and 1.18 s on the same reply texts. The long reply played 33.46 s of audio, Whisper recovered the final clause, and all eight clips received learned motion. The faster profile is staged for tests. [Verified Pocket replies](../runs/professor-action/voice-motion-stack/display-polish/display-voice-pocket-rms/verified-replies.json)

An eight-line development pilot tried a clean Qwen training example and a combined real and Qwen prompt. The Qwen-only prompt improved the pitch match and produced five word edits out of 102, compared with three for the original reference. The combined prompt scored two word edits and lower speaker similarity to the separate real excerpt. The display bundle uses the original recording. [Reference comparison](../runs/professor-action/voice-motion-stack/display-polish/display-voice-pocket/reference-pilot.json)

A learned reference state updated 69,632 values using 64 approved Qwen recordings with the Pocket network and codec frozen. In the 20-line holdout, both states scored six Whisper word edits over 310 words, 13 of 14 technical terms and all five numbers. Median speaker similarity to the real excerpt improved from 0.940 to 0.955. Median pitch error relative to the matched Qwen audio fell from 1.84 to 1.61 semitones, and pitch-range error rose from 1.59 to 2.56. The adapted voice is an optional display bundle at `checkpoints/professor-action/pocket-full-adapted`. It adds a 3.4 MB state and shares the runtime and weights with the original. [Held-out comparison](../runs/professor-action/voice-motion-stack/display-polish/display-voice-pocket/learned-reference.json) and [laptop runtime checks](../runs/professor-action/voice-motion-stack/display-polish/display-voice-pocket/learned-reference-laptop.json).

Display-hosted clips request a minimum playback lead of 40 ms. Chrome passed two late-reservation cases, eight audio-clock probes and an interrupted reply. The display also kept both clauses of a question with a one-second pause and sent one final text command. In matched Uno Q and ECHO-G tests, adaptive phrasing reached estimated first audible output at 4.75, 4.54 and 5.40 s, with maximum voiced pauses of 0.48, 0.75 and 0.61 s. Releasing the opening one token sooner saved 0.11 and 0.06 s on the first two prompts and lengthened the longest pause on all three. The staged profile uses adaptive phrasing. [Matched board and browser checks](../runs/professor-action/voice-motion-stack/display-polish/display-voice-fast-opening/verified-comparison.json).

For an isolated board comparison with an existing ECHO-G worker, supply the Pocket bundle to the normal cadence harness.

```powershell
python -m professor_action.cadence_board_compare --profiles display-voice-adaptive --cases feedback stereo long --native-asr --display-bundle checkpoints/professor-action/pocket-full --echo-spool TUFTS_ECHO_SPOOL --echo-job JOB_ID --out runs/pocket-display-check
```

On ten split replies, prolonging the previous phrase's audio state in Pocket's Python runtime reduced the median pitch jump at the splice from 6.53 to 5.49 semitones. Median render time was 1.51 s per phrase, compared with 0.39 s in the standalone runtime. Both Python settings had six Whisper word edits after joining the audio. In the standalone runtime, disabling automatic terminal punctuation kept the total joined word edits at seven and increased errors when transcribing clips individually from seven to ten. The display uses the standalone model's default punctuation. [Matched phrase trial](../runs/professor-action/voice-motion-stack/display-polish/display-voice-pocket/phrase-continuity.json)

Two larger Pocket reference fine-tunes used 160 approved Qwen lines and the frozen voice network. One also used measured pitch variation from the Qwen WAVs. On a newly held-out set of 32 lines, the latent-only fine-tune made five Whisper word edits in 338 words. The original and pitch-aware voice both made seven. The original matched the Qwen pitch range more closely and had a smaller median pitch jump across ten phrase joins than either new fine-tune. The tested display profile uses the original reference state. [Voice training and holdout](../runs/professor-action/voice-motion-stack/display-polish/display-voice-pocket/pitch-distillation-v1.json)

## Native motion with laptop synthesis

This staged profile uses the Uno Q's installed language and action-token models. The laptop renders each ordinary reply phrase, builds the lip timeline, and sends numeric motion conditioning and the clip clock to the native policy. The player fetches the matching waveform and lip data from the laptop. Motion state carries across phrases. The board handles device commands and speech that requires a deliberate gesture cue. A failed display synthesis switches the remaining phrases to the Uno's voice.

In the three paired Uno Q turns, the replies used identical text. The median estimated time to first speech was 7.38 s with Uno synthesis and 6.08 s with laptop synthesis. The five-sentence answer started in 6.29 s with the laptop voice and its longest voiced pause was 0.58 s, compared with 7.38 s and 4.15 s with Uno synthesis. The installed motion model also produced all 484 reference frames and 96 settling frames identically from a waveform and its compact motion features when the seed was fixed. [Verified timing and native motion](../runs/professor-action/voice-motion-stack/display-polish/native-display-async/verified-comparison.json)

An injected failure played one laptop clip and three Uno clips. Every word was recovered by the readback, and the longest voiced pause was 2.38 s. The next reply used laptop speech again. The browser stopped that reply and returned to listening in 1.03 s. [Fallback and interruption](../runs/professor-action/voice-motion-stack/display-polish/native-display-async/verified-comparison.json)

With tutor preview enabled, the display sends a tentative transcript during the final pause. The Uno starts the native tutor and releases the reply once the browser commits the matching transcript. It also checks that the request has the same conversation context and instructions. A scripted one-second pause discarded the first draft, reacquired the resumed sentence, and sent one final command before playback.

Median time to first audible speech fell from 6.04 to 5.24 s across three replies with matched text. The browser's responsive setting further brought the median to 4.97 s in those replies. The longest stereo pause increased from 0.92 to 1.46 s in that setting, and the five-sentence reply took 5.73 s to start. [Native draft and playback checks](../runs/professor-action/voice-motion-stack/display-polish/native-tutor-preview/verified-preview.json)

A wider responsive-playback test used ten new digital questions. Seven transcripts matched exactly, with median first speech of 5.21 s and a longest voiced pause of 2.38 s among those seven. Each of those replies reached the requested sentence count. The encoder and motor replies omitted important physical explanations. The camera test during the line-following lesson acquired the viewer, eased to idle after losing them, and acquired them again. [Ten fresh questions](../runs/professor-action/voice-motion-stack/display-polish/native-preview-ten/verified-ten.json)

The native and WebAssembly Whisper configurations use segment timestamps. On 25 scripted clips, native recognition made 11 word edits in 301 words in both configurations. The new mode removed an extra copy of a short question on its captured audio and preserved both copies when the fixture deliberately repeated the question. The Uno Q retest preserved the one-second pause and accepted the repaired gyroscope transcript. Two interruptions released playback and the subsequent reply used a fresh draft. [Recognition and interruption checks](../runs/professor-action/voice-motion-stack/display-polish/native-preview-ten/segment-recheck/verified-segment-and-stop.json)

The 1.2B tutor uses two prewarmed lesson prefixes for wheel slip and camera line following. The Uno generates each reply from the original transcript and a short set of reference facts. The longer camera answer now explains how to find the line's center, measure its offset and steer from that error. [WPILib encoder guide](https://docs.wpilib.org/en/2020/docs/software/sensors/encoders-software.html) · [OpenCV contour features](https://docs.opencv.org/4.2.0/dd/d49/tutorial_py_contour_features.html)

Four scripted browser turns passed on the isolated Uno Q service with display synthesis and the installed motion model. The wheel-slip answer started in 5.28 s, down from 5.54 s, and its longest voiced pause fell from 2.38 to 1.06 s. The expanded five-sentence camera answer started in 5.53 s, up from 5.09 s, with a longest pause of 1.21 s. A second camera question used different wording and correctly explained how the rover steers around a bend. The median was 5.48 s across the four turns. The camera fixture acquired, lost and reacquired the viewer during the longer reply. [Spoken tests](../runs/professor-action/voice-motion-stack/display-polish/native-tutor-verified/comparison.json)

The broad prompt and several motor notes still produced factual errors in raw Uno Q tests. The selected prompts cover the two validated topics. The installed 350M model also failed llama.cpp's vocabulary check as a speculative draft for the 1.2B model. The server decoded all five comparison replies in its ordinary mode. [Prompt trials](../runs/professor-action/voice-motion-stack/display-polish/native-tutor-topic/variants.json) · [Draft compatibility log](../runs/professor-action/voice-motion-stack/display-polish/native-tutor-draft/verified-draft.log)

An n-gram decoder on the same five questions preserved the replies and left the median first text phrase at 2.48 s. The median last phrase reached the voice pipeline at 6.77 s, up from 5.88 s. Normal decoding remains selected. [Identical-text timing trial](../runs/professor-action/voice-motion-stack/display-polish/native-tutor-ngram/variants.json)

A playback trial joined later clauses when at least two seconds of audio were already available. With the same Pocket voice and identical tutor text, the long camera reply used seven clips instead of ten and its longest pause fell from 1.21 to 1.14 s. Across the three questions, readback edits rose from one to six in 194 words. The next camera reply also had a longer pause. The staged tutor uses the earlier phrase boundaries. [Matched speech trial](../runs/professor-action/voice-motion-stack/display-polish/native-tutor-adaptive/comparison.json)

Run the paired profiles in temporary services with the normal browser playback settings. The comparison uses scripted digital speech and the board's installed action-token policy. It runs without a Tufts worker.

```powershell
python -m professor_action.cadence_board_compare --profiles native-uno native-display --cases feedback stereo long --native-asr --display-bundle checkpoints/professor-action/pocket-full --out runs/native-display-check
```

## Voice brightness and motion word encoding

A three-decibel shelf in the upper frequencies brought the full Pocket INT8 voice closer to the approved Qwen examples. On 60 unseen lines, median spectral error fell from 3.11 to 2.21 dB. Whisper counted 27 word edits in 694 words, compared with 28 before filtering. Matching technical terms and numbers stayed level. Median speaker similarity to the separate real excerpt changed from 0.939 to 0.937. The filter preserves the exact sample count and closely matches RMS level. The measured render had no peak limiting. Mouth shapes and motion features use the filtered waveform. [Private voice results](../runs/professor-action/voice-motion-stack/display-polish/display-voice-pocket/voice-color-and-acoustic-tuning.json)

A separate 57,344-parameter acoustic adapter trained on 192 accepted Qwen utterances and used 32 for development. It moved median pitch closer to the teacher while increasing pitch-range error and word readback errors on the separate 60-line test. The staged filtered bundle shares Pocket's original weights, runtime and reference state. Its filter and descriptors add about 3 KB of local storage.

The installed word encoder produced identical vectors on the laptop and Uno Q for six phrases. Median encode time was 23 ms on the laptop and 578 ms on the board. In the staged profile the laptop computes those vectors while synthesizing the committed reply. The board verifies the encoder identity and vector shape, then uses its normal learned token policy. If the display omits its vectors or they fail validation, the board encodes the same words locally. A scripted provider outage still produced display-hosted speech and all learned references. [Encoder bench](../runs/professor-action/voice-motion-stack/display-polish/native-speech-motion-interpolation/semantic-encode.json) · [Browser runs](../runs/professor-action/voice-motion-stack/display-polish/native-display-motion-words/comparison.json)

Across three matched replies, moving word encoding to the laptop changed median first speech from 5.41 to 5.35 s. The longest pause in the five-sentence camera reply fell from 1.14 to 0.81 s. The encoder reply started slightly later and its longest pause fell from 0.65 to 0.42 s. The stereo reply began in 4.91 s. An earlier encoder fixture lost words at its opening. The matched control used the same digital recording with a longer lead-in for browser setup. Time to first speech is measured from the end of the question. [Matched timings](../runs/professor-action/voice-motion-stack/display-polish/native-display-motion-words/verified-motion-words.json)

A separate interpolation change reduced motion preparation from 0.92 to 0.89 s for the first fixture and from 1.42 to 1.34 s for the second. The board produced identical references for both phrases and the listening transition across ten seeds. [Motion reference comparison](../runs/professor-action/voice-motion-stack/display-polish/native-speech-motion-interpolation/board.json)

Run the two staged profiles with the filtered bundle and scripted audio. The isolated profiles keep their local motion publisher disconnected.

```powershell
python -m professor_action.cadence_board_compare --profiles native-display-preview native-display-words --native-asr --display-bundle checkpoints/professor-action/pocket-full-filtered --out runs/native-motion-words-check
```

## Earlier audio preparation

Append `?playback=prepared` to the display URL to start fetching audio and mouth animation while the board generates matching motion. The display still waits for the motion segment before starting the shared playback clock.

On the isolated Uno Q service, nine of ten paired digital questions matched the expected transcript. Both profiles dropped the article in the tenth question. The nine matched replies used identical tutor text. The median estimated first audible word moved from 5.51 to 5.40 s and the longest voiced pause from 2.75 to 2.56 s. The browser began loading all 41 clips before their motion segments were ready. A 23.61-second camera explanation played with a maximum voiced gap of 0.39 s and the face reacquired its camera target after losing it. The largest pause came from a delayed second phrase in the motor answer. [Playback comparison](../runs/professor-action/voice-motion-stack/display-polish/conversation-ten-v2/verified-playback.json)

Two tutor adapters shortened the spoken opening in a separate 14-prompt language test. Both still made factual errors about motor startup and sensor readings. The staged playback profile uses the installed tutor. [Tutor outputs](../runs/professor-action/voice-motion-stack/display-polish/conversation-ten-v2/tutor-style-training.json)

## Display-side instruction encoding

The follow-up `native-display-instruction` profile moves MiniLM encoding of the recognized instruction to the private display bridge. Both profiles still send text from the recognizer to the Uno's command endpoint. The board verifies the encoder identity, prompt and vector shape. The existing local encoder takes over if the bridge fails to return valid vectors.

Across three matched replies with prepared playback, median instruction encoding moved from 614 to 72 ms and median estimated first speech from 5.57 to 5.32 s. The longest voiced gap in the longer reply grew from 0.35 to 0.38 s. A missing-vector test used the Uno encoder and still produced display speech and 614 motion frames. [Instruction encoding comparison](../runs/professor-action/voice-motion-stack/display-polish/conversation-ten-v2/instruction-encoding-v2/verified-instruction.json)

```powershell
python -m professor_action.cadence_board_compare --profiles native-display-words native-display-instruction --cases feedback stereo long --native-asr --playback prepared --display-bundle checkpoints/professor-action/pocket-full-filtered --out runs/native-display-instruction-check
```

## Display-side conversational motion

The `native-display-tokens` profile runs the existing co-speech policy on a private display bridge. Each phrase uses validated features and continues from the preceding phrase's token history, motion clock and sampling state. The Uno keeps the completed state and can finish the reply locally after an incomplete or lost bridge response. The hosted path handles ordinary body language. Deliberate movements use the project's action path.

On ten uncached questions on the Uno Q, median estimated first speech was 4.93 s. Nine transcripts matched exactly. The other lost an article and still played a reply. On the three earlier matching questions, changing the host of the motion model moved the median from 5.32 to 4.94 s with the same tutor text. The 23.68-second reply had a longest voiced pause of 0.35 s. In a forced interruption after the first phrase, all four phrases played and the Uno supplied the remaining references. [Board test](../runs/professor-action/voice-motion-stack/display-polish/decoder-polish/motion-offload/verified-motion-offload.json)

The two hosts produced bit-identical references at four tested lengths with the same model, features and seed. Point the display worker at the same bundle installed under the Uno's `assets/edge-motion/tokens-native`, including any listening history used by that bundle. [CPU comparison](../runs/professor-action/voice-motion-stack/display-polish/decoder-polish/token-kernel-parity.json)

```powershell
python -m professor_action.cadence_board_compare --profiles native-display-instruction native-display-tokens --native-asr --playback prepared --display-bundle checkpoints/professor-action/pocket-full-filtered --motion-token-bundle $matchingMotionBundle --out runs/native-display-tokens-check
```

## Voice fine-tuning with generated speech history

This Pocket fine-tune used 640 approved Qwen recordings and 56 development recordings. Rank-8 updates covered the attention and feed-forward output projections in the final two transformer blocks, for 114,688 trained values. Some preceding audio frames came from the frozen Pocket model during training. The codec and one-step sampler stayed frozen. Whole topics and matching clauses from the new conversation set were kept out of training. [Training code](../archive/professor_action/tune_pocket_acoustic.py) · [Scheduled sampling paper](https://papers.nips.cc/paper_files/paper/2015/hash/e995f98d56967d946471af29d7bf99f1-Abstract.html)

A 20-line development comparison selected the half-strength weight blend. On 60 separate lines in the actual Pocket INT8 runtime, the old and blended voices scored 27 and 25 spoken-word edits, respectively, over 694 words. Recognition of technical terms rose from 21 to 23 of 24. Median pitch error relative to the teacher fell from 1.14 to 0.78 semitones. Median speaker cosine against the real held-out excerpt moved from 0.937 to 0.939. The blend had higher spectral error against Qwen. [Held-out readback](../runs/professor-action/voice-motion-stack/display-polish/voice-history-v2/blend-heldout.json) · [Speaker comparison](../runs/professor-action/voice-motion-stack/display-polish/voice-history-v2/blend-speaker.json)

On twelve new replies split into 35 fragments, the blend reduced the median duration error relative to Qwen from 8.6% to 6.7%. The final three words matched on 34 fragments, compared with 33 before blending. Whisper produced six spoken-word edits and four sound annotations, compared with seven and two for the earlier voice. The full-strength model produced six spoken-word edits and ten sound annotations on these replies. [Private clip comparison](../runs/professor-action/voice-motion-stack/display-polish/voice-history-v2/matched-voice-comparison.wav)

The shared waveform, face timing, and learned motion cues passed on the laptop with the selected bundle at `checkpoints/professor-action/pocket-full-half-history`. Its model and voice state are separate files. The tokenizer, runtime, and output filter share the previous local files. [Laptop runtime proof](../runs/professor-action/voice-motion-stack/display-polish/voice-history-v2/laptop-runtime.json)

Five matched scripted turns on the isolated Uno Q used the same tutor replies. Median estimated first speech was 5.03 s with the blend and 4.94 s with the earlier voice. The blend played a 24.23-second explanation with a longest voiced pause of 0.37 s and kept camera tracking and the learned motion references active. The motor reply still paused for 1.94 s. The blend is a verified staged option. The live instructor uses the earlier filtered Pocket profile. [Board playback test](../runs/professor-action/voice-motion-stack/display-polish/voice-history-v2/uno-half/verified-voice-playback.json)

The private Tufts phrase dataset contains 200 exact-readback crops from 153 approved Qwen recordings. It includes 103 clips under two seconds and 61 that end inside a sentence. The audit preserves the parent recording and cut times for each clip. [Phrase preparation](../archive/professor_action/prepare_voice_fragments.py) · [Dataset summary](../runs/professor-action/voice-motion-stack/display-polish/voice-history-v2/aligned-phrases.json)

## Short-phrase voice training

The follow-up adapted the half-strength Pocket voice with 360 full recordings and 132 short Qwen clips. The short development and test splits use distinct parent recordings and exclude recordings used to develop the earlier voice. The 24 test phrases came from 20 parent recordings. [Training report](../runs/professor-action/voice-motion-stack/display-polish/voice-phrases-v3/training.json) · [Recording split](../runs/professor-action/voice-motion-stack/display-polish/voice-phrases-v3/split.json)

The new voice reduced the median duration error on twelve new conversations from 12.0% to 6.8%. Median pitch jumps at joins inside sentences fell from 7.68 to 6.96 semitones. The fixed 60-line test returned 31 spoken-word edits versus 25 for the half-strength voice. The 24 short test phrases returned three versus two. The half-strength voice remains the staged option. The experiment's weights and rendered training audio are private on Tufts. [Held-out evaluation](../runs/professor-action/voice-motion-stack/display-polish/voice-phrases-v3/heldout-evaluation.json)

## Earlier voice experiments

| Choice | Benefit and constraint |
| --- | --- |
| Train a small voice for the Uno Q | On the same eight-word sentence, stock Piper Amy low produced 2.77 s in 1.26 s of synthesis. Lessac medium produced 2.45 s in 1.38 s. Those measurements exclude recognition, text generation, face and motion preparation, and model loading. Fine-tune a compatible voice checkpoint using additional clean, transcribed, consented recordings. [Piper training guide](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md) |
| Host open weights on a separate GPU | MiniCPM-o 4.5 offers simultaneous listening and speaking and can use a voice reference. Its published full-duplex setups require more compute than this board. The Uno can still host the face and motion generator. [OpenBMB duplex model](https://openbmb.github.io/MiniCPM-o-Demo/site/en/model.html) |
| Use a hosted speech model | OpenAI Realtime supports WebRTC audio, turn detection, interruption and tools. It uses a paid API and sends audio to the provider. Recorded custom voices require a supported account and the provider’s consent recording. [Realtime conversations](https://developers.openai.com/api/docs/guides/realtime-conversations) · [Custom voices](https://developers.openai.com/api/docs/guides/custom-voices) |

In a cold browser test, the laptop’s virtual microphone sent the stereo-camera question to the Uno Q. Whisper transcribed the entire question correctly, the animated face played the answer, and the microphone returned to listening. Playback started about 22 s after upload for the cached professor recording and about 31 s after upload for a freshly synthesized Piper reply. These were two single runs. Windows enumerated the physical Realtek microphone array. Its acoustic performance needs a human speaking into it.

The professor voice uses a 5.55 s reference. The cold browser tests above used the earlier board-side recognition path.

## Streaming body motion and silence

The Uno Q runs the language model, reference-conditioned Pocket TTS, facial articulation and co-speech policy. The laptop can run the G1 controller and MuJoCo from the board's 50 Hz references. The current language checkpoint is LiquidAI's 1.2B QAD Q4_0 build. The general tutor uses four CPU threads and starts speech generation at a stable phrase boundary. [LiquidAI model files](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/tree/main)

The co-speech policy consumes four 80 ms feature frames and remembers the preceding eight. A 20 ms acoustic margin lets it start on about 340 ms of incoming PCM. The text features come from the current committed phrase. The model can also accept audio alone. The tablet schedules completed speech phrases while the Uno continues generating later phrases. At the end of a reply, the board publishes another 96 learned SONIC references over 1.92 seconds. The next generated reply can resume from the last confirmed motion state. A separate input identifies the end of a reply. During quiet, a compact copy of the pretrained SONIC reference encoder encodes the model’s predicted waist and arm posture for standing. It accepts a new posture every 80 ms.

Training used 152,507 feature frames across 171 BEAT2 clips, split by clip into 161 for training and 10 for validation. Sampling emphasized actual speech endings, sustained quiet and speech resumption. The quiet labels use both the aligned words and the measured audio energy. Both the continuation during quiet and the variation during speech learn from the recorded motion. The dataset contained 1,211 qualifying speech-to-quiet transitions in training and 86 in validation, including 93 and 4 recording endings respectively. The final 1,151,372-parameter diffusion model distinguishes temporary pauses from recording endings. The cluster run trained for 8,000 updates. [BEAT2 dataset](https://huggingface.co/datasets/haiyangliu0/BEAT2)

To reproduce the motion model, use the existing prepared `data/cospeech.npz`, run `python -m training.train_block_motion --output checkpoints/block-motion.pt`, and export with `python -m head_display.export_blocks checkpoints/block-motion.pt runs/uno-face/build/edge-motion` before packaging. `cluster/stream-motion.sbatch` requests one GPU for training. The ONNX policy draws on the same G1 motion targets as the original co-speech model.

To capture a turn on the laptop, start the subscriber before asking the question:

```powershell
python -m head_display.live_simulation --endpoint tcp://10.243.94.25:5556 --output runs/duet/new-turn/live.npz
```

A completed board turn contains `face.json`, `voice.json`, `voice.wav` and `sonic-tokens.npy`. Copy them into a local directory and run `python -m head_display.record_simulation runs/duet/new-turn --output runs/duet/new-turn.mp4`. The recorder uses the deployed portrait renderer and the SONIC decoder inside a MuJoCo feedback loop. For `--conversation`, place `live.npz`, `microphone.wav` and `presentation.json` alongside the board files. The last two contain the captured laptop test microphone and its browser scheduling timestamps. The recorder checks that the live reference sequence matches the archived turn.

The deployed build answered the same recorded echo question in 16.44 s from speech end to first audible word, compared with 35.37 s before optimization and 19.07 s before block motion. A separate question about heat transfer took 16.70 s. Both runs generated new speech. The echo turn delivered all 778 motion frames and the heat-transfer turn delivered all 622. These are individual local microphone-path tests. The final player still waits for a speakable unit of text and its matching audio before starting playback.

In six paired local G1 rollouts across three utterances and two noise seeds, the wrists slowed after speech in all six. Pelvis displacement during the 1.92 s of quiet was 0.6–4.4 cm. Before adding the quiet reference encoder, one live take drifted 70 cm. The corrected references encode each newly predicted waist and arm posture with stationary feet. The physical G1 and mounted iPad have not been tested together.

## Continuous speech on the four-core board

The deployed voice is Kyutai Pocket TTS, the English 6.9M REFL model. The Uno encodes the private professor reference once and reuses its voice state. The laptop captures the question and renders the result. Whisper, the language models, speech synthesis, learned mouth shapes, and learned body motion all run on the Uno. One resident speech process and a separate motion worker let the next audio segment, facial articulation, and body diffusion run concurrently. Both players use the same audio clock. The microphone reopens after the last acknowledgement. [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts)

The initial buffer adapts to measured preparation time and the amount of speech left. The display can start early when it has enough prepared audio to cover the remaining work. The default player prefetches prepared phrases and schedules them on the same audio clock. Use `/talk?playback=continuous` to always wait for the complete WAV or `/talk?playback=early` to hear the earliest possible phrase. A repeated lesson can replay its verified audio, face and learned motion. An explicit motion request always goes through the action generator. The laptop launcher reconnects its local tunnel after a network interruption. End-of-turn detection allows a 1.2-second pause so a spoken length request can follow the question. Requests for one to twelve sentences set the maximum number of complete spoken sentences.

The opt-in `/talk?playback=responsive` can shorten the startup hold by up to 0.5 seconds when the first full phrase and its movement references are ready. If the board is still preparing later phrases, it may produce a longer gap during playback.

| Professor speech model | Two on-board synthesis times divided by generated speech time | Transcription errors across 32 words | Held-out speaker cosine on the two clips |
|---|---:|---:|---|
| Pocket 1.9M | 0.24, 0.25 | 3 | 0.938, 0.969 |
| Pocket 6.9M | 0.57, 0.56 | 0 | 0.951, 0.945 |
| Pocket 18.2M | 0.93, 0.93 | 1 | 0.948, 0.971 |

Each row used the same two previously unseen English passages, the same 5.55 seconds of consented reference speech, and two CPU threads. WavLM compared each generated clip against a disjoint 7.72-second excerpt from the same interview. The real reference scored 0.967. These are two-utterance tests. No listener panel rated the voice. The ratios cover warm synthesis. Listening delay also includes turn detection, transcription, language generation, animation, transport and the playback buffer.

The scratch course models still interpret robotics prompts. General questions use a local 1.2B-parameter Liquid model and exact previously generated lessons can be reused. `head_display/lessons.json` holds reviewed explanations with sources. The introductory quantum mechanics question uses a reviewed explanation because the original course classifier routed it to debugging, and the general model also made a which-path error in a trial. Other topics and follow-up questions can still use fresh generation. [Quantum behavior, Feynman Lectures vol. III](https://www.feynmanlectures.caltech.edu/III_01.html)

On this Uno, llama-bench with two threads measured 7.53 generated tokens/s for the 350M Liquid model and 2.56 for the 1.2B model over 16 generated tokens. The faster model contradicted itself on wavelength-dependent scattering and described rock as a barrier to sound in a second test. The larger model remains the default general tutor. To compare them with your own questions, use [/talk?tutor=fast](http://127.0.0.1:8089/talk?tutor=fast) for the 350M model with the same professor voice. The throughput figures are short synthetic benchmarks. [Liquid 350M model](https://huggingface.co/LiquidAI/LFM2-350M) · [Liquid 1.2B model](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF)

In a Chrome virtual-microphone run on the actual Uno, “Hey, can you explain quantum mechanics?” played a 30.28-second reviewed lesson. With the voice already cached and the motion generated afresh, the first audible sample above the test threshold arrived 5.12 seconds after the upload. On a complete performance replay it arrived after 2.70 seconds. Both runs received all 1,514 consecutive SONIC reference frames. The browser scheduled zero added silence between clips. On the stereo-camera question the same 9.68-second Qwen recording started after 7.90 seconds, compared with about 22 seconds in the earlier laptop-microphone run.

A repeatable input fixture placed a one-second pause between “How does a shadow form?” and “Please answer in three sentences.” The final microphone implementation transcribed both clauses. On this new prompt the 1.2B tutor started after 42.2 seconds and played 13.72 seconds of speech. The 350M comparison started after 41.9 seconds and played 26.20 seconds. Both delivered three complete sentences with uninterrupted audio. The answers had different word counts. Model decoding, the length of generated text, animation preparation and buffering all contributed to the wait.

In a further uncached, typed test, the 350M model generated a four-sentence reply about a swing. Playback began after 33.68 seconds. The last voice segment finished at 52.32 seconds and the last animation at 55.86 seconds. All eight segments played over 34.32 seconds with zero scheduling gaps. Its explanation incorrectly said that a descending swing slows down. This is a timing demonstration and a concrete reason for keeping the faster tutor opt-in. An independent recognizer also recovered the last sentence of the longer quantum lesson, with several merged or misrecognized words elsewhere in the recording.

The earlier co-speech sampler used 16 diffusion steps. Over three utterances and two identical noise seeds per utterance, the 16-step and 32-step outputs differed by 0.11 FSQ levels on average on a workstation. This is a numerical comparison of the references. The G1 was offline during these tests.

### Reproducing the professor voice

Use an approved Hugging Face account for Kyutai’s reference-conditioned weights. The instructor archive excludes the gated checkpoints and the private reference. Run the following on the signed-in workstation from the repository root. The model archive contains the pinned checkpoint, its tokenizer and the board configuration. [Pocket TTS weights](https://huggingface.co/kyutai/pocket-tts)

```text
python -m head_display.install_pocket --sizes 7 --out assets/voice/private/pocket-cache
```

Copy the generated `pocket-models.tar` to the Uno’s `~/sonic-instructor` directory. Install the instructor bundle with `setup.sh`, then run these commands there after placing the consented WAV and its profile in the private directory.

```sh
tar -xf pocket-models.tar
.venv/bin/python -m head_display.pocket --size 7
systemctl --user restart sonic-instructor
```

### A joint model to train

Start with a small speech model that already produces intelligible audio. Condition a causal student network on its acoustic features, the current text context and a learned embedding of any explicit motion command. For each 80 ms of speech, train parallel output heads for the next four 50 Hz SONIC reference vectors and two frames of avatar mouth weights at 25 Hz. Let the existing audio decoder turn speech latents into waveform samples. Generate an explicit action’s remaining trajectory after a short spoken response when its duration exceeds the utterance.

Align speech, transcript, face and whole-body motion from BEAT2. Retarget the motion to the G1 and encode it with the same SONIC encoder used by the deployment. Include silent moves, speaking while moving, pauses and hand asymmetry. Use the existing diffusion and facial models to label additional consented training utterances. Apply each loss only on examples that have that modality. Hold out entire speakers and recording sessions. Distill the motion latents first with the speech backbone frozen, then fine-tune a small adapter jointly if held-out speech intelligibility is preserved. Model output for robot control is a synchronized reference. SONIC inference and motor control stay on the Jetson. [BEAT2 and EMAGE](https://pantomatrix.github.io/EMAGE/) · [NVIDIA SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl)

Compare the student with the working system on first audible word, maximum silent gap, sustained real-time factor, word accuracy, held-out speaker similarity, lip timing and whole-body tracking in simulation. Check throughput with all heads active on the Uno. A shared model can save redundant feature encoding, but its autoregressive decoder and waveform generation still have to keep pace with playback.

## Running on Codrin's board

The board identifies itself as `Arduino UnoQ`, hostname `Codrin`, architecture `aarch64`. It is the 4 GB variant. Linux reported 3,755,160 KiB total and 3,088,452 KiB available when first checked. SONIC Virtual Instructor is the default App Lab application. Its sketch owns the LED matrix. The other App Lab projects can stay installed.

The current presentation uses `sonic-instructor-tutor.service` on the Uno Q. The `arduino` user's systemd manager starts it at power-on with lingering enabled. The unit runs the LFM model on `127.0.0.1:18487`. The laptop forwards that port through SSH and runs the coordinator, voice and simulation. Leaving the presentation closes its tunnel. The model stays available on the Uno Q.

The current board MQTT unit is `sonic-instructor-mqtt.service`. It subscribes to `ME193/q/codrin/cmd` and `ME193/q/codrin/status`, forwards connected requests to the laptop coordinator, and delivers verified matrix text through the default Arduino app. With the laptop offline it handles status and matrix requests using the boot-managed tutor. Its tools endpoint listens on loopback port 18490. The iPhone renders the professor face locally. The board face gateway and the earlier standalone instructor unit are disabled. The following interaction table describes the earlier standalone profile.

| Interaction | How to use it |
| --- | --- |
| Face | Open the board address from the same network. After one tap the display shows only the face. The audio playback clock drives nine deformable parts of the native Blender face, including the jaw, lip corners, chin and teeth. |
| Microphone | Hold the face, speak into the microphone connected to the Uno Q, then release. The board records up to 15 seconds. Set `INSTRUCTOR_MIC` in `~/sonic-instructor/settings.env` to the ALSA input. The deployed selection is the board's first capture interface. A live acoustic microphone test requires a connected transducer. |
| MQTT command | Publish UTF-8 text on `ME193/q/codrin/cmd` at `ws://test.mosquitto.org:8080/mqtt`. Try `Type "Hi" on the LED matrix and then send back on MQTT on topic codrin message "I am done"`. The acknowledgement follows the microcontroller's reply. |
| MQTT status | Send `/status` on the command topic, or `?` on `ME193/q/codrin/status`. Subscribe to `ME193/q/codrin/status` for the answer. |
| Spoken lesson | Ask `How do stereo cameras estimate the distance to my hand?` over MQTT. An activated tablet plays the reply. The Uno Q generates whole-body references from the spoken words and acoustic features. |
| Direct movement | Ask for a bow. The edge language model writes a motion description. A separate trained diffusion model generates the 64-dimensional action sequence. A disconnected robot reports unconfirmed physical execution. |
| Yaw | With the Jetson's output enabled, set `INSTRUCTOR_G1_STATE=tcp://<jetson-ip>:5557` in the board settings. The reader decodes a newly received `g1_debug` base-IMU quaternion in w,x,y,z order. Without the Jetson the request returns an unavailable status. |

To check or restart this application from the existing laptop workspace, open PowerShell in `Documents/ArduinoApps`.

```powershell
python tools/deploy.py --cmd "arduino-app-cli app ps"
python tools/deploy.py --cmd "arduino-app-cli properties get default"
python tools/deploy.py --cmd "systemctl --user status sonic-instructor-tutor.service --no-pager"
python tools/deploy.py --cmd "curl -fsS http://127.0.0.1:18487/health"
```

## Speech models on this hardware

| Model and task | Measured result |
| --- | --- |
| LFM3-Audio-2B, Q4_K_M backbone and Q8_0 audio projector, three CPU threads | “Hello, class.” produced 1.12 s of stock-voice audio in 20.84 s of model processing. The new process took 25.92 s including startup and peaked at 1.45 GiB RSS. The model accepts speech and supports tool calls. |
| ZipVoice-Distill INT8 with Vocos, four inference steps and three CPU threads | With the 5.55 s consented reference and matching transcript, “Move the camera and watch the pixel shift” produced 2.13 s of fresh audio. Synthesis took 31.93 s, or 47.15 s including setup and model loading in that run. |
| Whisper tiny.en INT8 | On the board, greedy decoding transcribed all eight words of the new ZipVoice sample correctly in 2.12 s of decoding. This test used a WAV file. |

The end-to-end stereo-camera lesson used the existing 9.68 s Qwen audio. The Uno generated new facial timing and new speech-conditioned body references. A browser on another machine began playback 15.61 s after submission in this cold run, and a network subscriber received all 484 consecutive frames. All 64 latent channels varied. A separately generated bow had 200 frames. A real MQTT matrix command returned the requested acknowledgement after the MCU confirmed the display. The G1 EDU was offline. The tablet-sized playback check ran in desktop Chrome.

These are individual development runs. Board setup was also underway. They establish feasibility and identify synthesis as the dominant delay. That earlier configuration used the scratch language models with ZipVoice for new text. Exact audio cache hits preserve the existing Qwen performance or a previously verified local synthesis. The two test recordings had WavLM cosine similarities of 0.870 for ZipVoice and 0.898 for Qwen against a separate interview excerpt. The real reference scored 0.967 on the same metric. The comparison covers one sentence and does not replace a listener evaluation.

The GGUF model and audio projector are available from Liquid AI. ZipVoice requires the reference waveform and its exact transcript; the application uses sherpa-onnx v1.13.8, whose English frontend supports the distributed eSpeak dictionary. [Liquid AI model](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF) · [ZipVoice documentation](https://k2-fsa.github.io/sherpa/onnx/tts/zipvoice.html)

## G1 EDU

The Uno's publisher binds port 5556 on the robot network. It sends a `pose` packet per 50 Hz reference: a 1280-byte little-endian JSON header followed by `token_state` (64 float32 values) and `frame_index` (one int32). Reference generation uses the two existing motion checkpoints and a CPU ONNX export of each denoising network. The co-speech model conditions on word embeddings and the generated audio. The desktop SemTalk stack is a separate, larger performance model. The edge export and full-body movement quality need separate evaluation on the physical robot.

On the Jetson, follow NVIDIA's onboard setup for the joint variant and weights supplied with your G1 EDU. From the upstream `gear_sonic_deploy` folder, configure `--input-type zmq --zmq-host 10.243.94.25 --zmq-port 5556 --zmq-topic pose` with the documented hardware target once the simulation and payload checks pass. Select streaming using the Jetson's operator interface. Installing the iPad changes the head payload and camera clearance. The publisher cannot confirm motor tracking. [NVIDIA runtime](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/main/gear_sonic_deploy) · [Protocol and operator controls](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/tutorials/zmq.md)

## Rebuild

From the project root on the modeling workstation, use the existing neutral Blender file, baked Vincent material cache, and trained checkpoints.

```powershell
& './assets/tools/blender-4.5.3-windows-x64/blender.exe' -b runs/phrasing-review/human-base/Vincent-professor-neutral.blend -t 3 --python-exit-code 1 -P head_display/capture.py -- runs/uno-face/build/capture
python -m head_display.build_face runs/uno-face/build/capture runs/uno-face/web/professor.glb
python -m head_display.export_motion runs/uno-face/build/edge-motion
python -m head_display.package
```

The bundle is `runs/uno-face/instructor.tar.gz`. Extract it in `~/sonic-instructor` on a 64-bit Uno Q. Supply the authorized `private/reference.wav` and `private/profile.json` separately for novel speech. The latter contains the voice label and exact reference transcript. Run `sh setup.sh` inside the folder. The reference is outside the web root. Only the face, generated audio and its timing are served by HTTP.

The bundle includes the MCU project in `app-lab/sonic-instructor`. Copy it to the ArduinoApps workspace on a new installation. On this laptop the local App Lab project is `Documents/ArduinoApps/sonic-instructor`. Its Python entry point comes from `head_display/bridge_main.py` and its sketch and pinned graphics library come from `uno_q/sketch`. Deploy that project with the existing ArduinoApps deploy tool. Set it as the App Lab default with `arduino-app-cli properties set default /home/arduino/ArduinoApps/sonic-instructor`.

The face derives from the project's modified Vincent character. It reuses the baked skin, hair, separate eyes, and teeth. Blender is needed only when exporting the mesh or changing the sculpt. [Vincent, Blender Foundation](https://studio.blender.org/characters/vincent/v1/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Fine-tuning and evaluation

A speech-action training example pairs a spoken command and any necessary context with a structured function call such as `read_yaw()` or `generate_motion(description)`. Train on paraphrases, different speakers, room noise, and turns that require plain conversation. Keep entire speakers and recording sessions out of the evaluation split. Report correct tool and arguments, unintended calls and end-of-speech to first audible output. The resulting tool description conditions the motion model. The diffusion target remains a continuous motion trajectory. Liquid AI publishes separate recipes for spoken function calling and speaker fine-tuning. [Spoken tool-calling notebook](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_audio_sft_with_transformers.ipynb) · [Speech synthesis notebook](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_audio_tts_sft_with_transformers.ipynb)

The existing 5.55 s sample supports reference-conditioned speech. For a faster professor voice, collect additional consented clean recordings with exact transcripts, retain a separate session for evaluation, and distill or fine-tune a small single-speaker acoustic model offline. Evaluate first-audio latency and sustained real-time factor on this board alongside the held-out speaker score. No new cluster jobs are needed to run the current application.
