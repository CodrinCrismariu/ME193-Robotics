# Speaking clay instructor

The full-body character runs the recorded SONIC G1 trajectory and SemTalk face, head and finger performance. The authored head has 21 facial parts, a continuous scalp and 55 separate solid hair locks. The anatomical arm and hand skins follow the same finger joints as the robot display. The collar, eyes, lips, cheeks, teeth, tongue and fingernails are modeled surfaces. The synthetic voice accompanies the local inspector and movie. The Blender scene has an audio track for synchronized editing.

## What drives speech

The project trains an acoustic model on the BEAT2 audio, motion and phoneme tiers. The local model uses seven neighboring log-mel frames to predict phonemes and 27 oral action units at 50 Hz. During playback it aligns the known spoken transcript with those acoustic probabilities. HuBERT word times constrain alignment when available. Training also measures changes in jaw opening, lip protrusion and spread throughout 94,574 recorded phonemes. The animator combines these observations with the separate SemTalk expression output and the BEAT facial-coordinate readout. Left and right facial channels can differ. [BEAT2 and EMAGE](https://pantomatrix.github.io/EMAGE/) · [BEAT2 data](https://huggingface.co/datasets/haiyangliu0/BEAT2/tree/8689ecb43513ba31964fd60e0ca69be02d3b0872) · [SemTalk](https://github.com/Xiangyue-Zhang/SemTalk) · [CMU pronunciation dictionary](https://github.com/cmusphinx/cmudict/tree/74790861f652b15e4ac49015a90074ad62a27690)

Six soft lip bones support three positions along each lip. Each can advance, widen, rise and roll. The lower lip controls inherit the measured jaw transform. The two lip margins share soft tissue at each mouth corner. On /p/, /b/ and /m/, a small contact solve brings the upper and lower anatomical rims together. On /f/ and /v/, it brings the inner lower lip toward the actual upper incisors. Model timing, neighboring sounds, and the acoustic performance determine when those constraints apply.

The acoustic model used 574,482 training frames from 161 clips and 36,060 validation frames from ten other clips. The official clip split includes some of the same speakers. Direct audio-only classification reached 41.9% across non-silence phonemes. The known transcript provides additional timing evidence for playback. Held-out correlations were 0.46 for jaw opening, 0.46 for lip puckering, and 0.44 for funneling. Upper-lip roll was weak at 0.06 and rightward mouth displacement had a correlation near zero. The per-phoneme shape estimates were evaluated on 6,121 additional tokens. Their held-out correlations for opening, protrusion and spread were 0.51, 0.30 and 0.44. The source is pooled human motion. The training set contains no measured speech motion from this professor.

## Reproduce the asset

Run these project-root commands with the prepared Python environment and the local face and hair builds. Face and hair share the same native frame in meters with Y up and Z forward. The binder preserves the authored triangle indices, original UVs and original color maps. Its MuJoCo textures represent both the light- and dark-pigmented sides of each hair lock. Portable glTF retains the source's linear vertex colors as well.

~~~powershell
.\.venv\Scripts\python.exe -m character.clay_portrait.bind
$env:INSTRUCTOR_CLAY_SOURCE = "clay-portrait"
.\.venv\Scripts\python.exe -m character.export_instructor runs/phrasing-review/professor-feedback --style animated --output runs/phrasing-review/clay-portrait/instructor.glb
.\.venv\Scripts\python.exe -m character.clay_portrait.bind_review metrics
.\.venv\Scripts\python.exe -m character.clay_portrait.bind_dental_check
.\.venv\Scripts\python.exe -m character.clay_portrait.bind_verify
.\.venv\Scripts\python.exe -m character.clay_portrait.bind_present inspector
~~~

The inspector embeds the raw head, full speaking G1, browser renderer and waveform. Open `runs/phrasing-review/clay-portrait/inspect.html` locally and select **Play lesson**. The neutral head can be turned independently with **Head sculpt**. The corresponding GLB stores the original speech in application metadata. Use `character/export_instructor.py --extract-audio` to recover the WAV from it.

These commands reproduce the separate CPU Blender film and its phonetic contact sheet. The bundled Blender executable is under `assets/tools/blender-4.5.3-windows-x64`.

~~~powershell
$review = "runs/phrasing-review/clay-portrait"
$frames = "runs/phrasing-review/retarget/clay-portrait-g1/film-36798485"
$blender = "./assets/tools/blender-4.5.3-windows-x64/blender.exe"
& $blender -b -t 4 -P character/clay_portrait/bind_blender.py -- "$review/instructor.glb" "$review/angles" --samples 12
& $blender -b -t 6 -P character/clay_portrait/bind_blender.py -- "$review/instructor.glb" $frames --film --samples 4
.\.venv\Scripts\python.exe -m character.clay_portrait.bind_review sheet
.\.venv\Scripts\python.exe -m character.clay_portrait.bind_present movie --frames $frames
~~~

To retrain from the prepared local BEAT2 subset, run `python -m character.clay_portrait.bind_train_acoustics` followed by `python -m character.clay_portrait.bind_phone_shape`. The resulting NumPy weights are 365,203 and 4,876 bytes. They run on CPU. The small gzipped CMU dictionary has a separate license in `character/clay_portrait/CMUdict-LICENSE.txt`.

## What was verified

The release GLB has 69 skeleton bones and 215 animation samples over 8.56 seconds. Comparison against the neutral source found all 360,260 authored head and hair triangles in their original order. The maximum position difference after the shared coordinate transform was 0.000067 mm. Original color image bytes and UVs matched on all 65 textured surfaces. All 86,560 source vertices carrying color matched. The complete model passed Khronos validation with zero errors and warnings.

The feedback sample closes on the /m/ in “imagine” with 0.28 mm median separation across 43 central lip-surface pairs. The /p/ in “push” reaches 0.31 mm. On “wheel”, the lip span changes from approximately 26 mm on /w/ to 44 mm on /ee/. The full-body film, magnified Blender frames and measured openings are available in the release folder. In a separate generated IMU explanation, the physical lids close from about 7.1 mm to about 0.8 mm. These checks characterize the animation and recorded simulation. Recognizability and naturalness still depend on the viewer and the utterance.
