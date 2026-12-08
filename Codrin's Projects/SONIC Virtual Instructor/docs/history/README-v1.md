# SONIC Virtual Instructor

[Mounted Uno Q professor, iPad face and G1 EDU setup](head_display/README.md)

Ask the instructor how a wheel knows when to stop. A small language model writes the answer, a local speech model reads it, and the simulated Unitree G1 explains it with a generated full-body performance. The new clay professor starts from Blender Studio's complete Vincent character. Its edited face, sculpted hair, clothes and hands stay on the artist's original rig. A second character uses photographs of Chris Rogers. Both speak with a synthetic voice conditioned on his interview. The raw G1 and its instructor avatar share the same physics trajectory.

[Orbit the current speaking professor](runs/mouth-speech-review/stereo/Professor.html) · [Watch the current professor and G1](runs/mouth-speech-review/stereo/humanoid-and-voice.mp4) · [Watch the matched lip-sync comparison](runs/mouth-speech-review/mouth-comparison.mp4) · [Inspect the current speaking scene](runs/mouth-speech-review/stereo/Vincent.blend) · [Model sizes and training splits](runs/mouth-speech-review/network-sizes.json)

[Open the full Blender character](runs/phrasing-review/human-base/Professor.blend) · [Orbit the earlier feedback-control take](runs/phrasing-review/human-base/portable/Professor-viewer.html) · [See the simulated G1 and professor explain an IMU](runs/phrasing-review/human-base/runtime-smoke/imu/demo.mp4) · [See Vincent beside the professor edit](runs/phrasing-review/human-base/original-and-edited.jpg) · [Build and edit this version](human_base/README.md)

[Watch the earlier photographic and TripoSR comparison](runs/phrasing-review/options/compare.mp4) · [Download the realistic animated mesh](runs/phrasing-review/options/realistic/instructor.glb) · [Download the earlier TripoSR mesh](runs/phrasing-review/options/animated/instructor.glb) · [Compare two motion models on identical audio](runs/phrasing-review/same-audio-comparison.mp4) · [Set up a reference voice or fine-tune on another speaker](VOICE.md) · [Read the assignment and filming plan](PROJECT_PLAN.md)

## Try it on this computer

Double-click **Launch Instructor.cmd**, select **Vincent / clay professor**, enter a question, and choose **Generate and play**. Vincent is the default when the edited neutral scene, Blender and the speech checkpoints are installed. **Quick** and **Full** control the render quality. Each Vincent request saves its own editable Blender performance, character MP4, side-by-side physics comparison and motion data under `runs`. The same menu also offers **Realistic**, **Animated**, and **Generic**.

```powershell
.\.venv\Scripts\python.exe demo.py "Explain how feedback control works." --seed 193 --avatar vincent --quality quick
.\.venv\Scripts\python.exe demo.py "Please bow while you explain feedback control." --seed 193 --avatar animated
.\.venv\Scripts\python.exe demo.py "Stay still while you explain yaw." --seed 193
```

## Character versions

The photographic and TripoSR comparison uses the same 8.56-second synthetic recording, simulated robot positions, finger motion, lens, lighting and edit for both characters. It starts close enough to see the face and then moves out to show the feet. The individual clips and full-body GLBs are available beside the comparison. Import a GLB into Blender with **File → Import → glTF 2.0** and play its animation. The MP4 includes the synchronized narration. To extract the embedded WAV, run `python export_instructor.py --help` for the audio extraction option.

| Character | Design | Lesson |
| --- | --- | --- |
| Realistic | A shared FLAME identity and a photographically textured face use real footage and event photos. The lower face deforms with the jaw. Generated angles guide the hair where reference coverage runs out. | [Movie](runs/phrasing-review/options/realistic/lesson.mp4) · [Blender GLB](runs/phrasing-review/options/realistic/instructor.glb) |
| Professor | The original Vincent body and face are edited in Blender and retargeted to the instructor performance. | [Native Blender scene](runs/phrasing-review/human-base/Professor.blend) · [Speaking film](runs/phrasing-review/human-base/lesson.mp4) · [Matched appearance comparison](runs/phrasing-review/human-base/original-and-edited.jpg) |
| Earlier animated baseline | TripoSR infers 119,328 triangles from one frontal clay illustration. Nine views supply color for the illustrated eyes, ears and hair. The same geometry is rigged at the jaw and eyes and mounted above the polo. | [Interactive model](runs/phrasing-review/options/animated/inspect.html) · [Movie](runs/phrasing-review/options/animated/lesson.mp4) · [Blender GLB](runs/phrasing-review/options/animated/instructor.glb) |

Photo-based fits are most informative when views overlap and the subject, lens and lighting stay consistent. The studio portrait is sharper, while the natural photo from the lecture supplies the visible profile. Built-in image generation produced private photographic and clay turn sheets from the interview. Those sheets infer extra angles. Real photographs supply the checks on the face and jaw. The scalp behind the ears and the back of the head have weaker evidence. The authors’ FaceLift multi-view diffusion release provides another local appearance experiment in `world_views.py`. It is independent of the SONIC animation rig. [Reference preparation and reconstruction](likeness/README.md) · [Capture guidance from Agisoft](https://agisoft.freshdesk.com/support/solutions/articles/31000149341-full-body-head-scanning-capture-tips) · [FaceLift research](https://www.wlyu.me/FaceLift/index.html) · [Tripo character production guide](https://www.tripo3d.ai/blog/gpt-6-astra-3d-character-workflow)

Use `python compare_characters.py` for matched movies and `python export_instructor.py --help` for self-contained model export. Set `INSTRUCTOR_AVATAR` to `vincent`, `realistic`, `animated`, or `generic` to select the workstation MQTT worker’s character.

Open the local interactive model to orbit the face, inspect the original neural colors, play the spoken explanation or switch to a full-body view. The HTML embeds both meshes, the voice recording and its viewer. The source package includes the reconstruction scripts. Personal reference images and personalized exports live on this workstation. [TripoSR reconstruction and validation](tripo_clay/README.md) · [External reconstruction methods](external_likeness/README.md)

We also sent nine generated clay views through World Labs Viewfinder. Its depth maps produced a second talking head for the same G1. Studio's own textured mesh recovered the nose profile and introduced a flap at the eye and a notch in the crown. TripoSR retained clearer hair and ears in the speaking demo. The three-way film holds the response, audio, gesture sequence and camera constant across Depth Anything 3, TripoSR and the Viewfinder depth mesh. [Watch the matched speaking test](runs/phrasing-review/retarget/da3-base-g1/three-engine-speaking.mp4) · [Inspect the speaking Viewfinder candidate](runs/phrasing-review/retarget/atlas-viewfinder-g1/inspect.html) · [Viewfinder reconstruction and costs](external_likeness/README.md#world-labs-viewfinder-on-the-clay-artwork)

## How speech becomes body language

1. The scratch language planner writes a draft and a movement description. A compact classifier trained on questions, observational statements and imperatives helps distinguish “my wheel went past its angle” from “please turn.” A second 1.92M-parameter transformer, fine-tuned from the scratch model, turns the draft into a spoken explanation with a classroom example. Both passes also run through NumPy in the UNO Q build.
2. The workstation speaks the finished reply. Qwen3-TTS 0.6B Base conditions on 5.55 seconds of isolated interview speech and its exact transcript. A stock Piper voice is available for faster CPU use. The reference voice is used for synthesis only. The scratch language model chooses the words. [Model and training guide](VOICE.md)
3. HuBERT reads the actual playback waveform at 16 kHz. CTC aligns words and pauses to that waveform. CLIP encodes the words in overlapping two-second windows. SemTalk predicts coordinated motion codes for the upper body, legs, face and hands. Its learned gate selects semantic accents during the utterance. Each window inherits four generated frames and the decoders reconstruct one continuous 55-joint SMPL-X sequence. The starting hint is the average posture across seven training recordings. The published sparse model uses the BEAT2 performer Scott. The current implementation uses neutral affect conditioning. Repeated identical speech produces identical co-speech. [SemTalk paper](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_SemTalk_Holistic_Co-speech_Motion_Generation_with_Frame-level_Semantic_Emphasis_ICCV_2025_paper.html) · [Pretrained weights](https://huggingface.co/X-Zhang/SemTalk)
4. Whole-body retargeting maps the generated pelvis, legs, spine, shoulder and elbow directions and palm orientations to the G1. The avatar also receives the decoded neck and finger poses from that performance. Explicit requests such as a bow still use the scratch command diffusion model. A stillness instruction suppresses co-speech.
5. SONIC encodes the reference and measured simulated orientation at 50 Hz. Its decoder drives the G1 in MuJoCo. The saved warmup and visible SONIC tokens replay the physical motion. The personalized mesh adds a deforming face, an audio-driven jaw, skinned clothing and independent finger joints to the display. [SONIC controller](https://nvlabs.github.io/GEAR-SONIC/demo.html) · [Facial reconstruction](likeness/README.md)

## Training material and model comparison

| Component | Source and preparation |
| --- | --- |
| Language pretraining | Both language models and the 4,096-token BPE vocabulary started from scratch. Training used 18M packed tokens from one pinned public conversation shard. Both models received 3,500 pretraining steps at batch 64 and context 192. [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) |
| Instruction tuning | `curriculum.py` generates original questions and answers covering 21 robotics topics, explicit movements and implicit explanatory gestures. The split has 23,400 training and 600 validation instructions. Each model received 1,800 tuning steps. |
| Explicit motion | Three pinned shards of a community-published Kimodo G1 dataset supplied joint demonstrations. The 720 prepared examples include mirrored movements, retiming, standing references and a squat example from NVIDIA. Several recordings have nearly identical paths. The lateral arm extension comes from a verified extended-arm frame in another recording because the published T-pose label had lowered arms. [Kimodo G1 data](https://huggingface.co/datasets/cagataydev/kimodo-g1-motion-v1) · [Kimodo authors](https://github.com/nv-tlabs/kimodo) |
| Full-body speaking motion | The deployed model uses the authors' pretrained SemTalk rhythm and sparse-semantic networks and residual motion codebooks. Pinned HuBERT and CLIP weights provide acoustic and lexical conditioning. See `performance-assets.json`. The earlier baseline used the ECHO-G rectified-flow model and a locally learned phrase and bilateral arm model. [SemTalk implementation](https://github.com/Xiangyue-Zhang/SemTalk) · [ECHO-G](https://github.com/Mondo-Robotics/ECHO-G) |
| Human gesture phrasing, hands and head | The original BEAT2 release supplied English audio, timed words and SMPL-X motion. The project subset has 191.3 minutes from 23 training speakers and 12.0 minutes from two other speakers. The phrase model fits 27,806 overlapping windows. The bilateral model fits 18 unlabeled motion regimes to 20,566 windows across all 161 training recordings. State probabilities, transitions, paired-arm regressions, residual dynamics and innovation covariances are fitted. Its training inputs include partially mirrored and noisy motion, and the reconstruction target is the original capture. Inference uses the learned model on fresh speech and reference motion. A small network predicts avatar neck and finger angles. Frozen MiniLM encodes the words for the human-motion component. [BEAT2 recordings](https://huggingface.co/datasets/haiyangliu0/BEAT2) · [BEAT2 paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Liu_EMAGE_Towards_Unified_Holistic_Co-Speech_Gesture_Generation_via_Expressive_Masked_Audio_Gesture_Modeling_CVPR_2024_paper.pdf) · [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Spoken classroom answers | The second language pass uses original question/draft/answer examples covering the same 21 topics. It practices physical examples and follow-up questions. Training includes misleading drafts, ambiguous requests and off-topic questions. Both the drafting and teaching checkpoints descend from student-trained, randomly initialized LMs. [Original teaching examples](teaching_examples.py) · [Training code](train_teaching.py) |

The desktop LM has eight layers of width 320 and 11.23M parameters. The UNO Q LM has four layers of width 160 and 1.92M parameters. They share the same vocabulary, data and training schedule. The smaller model’s checkpoint is about 7.7 MB, compared with 44.9 MB for the larger one. The smaller network is the board build because it can run with NumPy and a small KV cache. The board deploys two different compact weight sets, one for drafting and one for the teaching pass, plus 0.86 MB of text-routing weights. The simulator uses the larger drafting model by default. On the current checkpoints each model matched the requested topic and movement on 17 of 18 handwritten prompts. The 18 prompts were absent from both tuning splits. Of 36 simulated two-seed command trials, 34 met the language and motion criteria and all 36 remained upright. The larger planner interpreted “both hands in the air” as spreading both arms in the self-attention question at both seeds. The machine-readable regression records every prompt, physical trial and timing on this workstation. [Command results](runs/evaluation.json) · [Spoken questions and board-decoder parity](runs/naturalness/teaching-evaluation.json)

## Whole-body movement and matched checks

On the stereo-camera reply, correcting the leg bind frame and the spine mapping brought Vincent’s median knees from 38.9° and 31.2° to 13.5° and 16.4°. The comparison uses the same recorded voice waveform and generated human motion on both sides, with six real oration poses for reference. [Voiced before and after](runs/speech-stance-review/speaking-stance.mp4) · [Recorded poses and full evaluation](runs/speech-stance-review/README.md)

The previous build could produce unrelated hand strokes and limited movement in the legs. The deployed path generates coordinated pose sequences from paired speech and motion. It transfers forearm rotation into palm orientation and maps the standing spine offset to the pelvis so the simulated instructor can lean forward.

The comparison uses byte-identical narration, the same command seed, the same physical robot view and normal playback speed. Across six matched cases the G1 stayed upright, including a combined bow and explanation and an explicit request for stillness. On the feedback example, sideways pelvis range rose from 1.3 to 5.1 cm. The measured knees spanned 20° and 32° during the revised performance. Its physical palms differed from the retargeted references by median angles of about 11° and 13°. These figures measure movement and tracking. Whether a gesture suits a point in the explanation is a listening and viewing judgment. [Side-by-side clip](runs/phrasing-review/same-audio-comparison.mp4) · [Per-utterance measurements and conditioning controls](runs/phrasing-review/comparison.json)

A separate control holds the acoustics fixed and swaps the text features for another answer. The generated shoulder, elbow and wrist orientations changed by 16.8° RMS, and the hips, knees and ankles by 8.0° RMS. Identical inputs reproduced the generated pose sequence exactly. During this example the wrists sometimes carried a movement through the silence between clauses. Wrist speeds in those pauses are reported alongside the speeds during words.

The final teaching check used twelve separately written prompts, including a stationary gyro, a wheel that overshot its target, an ambiguous request and an off-topic dinner question. All twelve spoken answers met the two stated content checks. The NumPy board decoder agreed with the compact PyTorch pipeline on all twelve when run on this workstation. These are narrow course checks. [Questions, actual answers and criteria](runs/naturalness/teaching-evaluation.json)

## MQTT and UNO Q

The planner listens on `ME193/q/codrin/cmd` through `ws://test.mosquitto.org:8080/mqtt`. Send a plain text question, or provide `prompt`, `reply_to` and `done_message` as JSON. A request of `?` on `ME193/q/codrin/status`, or `/status` on the command topic, returns the current state. The workstation exchanges plans and completion messages with the planner. The acknowledgement follows successful execution.

- **Board build**. Import `runs/uno-q-instructor.zip` into Arduino App Lab. It contains the trained small language model, tokenizer, MQTT planner and MCU matrix sketch. Launch the companion workstation with `python mqtt_service.py worker`. The board handles language inference and the LED matrix, while the workstation runs the physics and renders video. [Arduino App specification](https://github.com/arduino/arduino-app-cli/blob/main/docs/app-specification.md) · [UNO Q user manual](https://docs.arduino.cc/tutorials/uno-q/user-manual)
- **Local two-process demo**. Run the worker and `python mqtt_service.py planner --matrix preview` against the same broker. Set `--broker` on both processes to use a private broker. The regression test starts its own loopback WebSocket broker with `python verify_mqtt.py --broker-python PATH_TO_PYTHON_WITH_AMQTT`.
- **Examples**. Send `Type "Hi" on the LED matrix and then send back on MQTT on topic codrin message "I am done"`, or send a movement command and then `Report the current yaw.` The reported yaw is measured relative to the start of the last simulated rollout. Each command starts a new simulation.

The loopback test exercised status, a learned movement, the returned yaw, a matrix preview and a custom reply topic. Physical UNO Q latency, real LED output, external IMU readings and physical Unitree deployment remain unverified. [MQTT test result](runs/mqtt-smoke.json)

## Reproduce the project

Install the workstation dependencies using Python 3.12. The source bundle includes the small trained models and the average SemTalk starting posture. Run `python fetch_assets.py --runtime-only` for the G1 and SONIC, then `python setup_gestures.py` for the production speaking model. The latter creates a separate encoder environment and verifies about 3.47 GB of model downloads. Allow additional space for extraction and the Python environments. To reproduce the older ECHO-G baseline as well, use `python setup_gestures.py --legacy-echo`. Both Windows and Linux need working MuJoCo OpenGL rendering.

A fresh installation uses the stock local Piper voice and generic display. To fit the consented photos and prepare the speaker profile on another workstation, follow the two guides. Running `python instructor_clothing.py` builds the skinned shirt, trousers and footwear from checksum-verified MakeHuman assets. The outfit is fitted to the proportions of the robot rig. The project archive omits personal reference material and personalized renderings. [Reference voice](VOICE.md) · [Photo fit and source images](likeness/README.md) · [MakeHuman system asset credits](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html)

The optional FaceLift experiment uses a separate environment with CPU PyTorch 2.3.1, torchvision 0.18.1, diffusers 0.30.3, transformers 4.44.2, accelerate 0.33, einops, easydict, plyfile, NumPy 1.26, SciPy, PyYAML, requests and Pillow. From that environment run `python world_views.py --fetch` to retrieve the pinned sources and weights. Run `python world_views.py` after preparing the interview crops. The released multi-view model produces six posed images plus a reference reconstruction. Pass that directory to `python world_splats.py <directory>` to reconstruct a Gaussian PLY, then `python world_splat_preview.py <path-to-ply>` to render novel viewpoints. The study runs at reduced resolution on the laptop CPU. The PLY contains a static head.

To rebuild the training data and models:

```text
python fetch_assets.py
python fetch_speech.py
python prepare_text.py
python prepare_sft.py
python prepare_motion.py
python prepare_cospeech.py
```

Copy the Python training scripts, `cluster/` and the prepared `data/` files to a separate project directory on Tufts. The `cospeech_clips/` cache is local preprocessing output. The training job reads `cospeech.npz`. Create `logs/` in the submission directory. Run the following stages in order, waiting for each prerequisite checkpoint to finish. The Slurm file reads an existing course PyTorch environment. Set `COURSE_TORCH_ENV` if that environment is in a different location.

```bash
bash cluster/submit.sh pretrain
bash cluster/submit.sh sft
bash cluster/submit.sh pretrain --size small
bash cluster/submit.sh sft --size small
bash cluster/submit.sh motion
bash cluster/submit.sh speech
```

The original pretraining project requests **one GPU, four CPUs and 12 GB RAM per job**. Its jobs run serially. The submission helper gives the job lower scheduling priority and avoids nodes currently running the account’s other work. Copy the resulting checkpoints back to the workstation. Run the local fitting and packaging steps below. These revisions used local CPU resources.

```text
python train_phrasing.py
python train_participation.py
python train_performer.py
python train_teaching.py --stage intro --steps 320 --decay-steps 1200
python train_teaching.py --stage context --resume --steps 320
python train_teaching.py --stage diagnostic --resume --steps 160 --rate .00028
python train_intent.py
python export_edge.py
python export_edge.py --checkpoint checkpoints/teaching.pt --output checkpoints/teaching-edge.npz
python pack_uno.py
python record_lessons.py
python evaluate.py
python evaluate_teaching.py
```

Run `python review_performance.py` to repeat the six current same-audio simulations, the text and timing controls, and the physical side-by-side recording. Use `python verify_body_tracking.py PATH_TO_TAKE` to check native SONIC replay and tracking. The `runs/naturalness` and `runs/explaining` reports describe earlier checkpoints.

## Limits and next experiments

The language model has a narrow classroom vocabulary, and unfamiliar questions can receive a fluent answer about a neighboring concept. The explicit command model learned nine demonstration categories. Conversational movement reflects the performer in the BEAT2 training data. Professor-specific gesture timing, precise depictions such as drawing a wheel in the air, and commanded emotions have not been validated. The physical G1 has fixed hands and neck in this model. Its display avatar can articulate the head, mouth and fingers.

The voice reference and validation excerpt come from different passages of the same short interview. A recording from another day would give a stronger likeness test. New synthetic speech is slower than playback on the laptop CPU. The realistic head fits a face model to photographs. The animated head reconstructs a clay character from generated illustrations. Agreement with another drawing measures consistency with that design. The professor’s actual head dimensions, the back of the head, body proportions and clothing fit remain approximate. Next experiments would use a short multi-angle capture session, a separate set of consented voice recordings, and a blind comparison in which listeners rank the motion with its own and a different sentence. A physical UNO Q and a real G1 remain separate hardware tests. [Implementation and filming plan](PROJECT_PLAN.md)
