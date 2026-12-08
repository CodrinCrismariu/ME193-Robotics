# Animated instructor

The clay instructor is a skinned 3D interpretation of Chris Rogers. Its face, ears and scalp are fitted to the supplied photographs and generated clay drawings. The lower neck follows the torso. The jaw, eyelids, eyes, brows and mouth corners articulate independently.

## Rebuild the image-based clay model

From the project root, prepare the shared dependencies and place the supplied interview in `assets/voice/private/source.mp4`. Put `clay-reverse.png`, `clay-right.png` and `clay-crown.png` under `assets/likeness/private/generated-angles/`. The original sculpt command also builds the private anatomical prior.

```powershell
.\.avatar-env\Scripts\python.exe character/likeness/photos.py
.\.venv\Scripts\python.exe -m character.stylized.build
.\.avatar-env\Scripts\python.exe -m character.stylized.clay_views clay-reverse clay-right clay-crown
.\.venv\Scripts\python.exe -m character.stylized.clay_build
.\.venv\Scripts\python.exe -m character.stylized.preview --candidate --movie
```

The first stage fits 60 FLAME identity dimensions to 105 landmark anchors from the actual interview and campus photographs. The image-based pass registers nine independent clay panels with that anatomy. The frontal drawing contributes the eye and lip appearance, the profiles locate the outer ears, and posterior and elevated views recover the hair. Segmented silhouettes shape the scalp volume. Local color variation displaces the subdivided surface to model curls and facial folds. Occlusion tests select full-color source pixels for a fixed UV atlas across the entire head.

The animated style selects this reconstruction when its files are present. To inspect the preserved original sculpt, run `python -m character.stylized.preview --baseline` or set `INSTRUCTOR_CLAY_CANDIDATE=0` for a runtime process.

The reconstructed files are under `assets/likeness/private/stylized/image-reconstruction/`. The vertex geometry, skin weights and UVs are in `clay-head.skn`. The 1,792-pixel atlas is `clay-color.png`. `reconstruction.json` records camera fits, mesh size and texture coverage. The example movie uses the synthetic spoken answer and its corresponding generated motion.

The separate file `clay-withheld.png` supplies an independently generated comparison portrait. Use it only in this evaluation.

```powershell
.\.avatar-env\Scripts\python.exe -m character.stylized.clay_eval --prepare
.\.venv\Scripts\python.exe -m character.stylized.clay_eval
```

The evaluator estimates the held-out camera using facial landmarks, renders the fixed geometry, and measures SSIM and RGB error inside the face outline. Agreement with this drawing measures fidelity to the design. A human likeness judgment requires comparison with the actual professor. Shapes hidden behind the ears and eyes carry artistic interpretation. Painted highlights remain attached to the material when the head turns.

## Train the facial readout

The portable checkpoint `checkpoints/facial-readout.npz` maps SemTalk's 100 expression coordinates and three SMPL-X jaw angles to 51 named facial blendshapes. It uses the same speech-conditioned performance as the limbs. The instructor's individual mannerisms have not been measured. [BEAT2 and EMAGE](https://pantomatrix.github.io/EMAGE/) Â· [SemTalk](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_SemTalk_Holistic_Co-speech_Motion_Generation_with_Frame-level_Semantic_Emphasis_ICCV_2025_paper.html)

Place the authors' BEAT2 recordings in `assets/beat2/pose/`, retaining their original filenames. Install PyArrow in the training environment. The following commands fetch approximately 950 MB of checksum-verified capture data and retrain the readout. [BEAT2 recordings](https://huggingface.co/datasets/haiyangliu0/BEAT2) Â· [Paired capture blendshapes and data terms](https://huggingface.co/datasets/prateek-0-gupta/beat-audio2blendshape)

```powershell
.\.venv\Scripts\python.exe -m character.stylized.fetch_face_data
.\.venv\Scripts\python.exe -m character.stylized.train_face
```

The local fit used 53 training clips, containing 106,453 frames, and held out 10 complete clips and 20,993 frames. Jaw alignment gave the same four-frame conversion offset in both splits. Held-out correlations were 0.9968 for both blink channels, 0.9990 for left eye look-in and 0.9998 for jaw opening. These figures measure recovery of recorded coordinates. Generation on a new utterance can still choose a different gaze or facial expression from a human speaker. `facial-validation.json` contains the clip IDs, channel errors and mean-prediction baselines.

## Art and model attribution

The identity references include the supplied Tufts CEEO interview, the faculty profile and campus event photographs registered by `character/likeness/photos.py`. The clay drawings are synthesized design studies. The linked character workflow informed the separate inspections of the head, hair, clothing, rig and spoken animation. [Supplied interview](https://lnkd.in/p/eNBSGR6Q) Â· [Tufts faculty profile](https://ceeo.tufts.edu/people/faculty/chris-rogers) Â· [Character workflow](https://www.tripo3d.ai/blog/gpt-6-astra-3d-character-workflow)

The head prior uses FLAME 2023 Open from the Max Planck Institute for Intelligent Systems. This project fitted an identity, changed its geometry and hair, added a new texture and skin weights, and attached the result to the G1 display skeleton. Cite Li, Bolkart, Black, Li and Romero, *Learning a model of facial shape and expression from 4D scans*, 2017. [FLAME](https://flame.is.tue.mpg.de/) Â· [Open model license](https://flame.is.tue.mpg.de/modellicense.html)

