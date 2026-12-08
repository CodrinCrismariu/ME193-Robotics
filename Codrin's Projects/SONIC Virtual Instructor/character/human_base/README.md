# The professor, edited from a complete human character

The starting model is **Vincent** by the Blender Foundation / Blender Cloud. The artist modeled the hair, eyes, mouth, teeth, hands and clothes on a complete body and rigged it with BlenRig. This adaptation edits Vincent's own geometry and materials. The supplied clay artwork guides the design. The result retains Vincent's tall, slim silhouette, swept quiff, and rolled-sleeve shirt. [Original artist release](https://studio.blender.org/characters/vincent/v1/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

[Orbit the speaking character offline](../../runs/phrasing-review/human-base/portable/Professor-viewer.html) · [Open the edited neutral model](../../runs/phrasing-review/human-base/Vincent-professor-neutral.blend) · [Open the animated professor](../../runs/phrasing-review/human-base/Professor.blend) · [Watch the feedback-control line](../../runs/phrasing-review/human-base/lesson.mp4) · [Compare the original and the edit](../../runs/phrasing-review/human-base/original-and-edited.jpg) · [Compare the clay design with two Blender views](../../runs/phrasing-review/human-base/reference-and-model.jpg)

## What changed

The edit lifts and narrows the nose tip, adjusts the cheek plane and chin, lowers the upper lids and brows, and draws the original forelock back. The same displacement is applied across Vincent's neutral mesh and native corrective shapes. The artist's hierarchy, skin weights, UVs, subdivision surfaces and deformation lattices stay connected. The original head contains 57 shape-key blocks. The source rig contains 2,263 bones, of which 477 are marked for deformation.

The original 2K painted UV chart supplies the complexion, freckles, lips, fingers and individual hair strokes. Localized fine pigment and relief from the reference are registered to the donor's own face. The hair is silver with separate gray-brown brows, and the irises are hazel. Vincent's button-down shirt retains the authored woven pattern, buttons, seams, and folded cuffs, with two slate-blue yarn colors. The original glasses are still present as a hidden accessory.

## Open and edit

Open the native scene in Blender 4.5.3. Select **RIG-Vincent** in the Outliner and enter Pose Mode to edit the actor. The saved camera is **Full character**. **Portrait**, **Teaching**, and **Reference profile** give closer views. Press **Space** to play. In the 3D viewport, **Z → Material Preview** shows the character materials. Press **F12** to render the current frame with the studio lighting. Toggle overlays in the viewport to see the controls. Open the Action Editor or play the timeline for the recorded feedback-control take. The facial corrective shapes, original deformation stack, and editable materials remain in the file. The input artwork is a stylized interpretation. Features such as the long chin and the hair silhouette still reflect the donor character.

The original Vincent download contains twelve unused driver curves for four old lip helpers that are absent from the source skeleton. Blender logs those when opening the file. The active facial controls were checked on the edited character during speech. [Rendered mouth study](../../runs/phrasing-review/human-base/performance/articulation.jpg)

The side-lit portrait in the preview uses the stage's `--lighting side-window` option. The donor comparison uses the same standard studio lights on both models.

The BlenRig sidebar is available separately for the artist's original posing interface. The baked performance and regular Blender pose controls operate in the supplied native file. [Vincent rig documentation](https://studio.blender.org/characters/vincent/v1/)

## Generate a new performance

In **Launch Instructor.cmd**, choose **Vincent / clay professor** and enter your own question. On a configured workstation the same operation is available from the project root.

```powershell
.\.venv\Scripts\python.exe demo.py "What does an IMU measure?" --avatar vincent --quality quick
```

Each command saves its own editable `Vincent.blend`, solo `vincent.mp4`, side-by-side `demo.mp4`, physics trajectory and `Vincent.performance.json`. The Blender scene packs the narration. The desktop app selects Vincent automatically when Blender, the edited neutral scene and speech checkpoints are installed. Set `INSTRUCTOR_VINCENT_SCENE` and `BLENDER_EXE` if you keep them elsewhere.

Quick renders each frame at 15 fps and 320 × 352. Full uses 25 fps and 640 × 704. A 9.2-second IMU answer took about 9½ minutes from the generated reply to the finished quick movie on this workstation while other renders were running. We verified that all 458 simulated poses and the narration matched the saved IMU take and that the Blender file packed the exact WAV. [Watch the IMU command](../../runs/phrasing-review/human-base/runtime-smoke/imu/demo.mp4) · [Inspect the verification](../../runs/phrasing-review/human-base/runtime-smoke/verification.json)

The published IMU scene and both movies include Vincent’s foot-contact correction. Across all 138 frames, his lowest rendered shoe point reached 0.35 mm below the simulation ground plane. The studio backdrop sits 9 mm lower and remained clear of the shoes in every frame. [Per-frame shoe measurements](../../runs/phrasing-review/human-base/runtime-smoke/imu-qa/shoes-current.json)

The full-quality stereo-camera test uses a freshly synthesized 9.68-second response, the complete 25 fps native performance and the matching simulated G1 trajectory. In the offline viewer, switch to **Portrait** to inspect the mouth while listening. [Orbit the speaking character](../../runs/full-voice-humanoid/stereo-depth-20261128-224259/Stereo-depth.html) · [Full-body movie](../../runs/full-voice-humanoid/stereo-depth-20261128-224259/vincent.mp4) · [Side-by-side simulation](../../runs/full-voice-humanoid/stereo-depth-20261128-224259/demo.mp4) · [Measurements](../../runs/full-voice-humanoid/stereo-depth-20261128-224259/verification.json)

## Professor voice and mouth calibration

The stereo-camera take uses the same reference-conditioned Qwen3-TTS recording as the earlier demo. A speaker-specific readout learns continuous lip aperture, width, protrusion and chin movement from 276 frames of the recorded interview. The native Blender solver measures the lip surfaces, incisors and chin as it poses the editable rig. In the portrait, watch the lower lip approach the upper teeth in “viewing” and the lips seal briefly in “pixel.” [Orbit the current speaking professor](../../runs/mouth-speech-review/stereo/Professor.html) · [Matched portrait movie](../../runs/mouth-speech-review/mouth-comparison.mp4) · [Full professor and G1](../../runs/mouth-speech-review/stereo/humanoid-and-voice.mp4) · [Measurements and reproduction](../../runs/mouth-speech-review/README.md)

The app applies the saved calibration automatically when the narration sidecar identifies the registered professor reference. Each new answer gets fresh mouth trajectories from its own waveform. The original voice recording stays in the local private voice directory.

## Rebuild the native character

Start from the project root. The source fetcher verifies the original 19,258,697-byte Blender file against SHA-256 `4b616d0f39c1e9b7547218d481c2b3486562005b35594ab8488735d47b2b79c0`. Reference texture painting uses the locally registered clay frontal view in `assets/likeness/private/stylized/image-reconstruction/views/clay-reverse-0.npz`. The stage extracts the artist's packed charts directly from the donor. Reproducing the personalized appearance requires the private artwork. Opening and playing the finished native model requires the packed Blender file alone.

```powershell
$py = '.\.venv\Scripts\python.exe'
$blender = '.\assets\tools\blender-4.5.3-windows-x64\blender.exe'
$vincent = 'assets/likeness/private/human-base/donors/studio/vincent/vincent.blend'
$out = 'runs/phrasing-review/human-base'
$take = 'runs/phrasing-review/professor-feedback'

& $py -m character.human_base.fetch_vincent
& $blender -b -Y $vincent --python-exit-code 1 -P character/human_base/studio.py -- source
& $blender -b -Y $vincent --python-exit-code 1 -P character/human_base/paint_anchors.py
& $py -m character.human_base.paint
& $blender -b -Y $vincent --python-exit-code 1 -P character/human_base/studio.py -- edit
& $py -m character.human_base.prepare_take $take "$out/controls.npz"
& $blender -b -Y "$out/Vincent-professor-neutral.blend" --python-exit-code 1 -P character/human_base/animate_vincent.py -- $take "$out/controls.npz" "$out/Professor.blend"
& $py -m character.human_base.film_vincent "$out/Professor.blend" "$out/lesson.mp4" --camera Lesson --size 480 528 --samples 5 --stride 1
```

The take preparation reads the real response audio, phone timings and the generated full-body performance for that request. Vincent's original face, finger, wrist and foot controllers receive the retargeted motion. The physical Unitree can perform only its supported body joints. The human face and individual fingers are display animation. Testing here uses the simulated G1.

## Browser and glTF

Open the standalone viewer in a WebGL-capable browser. Drag to orbit, change **View** to **Portrait**, or scrub the speech timeline. It includes the geometry, textures, player code and authorized narration. The portable GLB contains the sampled performance as node and morph animation. Use the native Blender file for the original editable rig and the MP4 or viewer for synchronized sound. [Offline viewer](../../runs/phrasing-review/human-base/portable/Professor-viewer.html) · [Animated GLB](../../runs/phrasing-review/human-base/portable/Professor.glb) · [Neutral GLB](../../runs/phrasing-review/human-base/portable/Professor-neutral.glb)

To rebuild the viewer from the two packed native Blender scenes on this workstation, use the variables above. Preparing the neutral capture bakes the procedural eyes, cloth and painted surfaces. The second pass records the animated body on all 214 frames.

```powershell
$portable = "$out/portable"
& $blender -b -Y "$out/Vincent-professor-neutral.blend" --python-exit-code 1 -P character/human_base/portable_capture.py -- "$portable/neutral-cache"
& $py -m character.human_base.portable "$portable/neutral-cache" "$portable/Professor-neutral.glb"
& $blender -b -Y "$out/Professor.blend" --python-exit-code 1 -P character/human_base/portable_capture.py -- "$portable/final-cache" --animate --reuse-materials "$portable/neutral-cache/capture.json"
& $py -m character.human_base.portable "$portable/final-cache" "$portable/Professor.glb" --animate
npm.cmd --prefix assets/tools/spark-renderer ci
& $py -m character.human_base.portable_viewer "$portable/Professor.glb" "$portable/Professor-viewer.html" --audio "$take/voice.wav"
```

The animated export passed Khronos validation with zero errors and warnings. Reopening it in Blender and comparing sampled vertices at eight points in the take yielded a 0.088 mm RMS difference. This measures the precision of conversion from the native Blender surface. The portable material simplifies the corneal reflection. Chrome played the complete embedded narration, scrubbed between distinct poses and replayed it from disk with no network requests. [Same-camera native and glTF comparison](../../runs/phrasing-review/human-base/portable/matched-native-and-glb.jpg) · [Playback verification](../../runs/phrasing-review/human-base/portable/blender-playback.json)

## Attribution

**Vincent** © Blender Foundation / Blender Cloud, used under **CC BY 4.0**. Matías Mendiola designed Vincent, Andy Goralczyk modeled him, and Juan Pablo Bouza built his rig. The professor adaptation modifies facial and hair proportions, paints and materials, and adds a new body and speech performance. The original artist is independent of this student project. Keep the attribution in derivative files. [Artist download](https://studio.blender.org/characters/vincent/v1/) · [Original credits](https://studio.blender.org/blog/april-2016-news/) · [License](https://creativecommons.org/licenses/by/4.0/)

