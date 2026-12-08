# Reconstruct the clay professor with TripoSR

The frontal illustration alone determines the 3D shape. The released TripoSR encoder maps the segmented design to a triplane, and the network's trained decoder predicts density and color at points in 3D. An optional second pass projects nine clay illustrations onto that same surface. The two exports let a viewer independently inspect the network's contribution and the material's contribution. [TripoSR source](https://github.com/VAST-AI-Research/TripoSR) · [Published weights](https://huggingface.co/stabilityai/TripoSR)

## Generate the learned surface

Run these commands from the project root. Place the original four-panel sheet at `assets/likeness/private/generated-angles/clay-reverse.png`. The model executes locally. Its checkpoint download is 1.68 GB. The adapter verifies the checkpoint SHA-256 and pins the upstream source, model and DINO configuration. Install PyTorch, Transformers, OmegaConf, einops, OpenCV, SciPy, scikit-image, trimesh, Pillow, Numba and imageio-ffmpeg.

```powershell
.\.venv\Scripts\python.exe -m tripo_clay.fetch
.\.venv\Scripts\python.exe -m tripo_clay.generate --panel 0 --resolution 224 --threads 4
.\.venv\Scripts\python.exe -m tripo_clay.preview --panel front --movie
```

The script removes the background and shirt and supplies the head, hair, ears and neck to the image encoder. Its CPU adapter loads the original architecture and weights strictly, uses a local DINO configuration, then extracts the density-25 surface using scikit-image marching cubes. The local run produced 59,674 vertices and 119,328 triangles in 218 seconds with four CPU threads. It records the actual encoder input, predicted triplane and source revisions in `assets/likeness/private/triposr/front/`. The closed surface has outward winding.

`learned-head.glb` contains the learned shape and predicted vertex colors. `learned-native.ply` retains the model's axes. `learned-geometry.jpg` shows untextured geometry. `learned-turntable.mp4` shows the learned colors through a full revolution. The original network takes a single image and infers the unseen sides and back. It smooths individual hair locks and the iris region and estimates ear placement.

For the browser display copy, run the command below. It copies all original index, position and vertex-color bytes, appends angle-weighted shared vertex normals and sets the PBR metallic factor to 0 and roughness to 0.95. `learned-smooth-validation.json` records the canonical and display file hashes, unit-normal error and area-weighted agreement with outward triangle normals. The portable display file is `learned-smooth-head.glb`.

```powershell
.\.venv\Scripts\python.exe -m tripo_clay.smooth_display
```

## Bake the alternative appearance

Supply the matching `clay-right.png` and `clay-crown.png` illustrations beside the original front sheet. The segmentation and facial landmark tools use MediaPipe Image Segmenter and Face Landmarker from `assets/likeness/models/segment.tflite` and `face.task`. The machine used the isolated `.avatar-env` for MediaPipe, `.venv` for the main Python tools and Blender 4.5.3 for the UV unwrap. Supply your Blender executable path if it lives elsewhere.

```powershell
.\.avatar-env\Scripts\python.exe -m stylized.clay_views clay-reverse clay-right clay-crown
.\.venv\Scripts\python.exe -m tripo_clay.probes
.\.avatar-env\Scripts\python.exe -m tripo_clay.landmarks
$blenderExe = (Resolve-Path '.\assets\tools\blender-4.5.3-windows-x64\blender.exe').Path
& $blenderExe -b --factory-startup -t 2 -P tripo_clay/unwrap.py -- assets/likeness/private/triposr/front
.\.venv\Scripts\python.exe -m tripo_clay.color_refine --size 1792
```

Visible landmark and outline correspondences register the illustrated views directly to landmark samples on the learned surface. The pinned profile pairs in `color_refine.py` calibrate the two specified side-view panels. A depth buffer rejects occluded observations, and projection angle controls their relative weights. Each texel combines the broad colors of visible views with the fine detail of the best visible view. The learned RGB fills unobserved texels. Drawings generate the appearance, and their lighting and some features can disagree across angles.

`source-colored-head.glb` embeds a fixed 1,792 × 1,792 PBR color texture. Its UV seams split the surface into 84,993 exported vertex entries, with zero measurable change at any original triangle corner. `source-color-uv.npz` maps each UV seam vertex to an original TripoSR vertex. `source-color-per-vertex.npz` preserves color, 468 native/glTF landmarks, separate eye-region masks and original vertex indices for the G1 deformation rig. The standalone heads each have one pair of painted eyes. Adding separate opaque eye geometry to a rig can duplicate the irises.

## Inspect and evaluate

Place the independent design image `clay-withheld.png` beside the three training sheets before the following evaluation commands. It is used to estimate only the comparison camera. Both 3D exports are fixed at evaluation time.

```powershell
.\.avatar-env\Scripts\python.exe -m stylized.clay_eval --prepare
.\.venv\Scripts\python.exe -m tripo_clay.texture_preview --movie
& $blenderExe -b --factory-startup -t 2 -P tripo_clay/blender_check.py -- assets/likeness/private/triposr/front/learned-head.glb
& $blenderExe -b --factory-startup -t 2 -P tripo_clay/blender_check.py -- assets/likeness/private/triposr/front/source-colored-head.glb
.\.venv\Scripts\python.exe -m tripo_clay.validate
```

The validation checks the original vertex coordinates, outward orientation, UV corner correspondence, texture mapping and both six-second 144-frame turntables. Blender imports the actual GLBs and renders with back-face culling enabled. The native PLY's frontal camera sits on +X with +Z up and +Y image-right. In glTF the camera sits on +Z with +Y up and +X image-right. The mapping is glTF XYZ = native YZX.

`source-colored-unseen.jpg` places the independent illustration beside both renderings. Within the eroded face region, mean RGB error was 16.56/255 using the network's color and 14.24/255 using the nine-view atlas. Structural similarity was 0.608 and 0.553 respectively. These scores compare a single held-out illustration with an estimated camera and do not establish identity to the professor. `source-colored-comparison.jpg` and `source-colored-turntable.mp4` show the model's actual sides and back. The parent application attaches its standalone surface to the G1 rig.

