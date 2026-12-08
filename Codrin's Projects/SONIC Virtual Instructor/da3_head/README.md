# Recover a clay portrait from nine illustrated views with Depth Anything 3

This local experiment jointly processes the front, two obliques, two profiles, two rear views and two crown views. The inputs are synthetic drawings of the same character. Depth Anything 3 estimates relative depth and per-pixel confidence for each view using a shared multiview transformer. The pipeline fuses those measurements into a closed mesh. This experiment evaluates a local alternative to a hosted world model. It runs ByteDance's published network. [Depth Anything 3 project](https://github.com/ByteDance-Seed/Depth-Anything-3) · [Small weights](https://huggingface.co/depth-anything/DA3-SMALL) · [Base weights](https://huggingface.co/depth-anything/DA3-BASE)

## Replicate locally

Place the three original consenting design sheets `clay-reverse.png`, `clay-right.png`, and `clay-crown.png` in `assets/likeness/private/generated-angles/`. The independent `clay-withheld.png` is used only to evaluate the finished surface. The project uses MediaPipe, OpenCV and the face/segmenter weights for the sheet masks and 2D landmarks. Run the image preparation once if the project's registered panels do not already exist.

```powershell
.\.avatar-env\Scripts\python.exe -m stylized.clay_views clay-reverse clay-right clay-crown
.\.avatar-env\Scripts\python.exe -m stylized.clay_eval --prepare
```

The main environment requires PyTorch 2+, OmegaConf, safetensors, einops with `einsum`, NumPy, SciPy, OpenCV, Pillow, scikit-image, Numba, trimesh, threadpoolctl and imageio-ffmpeg. The DA3-specific Python dependency can be installed in a private target directory. These commands select the Small checkpoint, verified against its published 256-bit digest. The full inputs and outputs stay on the workstation.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:DA3_HEAD_VARIANT = 'SMALL'
.\.venv\Scripts\python.exe -m da3_head.fetch
.\.venv\Scripts\python.exe -m pip install --no-deps --target assets/reconstruction/da3/python addict==2.4.0
.\.venv\Scripts\python.exe -m da3_head.prepare --size 336
.\.venv\Scripts\python.exe -m da3_head.predict --size 336 --threads 2 --mode both
.\.venv\Scripts\python.exe -m da3_head.fuse --size 336 --step 0.0021
.\.venv\Scripts\python.exe -m da3_head.render --size 336 --movie
.\.venv\Scripts\python.exe -m da3_head.validate --size 336
```

For the larger checkpoint, set `DA3_HEAD_VARIANT` to `BASE`, run the fetcher, then repeat the four stages with input size 448, prediction mode `conditioned`, and fusion spacing 0.00165. Each variant writes to its own directory. Small uses `assets/likeness/private/da3-head/` and Base uses the `base/` subdirectory. The optional cross-engine evaluation uses TripoSR's original learned and textured heads from `tripo_clay/`.

## What the model and fusion estimate

Each forward pass receives a single five-dimensional tensor of all nine images. In the conditioned pass, DA3 also receives the camera matrices from the earlier design-sheet registration. The camera calibration file records the measured panel scale, image offset and camera axes. Its assumed perspective distance is 0.87 registration units. The `--refit` switch repeats the earlier landmark and outline camera fit. The head size in these units is an illustration convention. Camera conditioning does not turn this artwork into a metric scan.

The free-pose control predicts both poses and depth directly from the pictures. Each variant saves the network outputs and an RGB point cloud projected from its own predicted depth, poses and intrinsics. The conditioned fuser applies one global similarity scale from the predicted camera orbit, then integrates measured depth using a visibility- and confidence-weighted truncated signed-distance field. The image silhouettes bound its outer surface. One output uses these relative depths directly. The aligned variant also estimates one additive depth offset per view from triangulated image landmarks or the silhouette hull. It keeps local depth differences within each map. The silhouette-only control shows how much facial shape the depth actually supplied.

The exporter assigns one color per vertex by sampling the visible source pictures. It stores sRGB display values in the PLY, and converts them to linear light for glTF's vertex-color convention. The visual comparisons include uncolored geometry because painted lips, irises and hair can look sharper than the underlying surface. Both GLBs have a fixed material, smooth normals, outward winding and a +Z frontal camera with +Y up.

## Inspect the result

| File | What it contains |
|---|---|
| `da3-aligned.glb` | Closed multiview head with the registered depth offsets and projected colors |
| `da3-raw.glb` | Closed head before the per-view offset adjustment |
| `conditioned-raw-point-cloud.ply` | The model's depth backprojected with its own predicted cameras |
| `free-raw-point-cloud.ply` | Same diagnostic for the camera-free Small control |
| `front-45-profile-rear.jpg` | Four exact camera angles, each shown colored and neutral |
| `neutral-geometry-comparison.jpg` | Silhouette hull, unadjusted DA3, aligned DA3 and available TripoSR geometry |
| `heldout-design-comparison.jpg` | Camera-matched comparison to an independent illustration |
| `da3-fused-turntable.mp4` | Six-second, 144-frame orbit of the fixed textured 3D mesh |
| `depth-and-confidence.jpg` | Input, model depth and confidence at four views |

The Small network predicted the conditioned orbit within approximately 0.2–2.1 degrees of its supplied registrations. The fully camera-free pass differed by up to 15.7 degrees after similarity alignment. Small's median source-outline overlap was 0.872 before the per-view offset and 0.912 afterward. Its aligned colored rendering produced 0.603 face SSIM and 15.15/255 mean RGB error on the independent illustration. The prior single-image TripoSR model scored 0.608 and 16.56 using its learned colors, and 0.553 and 14.24 with its alternative material. Each method receives its own estimated evaluation camera, and these scores compare a single generated illustration.

The actual neutral Small mesh captures the nasal bridge, chin, cranial outline and broad hair masses. Eyelids, individual locks and the lip line retain substantially less relief than their projected colors suggest. Areas where the independently generated illustrations disagree leave visible ridges around the temples. Base processes the same nine guides at 448 × 448 with 135.4 million parameters. The two-thread CPU forward pass took 120.5 seconds. The aligned watertight surface contains 88,757 vertices and 177,542 triangles. Its neutral render preserves a lip line, eye sockets, ear shape and several broad swept locks. Individual eyelids and hair strands remain softer than the illustration, and discontinuities around the temples are visible in neutral lighting.

At the independent angle, the aligned Base color rendering scored 0.603 face SSIM and 14.78/255 mean RGB error. Above the chin, the silhouette intersection-over-union was 0.947 for aligned Base and 0.950 for raw Base, compared with 0.894 for its outlines-only control and 0.849 for TripoSR. This is one designed view. The evaluators use separate estimated cameras for TripoSR and DA3, and the measurement does not evaluate real human likeness. For the higher-detail DA3 version, open `base/da3-aligned.glb` and `base/front-45-profile-rear.jpg`.



## Bake the full-resolution material for the Base mesh

The original Base GLB stores one color per vertex. The separate fixed-UV version reads the original nine 480 × 819 or 887 × 887 color panels directly. Blender unwraps the existing triangles and preserves the original indexing. The material projects each original camera through its calibrated perspective transform, checks the depth buffer for occlusion, and aligns visible source features. The frontal orbital region supplies a single iris in each eye. Each visible surface blends broad color and selects local fine detail by viewing angle. The independent illustration is absent throughout the bake.

```powershell
.\.venv\Scripts\python.exe -m da3_head.texture_bake --size 3072
.\.venv\Scripts\python.exe -m da3_head.texture_review --movie
.\.venv\Scripts\python.exe -m da3_head.texture_bake --size 3072 --profile-aligned
.\.venv\Scripts\python.exe -m da3_head.texture_review --movie --profile-aligned
```

The files are written alongside the canonical Base surface, under `base/fixed-uv/`. The profile-aligned experiment writes a separate copy under `base/fixed-uv/profile-aligned/`. Its two profile lookups use the measured silhouette and ten labeled 2D eyelid, nose, mouth and chin features per near-profile drawing. These image-space correspondences register appearance to the same surface. Both display GLBs contain the same 177,542 original triangles. Each GLB embeds its own 3,072 × 3,072 rough clay material. The original 88,757 vertices split into 113,444 UV vertex entries. The maximum change at any triangle corner is exactly zero.

`surface-registration.npz` contains the original glTF positions and faces, the UV-seam-to-original vertex mapping, per-corner UVs and an RGB fallback per original vertex. The same archive includes 468 3D landmarks, their original supporting triangle IDs and barycentric weights, plus separate per-vertex eye-region masks. The meshes face glTF +Z with +Y up. Use `front-profile-comparison.jpg`, `front-eye-detail.jpg`, `heldout-comparison.jpg` and `heldout-eye-detail.jpg` to distinguish training-view sharpness from generalization. `appearance-evaluation.json` reports face and eye-region SSIM and RGB error for the original DA3, the fixed texture and textured TripoSR.

The teaching-display texture combines the forward and lateral registrations once in UV space according to surface orientation and visibility. This preserves the high-resolution frontal irises and uses the two profile measurements on grazing surfaces. The GLB has one ordinary fixed base-color texture and requires no view-dependent shader. Run the following commands after baking the two material candidates.

```powershell
.\.venv\Scripts\python.exe -m da3_head.texture_finish
.\.venv\Scripts\python.exe -m da3_head.texture_review --final --movie
.\.venv\Scripts\python.exe -m da3_head.texture_browser --final
```

The release candidate is `base/fixed-uv/final/da3-base-textured.glb`. The same folder contains the embedded-material browser inspector `inspect.html`, validated drawing-to-geometry correspondences, the full-revolution movie and the held-out comparison. `matched-engine-orbits.jpg` shows DA3 and TripoSR at matched front, 45-degree, profile and rear camera angles.

On the frontal source image, the release texture improved eye-region SSIM from 0.578 to 0.861 and reduced its RGB error from 16.29 to 8.30/255. On the independent illustration, its eye-region SSIM was 0.366, versus 0.355 for the original DA3 colors and 0.349 for textured TripoSR. Whole-face SSIM was lower at 0.547, versus 0.603 and 0.553 respectively. The eyes read more distinctly in the real Chromium orbit. The artwork still disagrees in the temples and the lateral cheek near the ear, and the fixed eye material cannot represent view-specific gaze changes by itself.

## Bind, play and compare the speaking G1

The isolated DA3 candidate uses 468 measured points on the DA3 surface to transfer the existing G1 face rig. It binds the original welded head, separates the lip edges for jaw movement, and restores the fixed per-corner UVs. The speaker and body already exist in the private instructor session under `runs/phrasing-review/professor-feedback/`. The independent blink check uses a second existing generated answer under `runs/phrasing-review/professor-imu/`. The shared garment, MuJoCo G1 and the other two measured heads are required for the matched three-engine movie.

```powershell
.\.venv\Scripts\python.exe -m da3_head.talking
.\.venv\Scripts\python.exe -m da3_head.talking_film
.\.venv\Scripts\python.exe -m da3_head.talking_verify
.\.venv\Scripts\python.exe -m da3_head.blink_proof
```

The movie, its timing and the portable G1 are under `runs/phrasing-review/retarget/da3-base-g1/`. To rebuild the self-contained inspector and check its offline browser controls, run the following commands from the project root.

```powershell
$look = 'assets/likeness/private/da3-head/base/fixed-uv/final'
$take = 'runs/phrasing-review/professor-feedback'
$output = 'runs/phrasing-review/retarget/da3-base-g1'
.\.venv\Scripts\python.exe make_model_viewer.py "$look/da3-base-textured.glb" --rigged "$output/instructor.glb" --voice "$take/voice.wav" --source 'Depth Anything 3 Base, fixed multiview material' --output "$output/inspect.html"
.\.venv\Scripts\python.exe runs/phrasing-review/verify_browser_model.py "$output/inspect.html"
```

The strong blink on the original DA3 binding closes about 1.43 mm at each eye. A separate optional research render adds a fitted photographic-clay upper and lower lid surface to that binding. It reuses the same facial motion and writes a separate asset directory. Rebuild only that isolated test with the commands below.

```powershell
.\.venv\Scripts\python.exe -m da3_head.eyelids
.\.venv\Scripts\python.exe -m da3_head.blink_proof --binding assets/likeness/private/external-clay/da3-base-uv-lids --output runs/phrasing-review/retarget/da3-base-g1/experimental-lids
```

The measured lip and gaze results, three-way close-up with audio, held-out comparisons and blink evidence are linked in the [speaking G1 comparison](TALKING_COMPARISON.md).
