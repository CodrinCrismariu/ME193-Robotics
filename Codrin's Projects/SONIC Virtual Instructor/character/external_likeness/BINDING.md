# Binding an external reconstruction to the G1

The clay instructor uses an image-to-3D generator for its visible head surface. The registration applies a single rotation, translation and scale to the generator’s vertices. A 13-joint facial rig supplies eye, lid, brow, mouth-corner, jaw, head and neck movement. The Unitree and its physics trajectory come from the existing SONIC pipeline.

## Reproducing the TripoSR character

Prepare the local frontal shape and its optional calibrated color files using [the TripoSR instructions](../../archive/tripo_clay/README.md). The commands below assume the classroom project’s Python environment and private images are present.

```powershell
$sourceDir = 'assets/likeness/private/triposr/front'
$rigDir = 'assets/likeness/private/external-clay'
.\.venv\Scripts\python.exe -m character.external_likeness.prepare "$sourceDir/learned-head.glb" --generator TripoSR --front +z --up +y --keep-bust --appearance source --output "$rigDir/triposr-neural"
.\.venv\Scripts\python.exe -m character.external_likeness.prepare "$sourceDir/learned-head.glb" --generator TripoSR --keep-bust --appearance approved-views --transform "$rigDir/triposr-neural/similarity.json" --source-detail "$sourceDir/source-color-per-vertex.npz" --color-uv "$sourceDir/source-color-uv.npz" --color-image "$sourceDir/source-color.png" --fit-mouth --continuous-lips --output "$rigDir/triposr-lip-continuity"
.\.venv\Scripts\python.exe -m character.external_likeness.activate "$rigDir/triposr-lip-continuity"
.\.venv\Scripts\python.exe demo.py "Explain how feedback control works." --seed 193 --avatar animated
.\.venv\Scripts\python.exe -m character.export_instructor --style animated
```

The original RGB is predicted by TripoSR. The presentation version retains the same geometry and uses the approved clay turnaround views for sharper hair, eyes and lips. The local selection also applies to new commands received by the MQTT application. The photographic backup is available through `--avatar realistic`. To reproduce the earlier texture-atlas sculpt, explicitly request the animated style and set `INSTRUCTOR_CLAY_SOURCE=legacy-texture-atlas`. The historical `atlas` value is a diagnostic alias. For a World Labs Atlas reconstruction, prepare the external model and run `external_likeness.activate`.

## Geometry and movement

MediaPipe measurements from a render of the external surface identify the eyes, nose, chin and lips. Three-dimensional landmark positions come from the generator mesh’s visible triangles. The registration fits these to the visual G1 face frame. An input with known correspondences can instead supply a JSON mapping of MediaPipe indices to external-space XYZ coordinates using `--anchors`.

The binder transfers skin weights to the external surface. A path along existing lip edges lets the lower lip open while retaining the original rest triangle positions and count. Connected triangle fans follow their own lip, and the mouth opens onto a recessed cavity fitted directly to the source landmarks. The measured ocular apertures move with the eye joints. Original network RGB, calibrated UVs, and externally supplied textures are supported. The binder checks the shell’s signed volume and preserves the matching UV corner when it corrects triangle orientation. The shirt and its buttons use their own armature weights. A separate continuation under the collar covers the cropped bust base. Its shape and color come from slices of the lower external neck. The complete visual head mounts 34.53 mm lower on this TripoSR take to put its cut edge inside the polo.

A downloaded Gaussian SPZ can first be decoded and independently inspected with the [offline splat tools](SPLATS.md).

For a locally generated untextured mesh, `--appearance approved-views` projects the calibrated source images directly onto that external geometry. This path uses `xatlas==0.0.11` to create UVs, tests visibility in each source camera and reports the observed fraction. A generator with its own vertex RGB or textured materials can use `--appearance source`. To inspect a candidate before choosing it, point `INSTRUCTOR_EXTERNAL_CLAY` at its prepared directory.

## Reproducing the Hunyuan comparison

The four-view Hunyuan3D-2mv Turbo shape supplies 91,434 triangles at field resolution 128. The comparison keeps the principal connected component and crops the irregular base below 35 mm in the registered G1 head frame. The original GLB stays intact. The prepared mesh contains 79,738 source triangles, a separately fitted neck continuation and a closed oral cavity behind the measured lips. The mapping from each retained triangle to its original index is in `surface-00-source-faces.npy`. The texture uses the same nine approved clay illustrations.

```powershell
$raw = 'assets/likeness/private/world-study/clay-guides/hunyuan-shape.glb'
$candidate = 'assets/likeness/private/external-clay/hunyuan-128-pigment-2k'
.\.venv\Scripts\python.exe -m character.external_likeness.prepare $raw --generator 'Hunyuan3D-2mv Turbo' --front +z --up +y --main-component --keep-bust --neck-cut .035 --fit-mouth --appearance approved-views --size 2048 --output $candidate
$env:INSTRUCTOR_EXTERNAL_CLAY = (Resolve-Path $candidate).Path
.\.venv\Scripts\python.exe -m character.export_instructor --style animated --output runs/phrasing-review/retarget/hunyuan-128-g1/instructor.glb
```

Camera matching uses the same recorded professor-feedback pose, shirt and studio lighting. Original neural surfaces, full-body exported GLBs and the measured lip openings answer different questions about geometry, appearance and motion. The portable comparison is under `runs/phrasing-review/retarget/hunyuan-128-g1`.

## Reproducing the World Labs candidate

The Viewfinder Studio export supplies nine posed RGB images, perspective cameras, estimated depths and confidences. The fixture fuses the depth measurements locally. Its 129,494 original triangles determine this candidate’s shape. The material maps the native clay illustrations onto that geometry through the nine recovered cameras. It retains one frontal iris and lip image where the separately illustrated views disagree.

```powershell
$atlas = 'assets/likeness/private/atlas-viewfinder'
$candidate = 'assets/likeness/private/external-clay/atlas-viewfinder-depth-continuous'
.\.venv\Scripts\python.exe -m character.external_likeness.atlas_rgbd "$atlas/posed-context.zip" --resolution 208 --output "$atlas/depth-fusion"
.\.venv\Scripts\python.exe -m character.external_likeness.prepare "$atlas/depth-fusion/atlas-depth-head.glb" --generator 'World Labs Atlas Viewfinder + local depth fusion' --posed-context "$atlas/posed-context.zip" --keep-bust --fit-mouth --continuous-lips --appearance approved-views --size 2048 --output $candidate
$env:INSTRUCTOR_EXTERNAL_CLAY = (Resolve-Path $candidate).Path
.\.venv\Scripts\python.exe -m character.export_instructor --style animated --output runs/phrasing-review/retarget/atlas-viewfinder-g1/instructor.glb
```

### Native Studio object

World Labs also supplied an independent Object/Textured mesh. Its geometry is in the same right/up/back world frame as the posed-context cameras. The cloud-derived 499,999 triangles and the original 8208 × 4096 pigment image remain available alongside the depth-based alternative. The binding joins exactly coincident positions only while tracing the lip edges. It restores each original triangle corner and UV for rendering.

```powershell
$atlas = 'assets/likeness/private/atlas-viewfinder'
$candidate = 'assets/likeness/private/external-clay/atlas-studio-object'
.\.venv\Scripts\python.exe -m character.external_likeness.prepare "$atlas/atlas-studio-mesh.glb" --generator 'World Labs Atlas Studio Object/Textured' --appearance source --source-baked --posed-context "$atlas/posed-context.zip" --posed-world --keep-bust --fit-mouth --continuous-lips --join-uv-seams --output $candidate
$env:INSTRUCTOR_EXTERNAL_CLAY = (Resolve-Path $candidate).Path
.\.venv\Scripts\python.exe -m character.export_instructor --style animated --output runs/phrasing-review/retarget/atlas-studio-object-g1/instructor.glb
```

One eye and the attached temple include a flap in the original Studio triangles. A cleft in the posterior crown and a thin lower-neck curl remain visible in rotated views. The bound mesh is a comparison artifact; the active TripoSR and independently fused Viewfinder options have more continuous surfaces in these regions. Compare the actual imported bodies under `runs/phrasing-review/retarget/atlas-studio-object-g1`.

## Verification

```powershell
.\.venv\Scripts\python.exe -m character.external_likeness.verify runs/phrasing-review/options/animated/instructor.glb "$sourceDir/learned-head.glb" "$rigDir/triposr-lip-continuity" runs/phrasing-review/retarget/tripo-color-g1/generator-identity.json
.\.venv\Scripts\python.exe -m character.external_likeness.proof runs/phrasing-review/professor-feedback runs/phrasing-review/retarget/tripo-speaking
```

The registered TripoSR take carries all 119,328 original triangles. The exported corners match the transformed generator surface to under 0.0001 mm. Across 215 recorded samples, paired lip-seam points opened from 3.35 to 14.08 mm and the surface points on the two irises moved approximately 3.47 and 4.47 mm in the head frame. Those measurements describe this utterance. The choice of a new input portrait changes both the model’s inferred profile and its appearance from behind.
