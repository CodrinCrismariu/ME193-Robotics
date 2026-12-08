# Importing a World Labs Gaussian splat locally

Start with the original downloaded SPZ. The converter links Niantic’s official codec, including its supported extensions. It asks Niantic to read the data in right/up/back coordinates and write conventional right/down/forward Gaussian PLY. The PLY carries ellipsoid positions, log scales, quaternions, opacity and spherical harmonics. Original SPZ files also retain any vendor metadata a PLY viewer cannot represent. [Pinned Niantic SPZ source and format](https://github.com/nianticlabs/spz/tree/d5abdee9b37c426a0b66b961c3d43b5857a24f4f)

## Build and decode

Run these commands from the project directory in Linux or WSL. They require Git, CMake, a C++17 compiler, zlib and zstd development libraries. WSL can read downloads in Windows under `/mnt/c`. The source checkout is small apart from the author's two sample scans.

```sh
git clone https://github.com/nianticlabs/spz.git assets/tools/niantic-spz
git -C assets/tools/niantic-spz checkout d5abdee9b37c426a0b66b961c3d43b5857a24f4f
cmake -S character/external_likeness/spz_tool -B assets/tools/instructor-spz-build -DCMAKE_BUILD_TYPE=Release
cmake --build assets/tools/instructor-spz-build --target instructor_splats --parallel 2
assets/tools/instructor-spz-build/instructor_splats decode input.spz output.ply
```

The converter reports the Gaussian count, harmonic degree, antialiasing flag and recognized extension count. The decode is offline. Use a new output filename. A splat-aware renderer can rotate the output PLY directly. Software that imports it as an ordinary point cloud may discard its anisotropic shapes, opacity or view-dependent color.

## Optional mesh inspection

A 3D Gaussian represents view-dependent light and opacity. Inferring a triangle shell requires an extra reconstruction. The optional diagnostic samples the oriented ellipsoids on a voxel grid, extracts the largest connected opacity isosurface and saves a GLB plus JSON. The report records the crop, threshold sensitivity, disconnected components, crop-plane intersections and watertightness. The GLB's colors come from the local, opacity-weighted SH DC terms. The full angular color signal stays in the SPZ and decoded PLY.

```sh
python -m pip install plyfile==1.1.3
python -m character.external_likeness.splat_surface output.ply trial.glb --resolution 128 --threshold .4
python -m character.external_likeness.compare_generators inspect trial.glb --output inspection.jpg
```

This diagnostic uses the project's existing NumPy, SciPy, scikit-image, Numba and trimesh dependencies. Use `--bounds X0 Y0 Z0 X1 Y1 Z1` in the decoded PLY's units to isolate the head in a larger scene. The default crop uses the center 99.8% of positions with a margin. The default camera uses `--front=-z --up=-y`; use directions observed in the actual file if its anatomy differs. Compare the front, left and right profiles, crown, nape and ears with the original rotating splat. Cropping through the neck can be intentional. Holes across the face, unobserved lobes or unstable silhouettes disqualify a candidate for this character. A suitable candidate can go through [external registration and learned facial animation](BINDING.md). Mesh extraction has no effect on the active instructor.

## Offline validation

The classroom FaceLift portrait supplied 75,650 real Gaussians. Its 5,144,615-byte PLY encoded to a 1,156,004-byte version-4 SPZ. The decoded PLY retained all 17 original vertex properties, including orientations, opacity and shape. Source-to-decoded structural similarity ranged from 0.99970 to 0.99974 across frontal, 40°, profile and rear renders at 180 pixels. Median center displacement was 0.000120 scene units and median angular error was 0.086°. SPZ quantizes attributes. About 29.3% of this particular model's axis log-scales were below the codec's −10 floor and were raised to the floor on encoding. The camera renders and measurements are saved in `runs/phrasing-review/retarget/spz-offline/roundtrip-cameras.png` and `roundtrip.json`.

To check directional color separately, the converter decoded Niantic’s 786,233-Gaussian version-2 horned lizard sample. A 2,048-Gaussian excerpt was re-encoded as v4 and independently read from its PLY. All 92,160 higher-order coefficients in the already-quantized excerpt matched exactly. [Official sample](https://github.com/nianticlabs/spz/blob/d5abdee9b37c426a0b66b961c3d43b5857a24f4f/samples/hornedlizard.spz)

The FaceLift mesh experiment captured the clothing collar as the largest component at opacity 0.4. A head-only crop at 0.12 showed the nose and several facial patches, with broad openings across the face and scalp. The six-camera result is saved in `runs/phrasing-review/retarget/spz-offline/head-crop-views.jpg`. These trials remain diagnostic. The later World Labs refined SPZ decoded to 2,000,000 degree-zero Gaussians. Its calibrated orbit is saved at `assets/likeness/private/atlas-viewfinder/atlas-splat-orbit.mp4`. The separate rigged mesh comes from nine Viewfinder depth/confidence maps and their cameras, fused locally into 129,494 triangles. The application preserves the original SPZ alongside this independent depth-based result.

## World Labs Studio comparison

Nine 528 × 704 clay illustrations supplied a front, two obliques, two profiles, a rear, a rear oblique and two elevated views. The pose archive supplied one image, depth map, confidence map and calibrated camera per illustration. A tenth illustration was reserved locally. It supplied 2D points for setting a validation camera and was excluded from all hosted operations, mesh fitting and texture selection. Four near-frontal input cameras were used to triangulate facial landmarks for the reserved camera. Ten points excluded from camera fitting had a 6.90-pixel RMS reprojection error, or 2.59% of the eye span. [Viewfinder posed-image workflow](https://docs.atlas.worldlabs.ai/posed-images-to-splats)

The Studio balance fell from 9,928 to 4,390 promotional credits during this November 29, 2026 UTC run. Camera/depth estimation used 18 credits, automatic captioning used 20, refined splat reconstruction used 5,000 and textured object meshing used 500. Both export downloads were included. Cash spent was $0. These are measurements from this personal free workspace. The private receipt records the operation IDs, grant, balances, filenames and checksums in `assets/likeness/private/atlas-viewfinder/studio-run.json`. [World Labs terms](https://worldlabs.ai/terms-of-service)

The original 31.1 MB SPZ contains two million colored, oriented Gaussians and a large cloud around the head. An offline selection retained 1,059,712 centers near the depth surface. Checking visible color, depth and silhouettes against the nine corresponding drawings retained 889,255. The cropped SPZ preserves every retained Gaussian's original quantized attributes. At the reserved camera, mean absolute RGB error on the inner face fell from 71.17 to 25.66 and then 23.24 counts on a 0–255 scale. This measures appearance agreement with the illustration. The crop still shows speckle in the hair and neck. The offline Gaussian renderer uses calibrated perspective, anisotropic covariance and depth-sorted opacity. Its projection derivatives follow the reference rasterizer's near-frustum convention. [GraphDeco Gaussian rasterizer](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/cuda_rasterizer/forward.cu)

One Studio **Splat to mesh** operation used the final, foreground-selected SPZ with **Object** and **Textured**. The original GLB contains 281,791 vertices and 499,999 triangles in the same right/up/back world as the posed cameras. The 4K preset packed the same 8,208 × 4,096 PNG into the base-color and emissive slots. Its reserved-camera inner-face mean RGB error was 22.96 counts. The corresponding neutral render shows relief along the nose, cheeks and ear. Discontinuities remain at one eye, at the back of the crown and below the neck. These defects are also apparent in the turned views. [Native mesh settings](https://docs.atlas.worldlabs.ai/api-reference/splats2-mesh)

### Replay the local evidence

Set `study` to the private download folder. The derived RGBD mesh and its `fusion.json` define the same coordinate registration throughout. These commands use the project Python environment and the Niantic converter built above.

```sh
study=assets/likeness/private/atlas-viewfinder
guide=assets/likeness/private/generated-angles/clay-withheld.png
assets/tools/instructor-spz-build/instructor_splats decode "$study/atlas-refined.spz" "$study/atlas-refined.ply"
python -m character.external_likeness.atlas_rgbd "$study/posed-context.zip" --output "$study/depth-fusion" --resolution 208
python -m character.external_likeness.atlas_crop_splat "$study/atlas-refined.spz" "$study/atlas-refined.ply" "$study/depth-fusion" "$study/observed-crop" --posed "$study/posed-context.zip"
python -m character.external_likeness.atlas_splat_orbit "$study/observed-crop/atlas-head.ply" "$study/posed-context.zip" "$study/observed-crop" --heldout "$guide"
python -m character.external_likeness.atlas_mesh_check "$study/atlas-studio-mesh.glb" "$study/posed-context.zip" "$study/depth-fusion" "$study/studio-mesh-qa" --heldout-camera "$study/observed-crop/heldout-camera.json" --heldout-image "$guide" --orbit-frames 120
```

The turntables are `observed-crop/atlas-splat-orbit.mp4` and `studio-mesh-qa/native-mesh-orbit.mp4`. The four matched input views, texture renders and neutral relief are in `studio-mesh-qa/mesh-source-views.jpg`. The local validation illustration and both native material views are in `studio-mesh-qa/mesh-heldout.jpg`. The original provider exports stay under the ignored `assets` directory.
