# Reconstructing the clay instructor

The clay artwork establishes the character design. Each reconstruction can be inspected as a free-standing 3D surface. An independent three-quarter illustration is reserved for visual comparison. Its silhouette and landmark measurements describe agreement with that drawing. It cannot establish the professor’s physical facial dimensions.

## Single-image neural geometry

TripoSR predicts a triplane from the frontal illustration. The occupancy field produces 59,674 vertices and 119,328 triangles on this head. Its RGB prediction preserves broad hair locks, a protruding nose and both ears. The iris pigment and fine hair detail are weak from the unseen sides. A fixed 1,792-pixel UV texture gathers observations from nine views. It sharpens the eyes but retains the inferred profile and the same geometry. The untextured, original-color and calibrated-color versions are all available locally. [Reconstruction and held-out test](../../archive/tripo_clay/README.md) · [G1 registration and speaking proof](BINDING.md) · [Original TripoSR release](https://github.com/VAST-AI-Research/TripoSR)

## Four-view shape diffusion

The Hunyuan3D-2mv Turbo study uses the generated frontal, two profile and rear views. The original multi-view image encoder conditions Tencent’s 48-block denoising network. The released VAE maps the final latent to a signed field. The CPU adapter evaluates the same decoder around the zero crossing at successively finer resolutions. Its GLB contains geometry and smooth normals. The five-step result uses a 128-cell output grid. [Tencent model card](https://huggingface.co/tencent/Hunyuan3D-2mv) · [Upstream implementation](https://github.com/Tencent-Hunyuan/Hunyuan3D-2)

Run the view preparation with the project’s MediaPipe environment after placing the clay design sheets in `assets/likeness/private/generated-angles/`. The shape stage used a separate Python 3.12 environment with CPU PyTorch 2.3.1, torchvision 0.18.1, diffusers 0.30.3, transformers 4.44.2, accelerate 0.33.0, safetensors 0.5.3, einops 0.8.1, pymeshlab, OpenCV, NumPy 1.26.4, Pillow, PyYAML, SciPy, scikit-image, tqdm and trimesh. The model download is 4.93 GB.

```powershell
.\.avatar-env\Scripts\python.exe world_sheet_views.py --design clay
.\.world-env\Scripts\python.exe hunyuan_shape.py --fetch
.\.world-env\Scripts\python.exe hunyuan_shape.py assets/likeness/private/world-study/clay-guides --threads 4 --steps 5 --resolution 128
```

## World Labs Viewfinder on the clay artwork

Studio recovered nine camera poses from the frontal portrait, two obliques, two profiles, a rear view, a rear oblique and two crown views. The rear camera was 167° from the front in the returned calibration. A tenth three-quarter portrait was kept on this workstation as an independent comparison. Four of the fitted cameras triangulated the facial features used to place the comparison camera. Ten other facial landmarks checked the camera fit at 6.9 pixels RMS on the 1,254-pixel portrait. The original artwork is a stylized likeness. These comparisons measure fidelity to that artwork. [World Labs image posing](https://docs.atlas.worldlabs.ai/images-to-posed-images) · [World Labs reconstruction guidance](https://docs.atlas.worldlabs.ai/scene-to-splats)

1. Prepare the private image set with `python -m character.external_likeness.viewfinder_inputs`. It writes nine 528 × 704 PNGs, a checksum manifest and a ZIP in `assets/likeness/private/viewfinder-inputs/`.
2. In a new Studio Viewfinder session, import the individual views in filename order, pose them as one subject, and download the posed context. The ZIP contains each RGB view, camera intrinsics and extrinsics, EXR depth map and confidence map. Save it as `posed-context.zip`.
3. Create a refined splat from those frames. Download the original SPZ when it finishes. On this run the refined reconstruction contained two million Gaussians and used 5,000 promotional credits. Posing nine frames and captioning them used another 38 credits. The raw scene included floating foreground and background material that obscured the head from several angles. [Viewfinder Studio](https://atlas.worldlabs.ai/) · [Signup-credit eligibility](https://docs.atlas.worldlabs.ai/errors)
4. For the speaking character, fuse the exported depth maps into a triangle mesh locally. Confidence weights reject unknown EXR pixels. The nine object outlines bound the fused surface. At the 208-cell setting the result was watertight with 129,494 triangles. Register the mesh at the eyes, nose and jaw, bake the native illustrated colors into a UV texture, and attach it to the recorded G1 performance. [External head rig](BINDING.md) · [World Labs object mesh conversion](https://docs.atlas.worldlabs.ai/api-reference/splats2-mesh)

```powershell
$work = "assets/likeness/private/atlas-viewfinder"
.\.venv\Scripts\python.exe -m character.external_likeness.atlas_rgbd "$work/posed-context.zip" --resolution 208 --output "$work/depth-fusion"
```

The local mesh preserves the nose, ears and major hair masses. Neutral lighting shows shallow eyelids and bumpy cheeks. The new-view portrait and untextured surface make it possible to inspect what the texture contributes. [Held-out reference, colored mesh and neutral surface](../../assets/likeness/private/atlas-viewfinder/depth-fusion/heldout-depth.jpg)

### Studio mesh and interactive splat

For the native Studio export, the nine calibrated views identified 889,255 foreground Gaussians whose positions, sizes, orientations, opacities and colors were copied unchanged. In Studio's splat-to-mesh workflow, the Object and Textured settings produced a 499,999-triangle GLB for 500 promotional credits. The preview retains a clear nose and ear in one profile. A thin flap crosses one temple, the crown contains a deep notch, and the bottom of the neck has a detached strip. The file passed the Khronos glTF validator with zero errors or warnings. [Native mesh and neutral relief](../../assets/likeness/private/atlas-viewfinder/studio-mesh-qa/mesh-heldout.jpg) · [Orbit the original GLB](../../assets/likeness/private/atlas-viewfinder/studio-mesh-qa/inspect.html) · [Codec, crop and Studio steps](SPLATS.md)

The Studio mesh also runs on the G1. It keeps the original image texture and all original triangles. Forty-five points paired across the lips opened from 3.37 to 14.19 mm over the recorded sentence. The temple flap stays visible as the eyes move. The separately fused depth mesh has a cleaner forehead, and the TripoSR head has more distinct frontal hair and ears. All three face and jaw fits use the same body trajectory and audio. [Play the Studio mesh on the G1](../../runs/phrasing-review/retarget/atlas-studio-object-g1/inspect.html) · [Play the depth mesh on the G1](../../runs/phrasing-review/retarget/atlas-viewfinder-g1/inspect.html)

For a second rendering of the splat, project nine illustrated colors onto the depth surface and use each retained Gaussian's distance from that surface to adjust its opacity. This version keeps 821,964 original Gaussian positions, shapes and orientations. In the reserved portrait, mean absolute error inside the face was 18.49 per RGB channel on a 0–255 scale. The cropped splat with its original colors scored 23.24 using the same renderer and camera. Fine hair and the far eye remain softer in the recolored version. The standalone Spark viewer embeds the SPZ and supports calibrated camera presets, drag and zoom. [Watch the corrected orbit](../../assets/likeness/private/atlas-viewfinder/color-trim/atlas-splat-orbit.mp4) · [Spark renderer](https://sparkjs.dev/docs/)

```powershell
$work = "assets/likeness/private/atlas-viewfinder"
python -m character.external_likeness.atlas_crop_splat "$work/atlas-refined.spz" "$work/atlas-refined.ply" "$work/depth-fusion" "$work/head-crop"
python -m character.external_likeness.atlas_splat_color "$work/head-crop/atlas-head.spz" "$work/depth-fusion" "$work/posed-context.zip" "$work/color-trim" --shell-width .0085
python -m character.external_likeness.spark_viewer "$work/color-trim/atlas-head-colored.spz" "$work/posed-context.zip" "$work/color-trim/inspect.html" --install
```

## Local multiview depth comparison

The local depth-based comparison uses ByteDance Depth Anything 3 to estimate depth and confidence jointly in nine views. Aligning the Small model’s depth maps before surface fusion produced a closed mesh with 100,016 triangles. The larger Base model at a 448-pixel input size produced 177,542 triangles and a clearer lip line and eye sockets. Its registered silhouette overlap was 0.947 on the reserved illustration, versus 0.849 for TripoSR under its own camera fit. TripoSR retained finer relief around the eyes and hair. The illustration was excluded from both reconstruction pipelines. [Reproduce the experiment](../../archive/da3_head/README.md) · [Original Depth Anything 3 implementation](https://github.com/ByteDance-Seed/Depth-Anything-3) · [Surface comparison](../../assets/likeness/private/da3-head/base/neutral-geometry-comparison.jpg) · [Held-out illustration and renders](../../assets/likeness/private/da3-head/base/heldout-design-comparison.jpg)

