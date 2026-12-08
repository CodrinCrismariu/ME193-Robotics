# Rebuilding the measured photographic head

The main character is the clay instructor. The optional eight-view photographic version and its moving comparison are documented in [PHOTO_BACKUP.md](PHOTO_BACKUP.md).

The measured photographic version puts a photo-textured head of Chris Rogers on the simulated Unitree G1. The neck follows the torso and head, and a separately weighted jaw moves the lower lip and chin during speech. The close-up orbit, the simulator and the portable GLB all use the same three-dimensional surface. The local interview and public editorial photographs have different cameras, lighting and expressions. Their multiview fit is an estimate of Rogers’s appearance.

## Source photographs

| Source | Contribution |
| --- | --- |
| [Tufts CEEO interview with the LEGO Foundation](https://www.linkedin.com/posts/tuftsceeo_tufts-university-department-of-mechanical-activity-7312458106267979776-Eov8) | User-supplied interview. The neutral expression at 17.15 s supplies the principal face color. Nearby frames recover small details around the irises, brows, hairline and lips. A separate speaking exposure supplies the interior of the mouth. |
| [Tufts CEEO faculty portrait](https://ceeo.tufts.edu/people/faculty/chris-rogers) | The 500 × 625 studio portrait contributes an independent frontal measurement. Mechanical Engineering, Education and conference pages carry crops of the same sitting. The fit counts it once. |
| [Stevens lecture photographs](https://www.stevens.edu/news/learning-with-legos-deans-special-lecture) | Jeffrey Vock’s lecture and conversation photographs show the face from opposite sides. The lecture exposure shows the outer ear clearly. The preparation code crops other people and masks an attendee who occludes part of the conversation view. |
| [Stevens Dean’s Lecture Series](https://www.stevens.edu/school-engineering-science/deans-lecture-series) | An additional 1,218 × 951 exposure from the same event resolves the cheeks and side hair from a different camera angle. |
| [Tufts Now, The 3D Printing Revolution](https://now.tufts.edu/2018/10/19/3d-printing-revolution) | Alonso Nichols’s captioned 2018 photograph identifies Rogers with a printed manifold. It supplies a downward-looking profile and the opposite photographed ear. The original is 340 × 227. |
| [Tufts School of Engineering, Amos Winter](https://engineering.tufts.edu/news-events/news/tufts-alum-named-full-professor-mit) | The university identifies Rogers on the right in a separate photograph with Winter. This image is reserved for evaluation. |

## Fit, materials and rig

MediaPipe supplies 468 face observations and head/hair masks. A robust multiview solver builds shared facial features and independent cameras. It fits 60 FLAME identity coefficients to the same person across exposures, with 32 expression coefficients and a jaw rotation for each image. A bounded local surface correction retains detail around the eyes and nose. The subdivision, orbital anatomy, ear surfaces and jaw weights come from the FLAME model. The generated texture follows each source expression back to a neutral surface and rejects occluded samples with a depth buffer. [FLAME researchers](https://flame.is.tue.mpg.de/) · [FLAME research paper](https://download.is.tue.mpg.de/flame/flame_paper.pdf) · [MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe/wiki/MediaPipe-Face-Mesh)

A short optical-flow burst aligns 13 successive video exposures to the same neutral gaze on a 2× grid. Motion consistency between frames controls each sample’s contribution. The two eyes, upper and lower lids, brow shadows and iris glints retain their observed placement. The video has roughly 106 native pixels between the outer corners of the eyes. Upsampling and burst registration improve contrast and stability within that source resolution. [Google Research on multiframe reconstruction](https://research.google/pubs/handheld-multi-frame-super-resolution/)

Segmented silhouettes constrain the fitted scalp volume. The visible strand directions come from local image structure, and 5,000 tapered mesh fibers break up the outline. Independent Tufts and Stevens photographs supply the left and right inner-ear textures. At the rear, the default photo-only fallback assembles directional locks sampled from the real hair. The local rendering also uses the hair portion of an optional, privately generated rear view. The script restricts its influence to the inferred posterior scalp. The generated reference supplies appearance guidance and has no role in face or ear fitting. [Princeton work on multiview hair capture](https://pixl.cs.princeton.edu/gfx/pubs/Luo_2013_WHC/index.php)

For future photography, a neutral subject, fixed soft illumination, controlled exposure and overlapping views through both profiles and the back would directly resolve the ears, hairline and crown. Capturing separate expressions after the neutral head would support eyelid and lip controls. The present fitting code applies the multiview principle directly to the documented source photographs. [Epic capture guidance](https://dev.epicgames.com/community/learning/tutorials/0Jey/capturing-reality-making-real-people-into-metahumans-realityscan-to-unreal-engine-5-mesh-to-metahuman) · [KeenTools multiview head fitting](https://keentools.io/products/facebuilder-for-blender)

## Reproduce locally

Start in the project root in the application's normal Python 3.12 environment. The scripts were tested with NumPy 1.26.4, SciPy 1.15.2, Numba 0.61.0, trimesh 5.1.0, OpenCV 4.11, Pillow 11.0, threadpoolctl 3.6.0 and MuJoCo 3.3.5. The separate landmark environment avoids dependency collisions with the application's other machine-learning libraries. Place the authorized interview at `assets/voice/private/source.mp4`. Use `photos.py --video "path/to/interview.mp4"` for another local location of the same clip. The newspaper and university images, FLAME basis, UVs, region masks and Google models have SHA-256 checks.

```powershell
python -m venv .avatar-env
.\.avatar-env\Scripts\python.exe -m pip install mediapipe==0.10.21 requests
.\.avatar-env\Scripts\python.exe character/likeness/photos.py
.\.venv\Scripts\python.exe -m pip install numpy==1.26.4 scipy==1.15.2 numba==0.61.0 trimesh==5.1.0 threadpoolctl==3.6.0
.\.venv\Scripts\python.exe character/likeness/flame_build.py --output assets/likeness/private/fitted
.\.venv\Scripts\python.exe character/likeness/preview.py --folder assets/likeness/private/fitted --out runs/phrasing-review/likeness/realistic --movie
```

On Linux, use `.avatar-env/bin/python` and `.venv/bin/python`. These reconstruction steps run on CPU. The project’s main environment provides the simulator and its rendering dependencies. To rebuild the local posterior variant, place a four-panel, front-through-rear reference in `assets/likeness/private/generated-angles/photographic.png` and run `.\.avatar-env\Scripts\python.exe character/likeness/rear_guide.py` before `flame_build.py`. Without those prepared rear-guide files, the same command builds the photo-only hair material.

The reference preparation contains subject-specific crop rectangles for group photographs. An adaptation for another person should update the source photographs, their checksums and crops, neutral-frame range, and ear image correspondences.

## Outputs and evaluation

- `assets/likeness/private/fitted/instructor-head.glb` contains the head, photographic textures, oral surface and a `JawOpen` morph. Its units are meters and its up axis is Y. Blender opens it directly.
- `assets/likeness/private/fitted/head.skn` binds the mesh to the G1 head, jaw and torso. The neck edge ends inside the polo. The upper and lower lips separate over the photographed oral surface.
- The realistic preview directory contains `portrait.png`, `jaw.jpg`, `turntable.jpg` and `head-turntable.mp4`. The full turn exposes the inferred back along with the measured views.
- `runs/phrasing-review/likeness/comparison.png` puts the earlier and revised neutral meshes beside both fitting references and genuinely withheld source images. `comparison.json` records normalized landmark error and upper-head silhouette intersection over union. Rebuild this sheet with `character/likeness/compare.py --baseline assets/likeness/private/v1 --candidate assets/likeness/private/fitted` after saving the two private revisions.
- `fit.json` tracks each exposure’s yaw and landmark residual. Its held-out fitting metric allows camera and expression estimation on an unseen source. The comparison sheet instead keeps the delivered mesh neutral and registers the camera on a limited set of eye and nose landmarks. Its remaining landmarks and silhouette provide separate checks.

The reconstruction registered 52 source images. Nineteen exposures fitted the shared shape, one further interview exposure supplied the mouth, and 32 were held out. Estimated yaw across fitting views ranged from −56° to +28°. The resulting mesh has 95,329 vertices, 160,204 triangles and a 1,600 × 1,536 color atlas. Real photographs support approximately 73% of the populated UV area at the projection-confidence threshold.

| Check | Earlier mesh | Revised mesh |
| --- | ---: | ---: |
| Neutral landmark error on withheld interview frame, fraction of eye width | 1.54% | 1.77% |
| Neutral landmark error on withheld Tufts photograph, fraction of eye width | 2.81% | 2.90% |
| Upper-head silhouette IoU on withheld interview frame | 0.937 | 0.922 |
| Upper-head silhouette IoU on withheld Tufts photograph | 0.921 | 0.894 |
| Upper-head silhouette IoU on the Stevens lecture reference | 0.938 | 0.947 |

The earlier neutral surface scores slightly better on both withheld outlines and sets of facial landmarks. The revised profile shows individually photographed left and right pinnae, an articulated jaw over an oral photograph, separate hair fibers and a neck bound to the torso. Its expression-aware median projected landmark error over the 32 withheld images is 0.90% of eye width. The independent Tufts photograph gives 1.60% with its expression and camera fitted. These image-space values cannot establish millimeter accuracy.

The neutral expression stays fixed at the brows and eyes during speech. The recorded jaw control follows opening amplitude, so individual phonemes, blinks and emotional facial poses remain future work. The fitted nose and ears have depth, while the rear scalp, neck and unseen hair are estimates. The original input provides no metric head scan, multi-camera calibration or measured head dimensions. Photographic light and shadows are partly baked into the face texture. Local identity assets, source photographs and personal renders stay in the ignored `assets/` and `runs/` directories.

## Upstream credits

The model basis derives from **FLAME 2023 Open**, Max Planck Institute for Intelligent Systems. Li, Bolkart, Black, Li and Romero, *Learning a model of facial shape and expression from 4D scans*, SIGGRAPH Asia 2017. The open model carries the Creative Commons Attribution 4.0 license. The checksum-pinned compact basis comes from LangerFace; the shared FLAME UVs come from the authors’ DECA template. The head generated here changes the shape, texture, scalp, strands and neck for the personal course project. [FLAME and its licensing](https://flame.is.tue.mpg.de/) · [Compact-basis notice](https://github.com/jwj1342/LangerFace/blob/f17cb563afc2d131589e8d76bd7382eabdd2f50b/assets/flame_basis.NOTICE.md) · [DECA UV template](https://github.com/yfeng95/DECA/blob/a11554ae2a2b0f3998cf1fa94dd4db03babb34a2/data/head_template.obj) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
