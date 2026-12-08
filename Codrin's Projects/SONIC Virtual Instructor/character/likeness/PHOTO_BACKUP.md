# Optional photographic head

The clay instructor is the main character. The photographic alternative is a separate rigged 3D head. Its local Blender-ready file is `assets/likeness/private/photographic-backup/instructor-head.glb`. The same folder contains the MuJoCo skin, color texture, mouth texture and jaw controls. `checksums.json` identifies the frozen revision. The earlier measured photographic head remains in `assets/likeness/private/v2`.

## Where the appearance came from

The measured facial anatomy uses the professor's interview, the Tufts portrait, Stevens lecture photographs and a captioned Tufts Now profile. An independent Tufts photograph was held back for a real-identity comparison. The source list, FLAME credits and capture limitations are in [the measured-head guide](README.md).

Eight ImageGen panels supply the appearance selected for this alternative. The first sheet shows front, three-quarter, profile and rear three-quarter. The second provides opposite angles and the back. Each panel kept its native pixels. The fitter calibrates the camera on measured FLAME anatomy, registers visible facial features with local nonlinear corrections, and rejects surfaces hidden in that camera. The frontal photograph supplies both pupils and the lip seam. Each ear uses its own profile, and the crown follows segmented silhouette measurements. The design-dependent displacement of facial geometry stayed below 3.6 mm. Approximate measured head scale comes from the rig.

The result contains 42,079 vertices, 75,004 triangles, 1,450 fine hair fibers, a 1,856 × 1,792 color atlas and a jaw morph named `JawOpen`. Generated views support approximately 94.8% of the populated UV area. The measured head supplies a fallback in gaps. Colors on the face and mouth include soft studio lighting. The GLB marks those two materials with the standard unlit material extension. In MuJoCo, the same head receives a single depth-tested color pass. The body, clothing and hands keep their scene lighting and physically occlude the head. [Khronos unlit material specification](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_unlit)

The authentic professor photographs and the generated design references serve different purposes. The former constrain identity and anatomy. The latter define the requested appearance. A separately generated square three-quarter portrait was reserved for evaluation. The additional high-resolution front and elevated reference images are retained privately for the project archive.

## Regenerate or inspect

Use the environments from the [measured-head instructions](README.md). Place the approved photographic sheets under `assets/likeness/private/generated-angles/`. The real photographs, generated sheets, personal models and ready-to-play previews stay in local ignored directories. On a fresh checkout, build the measured head first so the appearance compiler has the fallback atlas.

```powershell
.\.venv\Scripts\python.exe character/likeness/flame_build.py --output assets/likeness/private/v2
.\.avatar-env\Scripts\python.exe character/likeness/guide_views.py assets/likeness/private/generated-angles/photographic.png --names guide-front guide-right45 guide-right90 guide-right140 --yaw 0 -45 -90 -140
.\.avatar-env\Scripts\python.exe character/likeness/guide_views.py assets/likeness/private/generated-angles/photographic-left.png --names guide-left45 guide-left90 guide-left135 guide-back --yaw 45 90 135 180
.\.venv\Scripts\python.exe character/likeness/image_build.py --output assets/likeness/private/image-candidate
.\.venv\Scripts\python.exe character/likeness/preview.py --folder assets/likeness/private/image-candidate --out runs/phrasing-review/likeness/image --movie
```

For the moving comparison, prepare the held-out camera separately. The evaluator expects the normal project trajectory, generated neck/finger articulation and its matching audio under `runs/phrasing-review/retarget/normal-entry/`. Both heads follow this same G1 recording.

```powershell
.\.avatar-env\Scripts\python.exe character/likeness/guide_views.py assets/likeness/private/generated-angles/photographic-withheld.png --names guide-validation --yaw -35 --holdout guide-validation
.\.venv\Scripts\python.exe character/likeness/image_evaluate.py --moving
.\.venv\Scripts\python.exe character/likeness/check_baked_render.py
```

The image directory contains the source-to-render comparison, a separate comparison to the real professor, the matched G1 motion video, the full head orbit and a speaking-jaw close-up. The blocked-pixel diagnostic checks a real pose where the forearm and right fingers cross the face. In the frozen revision, 5,845 head pixels were occluded. The interior of each foreground occluder matched the normally lit render byte-for-byte. The mean difference between the fast single-pass material and the object-ID reference was 0.0071 in an 8-bit channel on visible head interiors.

On the same G1 motion at two speech pauses, masked facial luminance SSIM against the design front rose from 0.657 for the measured head to 0.751 for the optional appearance. Against the independently generated three-quarter, it rose from 0.530 to 0.572. The corresponding median CIELAB color differences fell from 9.86 to 3.37 and from 10.86 to 7.85. Those metrics measure image similarity to the generated design. The separate real-photograph comparison shows identity, age and expression differences directly.

The portrait is a reconstruction of a generated design conditioned on real references. A single portable material cannot capture every view-dependent strand, eyelid reflection or profile lighting change. Iris direction and brows stay neutral, and the photographed oral cavity follows a scalar jaw opening. The close-up orbital view makes the approximate ears and neck transition visible.
