# View-dependent portrait rendering

This optional renderer preserves fine image detail as a camera turns around the instructor. It projects the high-resolution, **AI-generated design views** into the scene on depth meshes. The underlying head is fitted to the course project’s photographic references. Both versions use the recorded 50 Hz SONIC trajectory, the original generated speech and the character’s actual skin bindings. The photographic look uses the two photographic sheets. The clay look uses the two corresponding clay sheets.

## Reproduce a camera turn

Use the project’s Python environment. The source folders contain private images of the instructor. The realistic reconstruction uses the photographic sheets, the fitted head and the prepared calibration under `assets/likeness/private/image-guides`. The animated reconstruction uses the clay sheets, camera data and skinned mesh under `assets/likeness/private/stylized/image-reconstruction`. Both sets of sheets are under `assets/likeness/private/generated-angles`. The scripts build the private depth layers locally.

```powershell
.\.venv\Scripts\python.exe -m view_likeness.build --style realistic --step 2
.\.venv\Scripts\python.exe -m view_likeness.build --style animated --step 2
.\.venv\Scripts\python.exe -m view_likeness.preview --style realistic --fps 24 --output runs/depth-photo
.\.venv\Scripts\python.exe -m view_likeness.preview --style animated --fps 24 --output runs/depth-clay
.\.venv\Scripts\python.exe -m view_likeness.preview --style realistic --angles -90 -60 -30 0 30 60 90 --output runs/depth-photo/angles
.\.venv\Scripts\python.exe -m view_likeness.check realistic runs/depth-photo
```

The preview produces `orbit.mp4` and `camera.json`. Each record gives the camera’s actual head-relative angle, the two source panels and their blend weight. `--framing body` widens the view to show the instructor’s body. `--take` selects another saved SONIC take. A take needs `trajectory.npz`, `voice.wav` and `result.json`.

## How it works

1. The builder uses the source camera calibration and a mask of the instructor’s head. It renders the fitted mesh into each source camera to recover a depth for each used pixel. Dense facial landmarks correct the position of the depth lookup near the eyes, nose and mouth. GrabCut recovers colored clay strands missed by a human-hair segmenter.
2. Each image becomes its own triangulated depth layer in the head’s local frame. The nearest vertices of the existing character rig supply its skin weights. During simulation the same head, jaw, neck and available eye or facial bones transform those vertices.
3. The renderer chooses the two cameras bracketing the current head-relative yaw. Each textured layer gets its own depth buffer. Where the two see the same feature, bidirectional optical flow aligns the residual image displacement. The fitted 3D head fills uncertain regions as the gap widens. The robot depth buffer keeps an intervening hand or shoulder in front. The camera-dependent rendering follows the view-based image-synthesis approach described by [Debevec, Taylor and Malik](https://www.pauldebevec.com/Research/debevec-csd-96-893.pdf) and [Seitz and Dyer](https://homes.cs.washington.edu/~seitz/papers/sigg96.pdf).

## Evidence and limits

The check compares the unedited source panel, a render at that panel’s camera and a second render after removing the entire panel. On the positive three-quarter views, the photographic and clay source-camera renders reproduced the foreground to mean absolute RGB errors of 2.27 and 2.75 on a 0–255 scale. Both silhouette intersection-over-union scores were 0.995. Removing the three-quarter image left a large interval between the front and profile cameras. The corresponding RGB errors rose to 14.92 and 21.03. This test isolates the depth layers themselves. The moving simulation also has access to its fitted-mesh fallback.

Hair, ears, neck contours and mouth interiors can distort between widely spaced cameras. The images carry the source lighting, which limits relighting. The generated rear and side views show a designed interpretation. True capture of those surfaces would require additional photographs. The view-dependent mode runs in Python and MuJoCo. The standard Blender GLBs use the portable skinned meshes and texture atlases.
