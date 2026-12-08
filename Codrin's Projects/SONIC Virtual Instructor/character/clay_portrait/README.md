# Earlier fitted clay instructor

The current clay character is an adaptation of Blender Studio’s fully rigged Vincent. [Open the current model and its build notes](../human_base/README.md)

Open **Professor.blend** in Blender 4.5.3 or later and press Space to play the 8.56-second feedback-control explanation. The file contains the skinned figure, G1 skeleton, six marked speech sounds, texture maps, studio cameras, lights, and the synchronized synthetic voice. The full-body proportions follow the simulated G1. The gray locks, facial features, and blue polo follow the clay artwork. Jeans and casual shoes complete the figure below the artwork's framing.

[Full Blender character](../../runs/phrasing-review/clay-portrait/Professor.blend) · [Offline interactive model](../../runs/phrasing-review/clay-portrait/inspect.html) · [Rigged glTF](../../runs/phrasing-review/clay-portrait/instructor.glb) · [Neutral Blender sculpt with reference cameras](<../runs/phrasing-review/clay-portrait/Clay Head.blend>)

## Editing

Select the armature in Pose Mode. Its bone collections group the original robot joints, fingers, lip and jaw controls, and brows and lids. The speaking take records the original simulated body performance. Each finger has two articulated segments beneath a continuous anatomical skin. Play the marked frames to see the lips close on *imagine* and *push*, round on *wheel*, and expose the incisors on *if*.

The rendered polo includes a folded collar and stand, two recessed four-hole buttons, cuff and hem geometry, and 2K color, normal, and roughness maps. Its UV-mapped source cage is in the **Garment construction** collection. Enable that collection in the Outliner to edit the original panels and subdivision surface. The upper jeans sit underneath the knit. The neck and chest share a 120-vertex seam. The separate head file groups the face and hair meshes and includes ten registered reference cameras with image overlays visible in the viewport.

## Construction and data

| Component | Inputs and method |
| --- | --- |
| Face | The project's registered private clay panels and FLAME Open supply the design and the editable anatomical surface. The front and two profile outlines constrain the nose, chin and neck. Nine Marigold normal estimates guide the sculpt. Fine pigment and relief are baked to two 1536-pixel UV maps. [FLAME](https://flame.is.tue.mpg.de/) · [Marigold normals](https://huggingface.co/prs-eth/marigold-normals-v1-1) |
| Hair | Nine registered clay panels, their manually checked hair outlines and individual forms traced or segmented with SAM 2.1 supply the scalp, 55 closed locks and eight embedded color maps. [SAM 2](https://github.com/facebookresearch/sam2) |
| Shirt and hands | Namuhekam's CC0 polo provides an actual sewn garment and fabric maps. The MakeHuman body, hand topology, UVs, and original finger weights provide the arms and hands. The pigment on the lower neck continues the facial chart. [Garment pack](https://static.makehumancommunity.org/assets/assetpacks/shirts01.html) · [MakeHuman body](https://github.com/makehumancommunity/makehuman/tree/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data) · [CC0 system skin](https://www.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html) |
| Mouth and whole-body speech | The local acoustic and phoneme-shape models use BEAT2 audio, phone intervals, and facial capture. The response and speech drive the learned body motion, then SONIC tracks the motion in the simulated G1. The final rig stores each sampled pose in meters at 25 fps. [BEAT2 and EMAGE](https://github.com/PantoMatrix/PantoMatrix) · [SemTalk](https://github.com/Xiangyue-Zhang/SemTalk) · [SONIC](https://nvlabs.github.io/GEAR-SONIC/) |

## Rebuild on this workstation

Use the project setup and local private inputs described in the main README. Personalized reconstructions depend on the registered clay artwork, face template, and the approved voice take. The source archive contains the code and small inference checkpoints. The personalized Blender files and source images stay alongside this project on the workstation.

The camera panels and the original fitted identity are under `assets/likeness/private`. Blender 4.5.3 resides in `assets/tools/blender-4.5.3-windows-x64`. The normal estimator uses the separate PyTorch/diffusers environment. The nine names below preserve the original camera registration.

```powershell
$py = '.\.venv\Scripts\python.exe'
$blender = '.\assets\tools\blender-4.5.3-windows-x64\blender.exe'
$review = 'runs/phrasing-review/clay-portrait'
$env:INSTRUCTOR_CLAY_SOURCE = 'clay-portrait'
& .\.world-env\Scripts\python.exe -m character.clay_portrait.normal_guides --fetch --views clay-reverse-0 clay-reverse-1 clay-right-1 clay-reverse-2 clay-right-2 clay-crown-0 clay-reverse-3 clay-right-3 clay-crown-1
& $py -m character.clay_portrait.face_fit
& $py -m character.clay_portrait.skin_detail
& $py -m character.clay_portrait.face_material
& $py -m character.clay_portrait.face_build
& $py -m character.clay_portrait.hair_build
& $py -m character.clay_portrait.bind
& $py -m character.clay_portrait.hands
& $py -m character.clay_portrait.polo
& $py -m character.clay_portrait.studio_guides
& $py character/export_instructor.py --style animated --output "$review/instructor.glb"
& $py -m character.clay_portrait.bind_review --help
& $blender -b --factory-startup --python-exit-code 1 -P character/clay_portrait/studio.py -- head
& $blender -b --factory-startup --python-exit-code 1 -P character/clay_portrait/studio.py -- full --model "$review/instructor.glb"
& $blender -b "$review/Professor.blend" --python-exit-code 1 -P character/clay_portrait/studio.py -- audit
```

The hair builder reads the nine cached masks, lock observations and calibrated scalp. On a fresh installation, build the registrations and run the SAM observation workflow in the hair recipe first. The trained acoustic weights, phoneme-shape weights and the CMU dictionary live under `checkpoints/portrait-*`. The garment builder verifies the downloaded source archive and the body-pigment SHA-256. The head, garment and rendered scenes can be rebuilt on CPU.

[Hair observations and build](../../assets/likeness/private/clay-portrait/hair/README.md) · [Face construction and measurements](../../assets/likeness/private/clay-portrait/face/face-method.md) · [Synthetic voice preparation](../../docs/history/VOICE.md)

## Checks and limits

Ten facial landmarks excluded from camera fitting have an 8.34-pixel RMS discrepancy in a separate 1254-pixel clay drawing, equivalent to 3.11% of the outer eye spacing. This measures agreement between artwork and mesh landmarks. The front and oblique source studies disagree about the sideburn in front of the ear. The sculpt follows the profile, leaving more of the temple exposed at the oblique angle. The nasal wings and brows are sharper than in the frontal artwork.

The garment uses skeletal skinning. Its folds follow the fit and the armature. It has no live textile simulation. The private voice sample drives synthetic speech. Face and hand motion are retargeted to this character's joints. The recorded performance runs in G1 simulation. The actual Bluetooth/physical robot, cloth contact under unrestricted motion and the professor's anatomical measurements were outside this model validation.

[Rendered face versus drawings](../../assets/likeness/private/clay-portrait/face/matched-three-views.jpg) · [Mouth measurements](../../runs/phrasing-review/clay-portrait/mouth-validation.json) · [Native Blender audit](../../runs/phrasing-review/clay-portrait/native-validation.json) · [Khronos glTF validation](../../runs/phrasing-review/clay-portrait/khronos.json)

