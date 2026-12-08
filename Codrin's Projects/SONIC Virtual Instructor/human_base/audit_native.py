"""Reopen the edited Blender file and verify the donor skeleton, corrected body, materials and packed audio."""
from pathlib import Path
import json
import hashlib
import bpy

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/phrasing-review/human-base'
scene=bpy.context.scene
rig=bpy.data.objects['RIG-Vincent']
head=bpy.data.objects['GEO-vincent_head']
body=bpy.data.objects['GEO-vincent_body']
images=[i for i in bpy.data.images if i.type=="IMAGE" and i.source=="FILE"]
images=[i for i in images if i.users]
audio=[o for o in bpy.data.sounds if o.users]
details={}
for o in (rig,head,body,head.data.shape_keys):
    if not o or not o.animation_data:continue
    curves=o.animation_data.drivers
    orphaned = []
    active_failures = []
    for curve in curves:
        if curve.driver.is_valid:
            continue
        entry = dict(path=curve.data_path, channel=curve.array_index, expression=curve.driver.expression)
        try:
            o.path_resolve(curve.data_path)
        except ValueError:
            orphaned.append(entry)
        else:
            active_failures.append(entry)
    details[o.name] = dict(total=len(curves), orphaned=orphaned, active_failures=active_failures)
gobj=[o for o in scene.objects if o.type=="MESH" and "eyeglasses" in o.name.lower()]
sinfo=dict(native_file=Path(bpy.data.filepath).name,blender_release=bpy.app.version_string,
     original_character='Vincent; Blender Foundation / Blender Cloud; CC BY 4.0',linked_libraries=[l.filepath for l in bpy.data.libraries],
     original_bones=len(rig.data.bones),deform_bones=sum(b.use_deform for b in rig.data.bones),
     face_control_cage_vertices=len(head.data.vertices),body_control_cage_vertices=len(body.data.vertices),
     native_face_shape_key_blocks=len(head.data.shape_keys.key_blocks),
     native_face_modifiers=[m.type for m in head.modifiers],images={i.name:bool(i.packed_file) for i in images},
     sounds={o.name:hashlib.sha256(o.packed_file.data).hexdigest() if o.packed_file else None for o in audio},
     animation=rig.animation_data.action.name if rig.animation_data and rig.animation_data.action else None,
     fps=scene.render.fps,frames=[scene.frame_start,scene.frame_end],visible_camera=scene.camera.name,
     glasses_saved_hidden=all(o.hide_render and o.hide_viewport for o in gobj),native_drivers=details)
(OUT/"native-audit.json").write_text(json.dumps(sinfo,indent=2),encoding="utf8")
assert sinfo['original_bones']==2263 and sinfo['deform_bones']==477 and sinfo['native_face_shape_key_blocks']==57
assert not sinfo['linked_libraries'] and sinfo['animation'] and all(sinfo['images'].values()) and sinfo['sounds']
assert hashlib.sha256((ROOT/'runs/phrasing-review/professor-feedback/voice.wav').read_bytes()).hexdigest() in sinfo['sounds'].values()
assert sinfo['glasses_saved_hidden']
assert not any(info['active_failures'] for info in details.values())
original_orphans = {f'pose.bones["lip_{level}_4_bbone_easeout_{side}"].rotation_quaternion'
                    for level in ('up','low') for side in ('L','R')}
assert all(item['path'] in original_orphans for info in details.values() for item in info['orphaned'])
print("Reopened",sinfo['native_file'],sinfo['frames'],sinfo['fps'],"fps,",len(images),"packed images, and matching packed narration.")
print({k:len(v['orphaned']) for k,v in details.items()})

