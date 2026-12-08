"""Keep editable clothing controls and speech navigation inside the native scene."""
import json
from pathlib import Path

import bpy
import numpy as np


def clothing_cage(folder,collection,rig):
    src=folder/"wardrobe/polo-cage.npz"
    if not src.exists():return
    q=np.load(src)
    v=q["vertices"]
    # Rest geometry is authored in native robot world axes, before animation.
    world=np.column_stack((v[:,1],-v[:,0],v[:,2]))
    polys=np.split(q["corners"],np.cumsum(q["sizes"])[:-1])
    mesh=bpy.data.meshes.new("Sewn polo panel cage")
    mesh.from_pydata(world,[],[p.tolist() for p in polys])
    mesh.update()
    uv=mesh.uv_layers.new(name="Garment UV")
    uv.data.foreach_set("uv",q["corner_uv"].astype("f4").ravel())
    obj=bpy.data.objects.new("Polo • editable subdivision cage",mesh)
    collection.objects.link(obj)
    mat=next((m for m in bpy.data.materials if m.name.startswith("clay_polo_fabric")),None)
    if mat:obj.data.materials.append(mat)
    for face in mesh.polygons:face.use_smooth=True
    values=q["weights"]
    for i,name in enumerate(q["bone_names"]):
        indices=np.flatnonzero(values[:,i]>.00001)
        if not len(indices):continue
        group=obj.vertex_groups.new(name=str(name))
        for j in indices:group.add([int(j)],float(values[j,i]),'REPLACE')
    modifier=obj.modifiers.new("Original pattern • level 2","SUBSURF")
    modifier.levels=2;modifier.render_levels=2
    modifier.uv_smooth='PRESERVE_BOUNDARIES';modifier.boundary_smooth='PRESERVE_CORNERS'
    skin=obj.modifiers.new("Unitree body rig","ARMATURE");skin.object=rig
    obj["About"]="Artist's low-resolution UV-mapped garment construction cage. Enable its collection for editing. The render surface additionally includes measured cloth relief and the separate buttons."
    collection.hide_viewport=True
    collection.hide_render=True


def organize(rig,scene,markers):
    data=rig.data
    names=("Body • G1","Hands • finger articulation","Face • jaw and lips","Face • brows, eyes and lids")
    groups=[data.collections.new(n) for n in names]
    for b in data.bones:
        name=b.name
        if "portrait_lip" in name or name=="instructor_jaw" or "corner" in name:i=2
        elif name.startswith("sculpt_"):i=3
        elif name.startswith("instructor_") and any(d in name for d in ("thumb","index","middle","ring","little")):i=1
        else:i=0
        groups[i].assign(b)
    rig.show_in_front=False
    data.display_type='STICK'
    if markers.is_file():
        events=json.loads(markers.read_text())["displayed_events"]
        for event in events:
            scene.timeline_markers.new(f'{event["word"]}  /{event["phone"].lower()}/',frame=int(event["frame"])+scene.frame_start)
    text=bpy.data.texts.new("Read me • clay professor")
    text.write("Clay professor | animated Unitree G1\n\nPlay the timeline to hear the recorded line and see the synchronized body and face. Select the armature and enter Pose Mode to edit body, finger, lip, eyelid or brow bones. The timeline markers identify sounds in the recorded take.\n\nThe character, controller skeleton, texture maps and audio are stored inside this file. The source polo cage is in the hidden Garment construction collection. The visible shirt is the finished surface with its measured folds. The separate Clay Head.blend file also contains the original hair and face objects plus the calibrated reference cameras.\n\nThe clay artwork is the appearance reference. The simulated G1 determines the body proportions.\n")
    scene["Units"]="Metres"
    scene.unit_settings.system='METRIC'
    scene.unit_settings.scale_length=1.


def audit(scene,out):
    rigs=[o for o in scene.objects if o.type=='ARMATURE']
    images=[i for i in bpy.data.images if i.type=='IMAGE' and i.source=='FILE']
    sounds=list(bpy.data.sounds)
    geometry=[x for x in scene.objects if x.type=='MESH']
    data=dict(armatures=[o.name for o in rigs],bones=[len(o.data.bones) for o in rigs],
        rendered_mesh_objects=len([x for x in geometry if not x.hide_render and not any(c.hide_render for c in x.users_collection)]),
        vertex_groups_on_visible_garment=[len(x.vertex_groups) for x in geometry if "tailored_pique_polo" in x.name],
        source_garment_control_quads=sum(sum(len(f.vertices)==4 for f in x.data.polygons) for x in geometry if "editable subdivision" in x.name),
        images=[dict(name=i.name,packed=bool(i.packed_file)) for i in images],
        sounds=[dict(name=s.name,packed=bool(s.packed_file)) for s in sounds],
        frame_range=[scene.frame_start,scene.frame_end],fps=scene.render.fps,actions={a.name:list(a.frame_range) for a in bpy.data.actions},
        timeline_markers=[dict(name=m.name,frame=m.frame) for m in scene.timeline_markers],
        cameras=[o.name for o in scene.objects if o.type=="CAMERA"],
        linked_libraries=[l.filepath for l in bpy.data.libraries])
    out.write_text(json.dumps(data,indent=2),encoding="utf8")
    if not rigs or not sounds or not all(x["packed"] for x in data["images"]+data["sounds"]):
        raise RuntimeError("Incomplete native character packaging")
    if not data["source_garment_control_quads"] or len(data["timeline_markers"])<3:raise RuntimeError("Missing source cage or mouth timeline")
    print(f'Reopened character with {len(rigs[0].data.bones)} bones, {len(images)} images, {len(sounds)} sound and {len(scene.timeline_markers)} marked phonemes.')

