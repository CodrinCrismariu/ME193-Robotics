"""Headless Blender CPU studio for the imported, animated full-body GLB."""
import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

q=argparse.ArgumentParser(description=__doc__)
q.add_argument("glb",type=Path);q.add_argument("out",type=Path);q.add_argument("--film",action="store_true")
q.add_argument("--samples",type=int,default=14);q.add_argument("--first-frame",type=int,default=0)
q.add_argument("--last-frame",type=int);q.add_argument("--event-only",action="store_true")
q.add_argument("--events",type=int,nargs="*")
args=q.parse_args(sys.argv[sys.argv.index("--")+1:]);dest=args.out.resolve();dest.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene;scene.render.fps=25
bpy.ops.import_scene.gltf(filepath=str(args.glb.resolve()),import_pack_images=True)
arm=next(o for o in scene.objects if o.type=="ARMATURE")
geo=[o for o in scene.objects if o.type=="MESH"]
assert arm.data.bones.get("instructor_jaw") and all(arm.data.bones.get(f"portrait_lip_{part}_{w}") for part in ("upper","lower") for w in ("left","mid","right"))
assert any("polo" in o.name for o in geo) and any("teeth" in o.name for o in geo)
b=arm.pose.bones["instructor_head"];rest=arm.data.bones["instructor_head"].matrix_local.copy()
def head_matrix():return arm.matrix_world@b.matrix@rest.inverted()@arm.matrix_world.inverted()
def head_point(offset):return head_matrix()@(arm.matrix_world@rest.translation+Vector(offset))
def head_vec(v):return head_matrix().to_3x3()@Vector(v)
def look(o,at):o.rotation_euler=(Vector(at)-o.location).to_track_quat("-Z","Y").to_euler()
def disk(name,where,power,size,target=(0,0,1.02),color=(1,1,1)):
    l=bpy.data.lights.new(name,"AREA");l.energy=power;l.shape="DISK";l.size=size;l.color=color
    o=bpy.data.objects.new(name,l);scene.collection.objects.link(o);o.location=where;look(o,target)
scene.render.engine="CYCLES";scene.cycles.device="CPU";scene.cycles.samples=args.samples
scene.cycles.use_denoising=True;scene.cycles.use_adaptive_sampling=True;scene.cycles.adaptive_threshold=.12
scene.cycles.max_bounces=3;scene.cycles.diffuse_bounces=2;scene.cycles.glossy_bounces=2
scene.render.use_persistent_data=True
scene.view_settings.view_transform="AgX";scene.view_settings.exposure=-.15
world=bpy.data.worlds.new("Slate studio");world.use_nodes=True;scene.world=world
bg=world.node_tree.nodes.get("Background");bg.inputs["Color"].default_value=(.25,.29,.35,1);bg.inputs["Strength"].default_value=.36
disk("Large warm softbox",(-2.25,-3.5,3.4),182,2.7,color=(1,.962,.914))
disk("Cool bounce",(2.4,-1.4,2.0),80,2.5,color=(.88,.94,1))
disk("Hair rim",(.5,1.8,2.8),115,1.85)
bpy.ops.mesh.primitive_plane_add(size=100,location=(0,0,-.018));ground=bpy.context.object
mat=bpy.data.materials.new("Charcoal ground");mat.diffuse_color=(.14,.18,.22,1);ground.data.materials.append(mat)
cd=bpy.data.cameras.new("Performance camera");cam=bpy.data.objects.new("Performance camera",cd)
scene.collection.objects.link(cam);scene.camera=cam;cd.type="ORTHO"
scene.render.resolution_percentage=100;scene.render.image_settings.file_format="PNG";scene.render.image_settings.compression=12
scene.render.image_settings.color_mode="RGB"

def camera(target,azimuth,scale,elev=.08):
    theta=math.radians(azimuth);cam.location=target+Vector((2.8*math.sin(theta),-2.8*math.cos(theta),elev));look(cam,target);cd.ortho_scale=scale

def angle_frame(name,angle,scale,focus,wh=(750,750)):
    scene.render.resolution_x,scene.render.resolution_y=wh
    camera(Vector(focus),angle,scale);scene.render.filepath=str(dest/(name+".png"));bpy.ops.render.render(write_still=True)


if args.film:
    scene.render.resolution_x,scene.render.resolution_y=768,690
    last=args.last_frame if args.last_frame is not None else int(round(max(a.frame_range.y for a in bpy.data.actions)))
    for i in range(args.first_frame,last+1):
        image=dest/f"frame-{i:04d}.png"
        if image.is_file():continue
        scene.frame_set(i)
        if i<75:
            # The face, neck, upper torso and occasional lifted hand remain in frame.
            camera(Vector((.004,-.005,1.195)),10,.477,.11)
        elif i<151:
            camera(Vector((.00,-.010,.968)),20,.95,.13)
        else:
            camera(Vector((.005,-.02,1.172)),28,.525,.12)
        scene.render.filepath=str(image);bpy.ops.render.render(write_still=True)
else:
    scene.frame_set(9)
    if not args.event_only:
        for name,angle in (("front",0),("three-quarter",39),("profile",87)):
            angle_frame(name,angle,.465,(.005,-.005,1.189),(610,650))
        angle_frame("full-body",12,1.55,(.00,.00,.705),(620,780))
    metrics=json.loads((dest.parent/"mouth-validation.json").read_text(encoding="utf8"))
    for i,ev in enumerate(metrics["displayed_events"]):
        if args.events is not None and i not in args.events:continue
        scene.frame_set(ev["frame"])
        focus=head_point((.0008,-.066,.109))
        cam.location=focus+head_vec((.18,-2.45,.02));look(cam,focus);cd.ortho_scale=.125
        scene.render.resolution_x,scene.render.resolution_y=520,430
        scene.render.filepath=str(dest/f"mouth-{i}.png");bpy.ops.render.render(write_still=True)
    report=dict(bones=len(arm.data.bones),meshes=len(geo),synthesized_voice=True,
                visible_meshes=[o.name for o in geo],embedded_images=[i.name for i in bpy.data.images if i.type=="IMAGE" and i.packed_file],
                animation_actions=[a.name for a in bpy.data.actions])
    (dest/"blender-import.json").write_text(json.dumps(report,indent=2),encoding="utf8")
