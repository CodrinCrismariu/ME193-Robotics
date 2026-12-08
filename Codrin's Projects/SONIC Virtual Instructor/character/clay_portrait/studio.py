"""Create the editable local clay head or animated full G1 character in Blender 4.5."""
import argparse
import json
from pathlib import Path
import sys
import math

import bpy
from mathutils import Matrix, Vector
import numpy as np


ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
PRIVATE=ROOT/"assets/likeness/private/clay-portrait"
OUT=ROOT/"runs/phrasing-review/clay-portrait"
NATIVE=np.array([[1.,0,0],[0,0,-1.],[0,1.,0]])
STUDIO="Studio ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ lights and cameras"
SCULPT="Clay sculpt"


def group(title):
    found=bpy.data.collections.get(title)
    if found:return found
    col=bpy.data.collections.new(title)
    bpy.context.scene.collection.children.link(col)
    return col


def move_to(obj,collection):
    for old in list(obj.users_collection):old.objects.unlink(obj)
    collection.objects.link(obj)


def load(path,folder):
    before=set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    objects=(set(bpy.data.objects)-before) & set(bpy.context.scene.objects)
    objects={obj for obj in objects if obj.users_collection and not all(c.hide_render for c in obj.users_collection)}
    custom={bone.custom_shape for obj in objects if obj.type=="ARMATURE" for bone in obj.pose.bones if bone.custom_shape}
    for helper in custom:
        helper.hide_render=True
        helper.hide_set(True)
    objects-=custom
    for obj in objects:move_to(obj,folder)
    return objects


def area(name,point,target,energy,size,color):
    data=bpy.data.lights.new(name,'AREA')
    data.energy=energy
    data.shape='DISK'
    data.size=size
    data.color=color
    ob=bpy.data.objects.new(name,data)
    group(STUDIO).objects.link(ob)
    ob.location=Vector(point)
    ob.rotation_euler=(Vector(target)-ob.location).to_track_quat('-Z','Y').to_euler()
    return ob


def camera(name,point,target,span):
    data=bpy.data.cameras.new(name)
    data.type='ORTHO'
    data.ortho_scale=span
    data.clip_start=.01
    data.clip_end=30.
    data.display_size=.055
    ob=bpy.data.objects.new(name,data)
    group(STUDIO).objects.link(ob)
    ob.location=Vector(point)
    ob.rotation_euler=(Vector(target)-ob.location).to_track_quat('-Z','Y').to_euler()
    return ob


def stage(origin,full):
    scene=bpy.context.scene
    world=bpy.data.worlds.new("Petrol blue portrait studio")
    world.use_nodes=True
    tree=world.node_tree
    ambient=tree.nodes.get("Background")
    ambient.inputs[0].default_value=(.47,.53,.54,1.)
    ambient.inputs[1].default_value=.16
    sky=tree.nodes.new("ShaderNodeBackground")
    sky.inputs[0].default_value=(.027,.041,.043,1)
    sky.inputs[1].default_value=.8
    paths=tree.nodes.new("ShaderNodeLightPath")
    mix=tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(paths.outputs["Is Camera Ray"],mix.inputs[0])
    tree.links.new(ambient.outputs[0],mix.inputs[1])
    tree.links.new(sky.outputs[0],mix.inputs[2])
    tree.links.new(mix.outputs[0],tree.nodes.get("World Output").inputs["Surface"])
    scene.world=world
    o=np.asarray(origin)
    for name,offset,energy,size,color in (
        ("Key ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ left softbox",(-.46,-.48,.48),16,.38,(1.,.91,.82)),
        ("Fill ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ white bounce",(.44,-.30,.145),3.7,.45,(.83,.90,1.)),
        ("Hair ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ edge light",(.24,.26,.36),11,.33,(1.,.89,.78)),
        ("Eyes ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ frontal card",(.045,-.56,.105),.64,.125,(1.,.96,.87))):
        area(name,o+offset,o,energy,size,color)
    span=.31 if not full else .43
    base=o+np.array([0,0,-.018 if not full else -.050])
    views={}
    for name,yaw,elev in (("Portrait",-26,4),("Front",0,2),("Profile",-90,3),("Rear",163,6)):
        yaw,elev=map(math.radians,(yaw,elev))
        back=np.array([math.sin(yaw)*math.cos(elev),-math.cos(yaw)*math.cos(elev),math.sin(elev)])
        views[name]=camera(name,base+.98*back,base,span)
    if full:
        center=np.array([0.,0.,.68])
        views["Full figure"]=camera("Full figure",center+[-1.08,-3.0,.19],center,1.55)
        views["Speaking"]=camera("Speaking",[.44,-1.75,1.19],[0,-.03,1.12],.79)
        area("Floor fill",(-.75,-.92,1.03),center,14,.89,(.80,.87,1.))
        area("Figure rim",(.51,.58,1.28),center,17,.86,(.83,.89,1.))
        # A photo-studio sweep keeps the ground and backdrop continuous behind the whole figure.
        ys=[(-5.,-.014),(.72,-.014)]
        for theta in np.linspace(0,np.pi/2,32)[1:]:
            ys.append((.72+1.2*np.sin(theta),-.014+1.2*(1-np.cos(theta))))
        ys.append((1.92,5.))
        coords=[(x,y,z) for y,z in ys for x in (-8.,8.)]
        quads=[(2*i,2*i+1,2*i+3,2*i+2) for i in range(len(ys)-1)]
        mesh=bpy.data.meshes.new("Cyclorama sweep")
        mesh.from_pydata(coords,[],quads);mesh.update()
        for face in mesh.polygons:face.use_smooth=True
        floor=bpy.data.objects.new("Studio cyclorama",mesh);group(STUDIO).objects.link(floor)
        mat=bpy.data.materials.new("Painted studio cyclorama")
        mat.use_nodes=True
        shader=mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value=(.041,.061,.067,1)
        shader.inputs["Roughness"].default_value=.81
        floor.data.materials.append(mat)
    scene.camera=views["Portrait" if not full else "Full figure"]
    return views


def reference_cameras():
    src=PRIVATE/"studio-guides"
    manifest=json.loads((src/"cameras.json").read_text())
    col=group("Registered reference cameras")
    for row in manifest:
        r=np.array(row["rotation"]);w,h=row["size"];s=row["scale"];x,y=row["shift"]
        center=(w/2-x)/s*r[0]+(y-h/2)/s*r[1]+1.2*r[2]
        name="Reference ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ "+row["name"]
        cam=camera(name,(0,0,0),(0,-1,0),max(w,h)/s)
        move_to(cam,col)
        M=np.eye(4);M[:3,:3]=NATIVE@r.T;M[:3,3]=NATIVE@center
        cam.matrix_world=Matrix(M)
        data=cam.data
        data.show_background_images=True
        image=bpy.data.images.load(str(src/(row["name"]+".png")),check_existing=True)
        layer=data.background_images.new()
        layer.image=image
        layer.alpha=.46
        layer.frame_method='FIT'
        layer.display_depth='BACK'
    col.hide_viewport=False


def adjust_studio(scene):
    scene.render.engine='CYCLES'
    scene.cycles.use_denoising=True
    scene.cycles.samples=24
    scene.cycles.use_adaptive_sampling=True
    scene.render.film_transparent=False
    scene.render.threads_mode='FIXED'
    scene.render.threads=5
    scene.render.resolution_x=900
    scene.render.resolution_y=900
    scene.render.resolution_percentage=100
    scene.view_settings.view_transform='AgX'
    scene.view_settings.look='AgX - Medium High Contrast'
    scene.view_settings.exposure=-.25
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.image_settings.color_depth='8'
    # The sequencer contains audio only. The camera image must remain the render source.
    scene.render.use_sequencer=False
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=="VIEW_3D":
                space=area.spaces.active
                space.region_3d.view_perspective="CAMERA"
                space.overlay.show_extras=False
                space.overlay.show_relationship_lines=False
                space.shading.color_type='TEXTURE'
                space.shading.light='STUDIO'
                space.shading.show_shadows=True


def save_scene(path):
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True)


def export_neutral(objects):
    bpy.ops.object.select_all(action='DESELECT')
    for ob in objects:ob.select_set(True)
    path=PRIVATE/"portrait.glb"
    temp=path.with_name("portrait.stage.glb")
    bpy.ops.export_scene.gltf(filepath=str(temp),export_format='GLB',use_selection=True,
                              export_animations=False,export_yup=True,export_normals=True,
                              export_vertex_color='MATERIAL',export_all_vertex_colors=True)
    temp.replace(path)


def build_head(args):
    scene=bpy.context.scene
    face=load(PRIVATE/"face/face.glb",group("Face ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ skin, eyes and mouth"))
    hair=load(PRIVATE/"hair/hair.glb",group("Hair ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ individually shaped locks"))
    export_neutral(face|hair)
    stage((0,-.005,.008),False)
    reference_cameras()
    adjust_studio(scene)
    save_scene(OUT/"Clay Head.blend")


def sound(scene,voice,frame):
    editor=scene.sequence_editor_create()
    strips=editor.strips if hasattr(editor,"strips") else editor.sequences
    clip=strips.new_sound("Instructor ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ recorded line",str(voice),1,frame)
    try:clip.sound.pack()
    except RuntimeError:pass
    scene.sync_mode='AUDIO_SYNC'
    scene.render.ffmpeg.audio_codec='AAC'


def build_full(args):
    scene=bpy.context.scene
    scene.render.fps=25
    cast=load(args.model,group("Instructor ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ G1 speaking rig"))
    rigs=[o for o in cast if o.type=='ARMATURE']
    if not rigs:raise ValueError("No imported G1 skeletal rig")
    scene.frame_start=0
    last=max((float(action.frame_range[1]) for action in bpy.data.actions),default=0)
    if last<5:raise ValueError("Speaking take contains no keyframes")
    scene.frame_end=round(last)
    sound(scene,args.voice,scene.frame_start)
    scene.frame_set(scene.frame_start)
    # Read the posed head origin from the imported G1 skeleton in Blender world coordinates.
    rig=rigs[0]
    from character.clay_portrait.studio_sources import clothing_cage,organize
    clothing_cage(PRIVATE,group("Garment construction Ã¢â‚¬Â¢ editable cage"),rig)
    organize(rig,scene,OUT/"mouth-validation.json")
    head=next((b for b in rig.pose.bones if b.name=="instructor_head"),None)
    if head is None:raise ValueError("Missing instructor_head joint on G1 rig")
    pivot=rig.matrix_world@head.head
    # Native sculpt sits 145 mm above and 25 mm in front of the simulated head mount.
    origin=np.array(pivot)+[0,-.025,.145]
    stage(origin,True)
    adjust_studio(scene)
    scene.frame_set(scene.frame_start)
    save_scene(args.output.resolve() if args.output else OUT/"Professor.blend")


def render(args):
    scene=bpy.context.scene
    adjust_studio(scene)
    scene.render.resolution_x,scene.render.resolution_y=args.size
    scene.cycles.samples=args.samples
    scene.render.threads=args.threads
    if args.frame is not None:scene.frame_set(args.frame)
    dest=(args.output or OUT).resolve()
    dest.mkdir(parents=True,exist_ok=True)
    for label in args.cameras:
        camera_object=bpy.data.objects[label]
        scene.camera=camera_object
        name=label.removeprefix("Reference ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ ").lower().replace(" ","-")
        scene.render.filepath=str(dest/(name+".png"))
        bpy.ops.render.render(write_still=True)


def cli():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("mode",choices=["head","full","render","audit"])
    parser.add_argument("--model",type=Path)
    parser.add_argument("--voice",type=Path,default=ROOT/"runs/phrasing-review/professor-feedback/voice.wav")
    parser.add_argument("--cameras",nargs="+",default=["Portrait"])
    parser.add_argument("--size",nargs=2,type=int,default=[768,768])
    parser.add_argument("--samples",type=int,default=20)
    parser.add_argument("--threads",type=int,default=5)
    parser.add_argument("--frame",type=int)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    OUT.mkdir(exist_ok=True,parents=True)
    if args.mode=="audit":
        from character.clay_portrait.studio_sources import audit
        audit(bpy.context.scene,OUT/"native-validation.json")
        return
    if args.mode=="render":
        render(args)
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if args.mode=="head":build_head(args)
    else:build_full(args)


if __name__=="__main__":
    cli()

