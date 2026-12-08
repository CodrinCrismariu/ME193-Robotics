"""Independently import the final GLBs into Cycles and light the physical clay undercuts."""
import argparse
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


ROOT=Path(__file__).resolve().parents[2]
PRIVATE=ROOT/"assets/likeness/private/clay-portrait"


def main():
    from character.clay_portrait.studio import area,group,load,stage
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hair",type=Path,default=PRIVATE/"hair"/"hair.glb")
    parser.add_argument("--output",type=Path,default=PRIVATE/"hair"/"cycles")
    opt=parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    opt.output.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    load(PRIVATE/"face"/"face.glb",group("Facial sculpture"))
    load(opt.hair,group("Hair sculpture"))
    # Imported glTF +Y up / +Z front becomes Blender +Z up / -Y front.
    focus=Vector((0,.039,.026))
    stage(focus,False)
    for light in bpy.data.lights:
        if light.name.startswith("Hair"):
            light.energy=7.0
    camera=bpy.data.cameras.new("Sculptural inspection")
    camera.type="ORTHO";camera.ortho_scale=.299
    cam=bpy.data.objects.new(camera.name,camera);scene.collection.objects.link(cam);scene.camera=cam
    scene.render.engine="CYCLES";scene.cycles.samples=20;scene.cycles.use_denoising=True
    scene.render.threads_mode="FIXED";scene.render.threads=3
    scene.render.resolution_x=488;scene.render.resolution_y=560;scene.render.resolution_percentage=100
    scene.render.film_transparent=False
    scene.render.image_settings.file_format="PNG";scene.render.image_settings.color_mode="RGB"
    scene.view_settings.view_transform="AgX";scene.view_settings.look="AgX - Medium High Contrast"
    scene.view_settings.exposure=-.52
    for name,yaw,pitch in (("front",0,3),("three-quarter",-34,4),("profile",-88,4),("rear",178,12),("crown",32,37)):
        y,p=math.radians(yaw),math.radians(pitch)
        ray=Vector((math.sin(y)*math.cos(p),-math.cos(y)*math.cos(p),math.sin(p)))
        cam.location=focus+.82*ray
        cam.rotation_euler=(-ray).to_track_quat("-Z","Y").to_euler()
        scene.render.filepath=str((opt.output/(name+".png")).resolve())
        bpy.ops.render.render(write_still=True)
    # In the raking pass, all hair shares one pigment. The light alone reveals the lock layering.
    clay=bpy.data.materials.new("Uniform matte clay for raking light");clay.use_nodes=True
    shader=clay.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value=(.43,.37,.30,1);shader.inputs["Roughness"].default_value=.91
    for ob in group("Hair sculpture").objects:
        if ob.type=="MESH":
            ob.data.materials.clear();ob.data.materials.append(clay)
    for light in bpy.data.lights:
        light.energy=0.
    area("Grazing softbox",(-.38,-.09,.28),focus,9,.19,(1,.96,.88))
    area("Grazing fill",(.24,-.45,.12),focus,2.3,.38,(.87,.90,1.))
    ray=Vector((-.42,-.89,.18)).normalized();cam.location=focus+.82*ray;cam.rotation_euler=(-ray).to_track_quat("-Z","Y").to_euler()
    scene.render.filepath=str((opt.output/"raking.png").resolve());bpy.ops.render.render(write_still=True)
    print("Saved six real Cycles renders in",opt.output,flush=True)


if __name__=="__main__":
    sys.path.insert(0,str(ROOT))
    main()
