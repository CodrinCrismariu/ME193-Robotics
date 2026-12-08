"""Photograph a fixed pose under fixed lights while the studio camera circles the actual rig."""
import argparse
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from character.clay_portrait.studio import OUT,adjust_studio,camera


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--frames",type=int,default=72)
    ap.add_argument("--width",type=int,default=560)
    ap.add_argument("--samples",type=int,default=10)
    ap.add_argument("--pose",type=int,default=4)
    ap.add_argument("--threads",type=int,default=4)
    args=ap.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    scene=bpy.context.scene
    scene.frame_set(args.pose)
    adjust_studio(scene)
    scene.cycles.samples=args.samples;scene.render.threads=args.threads
    scene.render.resolution_x=args.width
    scene.render.resolution_y=round(args.width*1.18)
    scene.render.resolution_y+=scene.render.resolution_y%2
    floor=bpy.data.objects.get("Studio cyclorama")
    if floor is not None:floor.hide_render=True
    # A seamless radial studio keeps the view consistent even behind the subject.
    profiles=[(0.03,-.014),(2.95,-.014)]
    a=np.linspace(0,np.pi/2,16)[1:]
    profiles.extend(zip(2.95+.9*np.sin(a),-.014+.9*(1-np.cos(a))))
    profiles.append((3.85,4.))
    angles=np.arange(128)*np.pi/64
    co=[(r*np.sin(t),r*np.cos(t),z) for r,z in profiles for t in angles]
    quads=[(i*128+j,i*128+(j+1)%128,(i+1)*128+(j+1)%128,(i+1)*128+j)
           for i in range(len(profiles)-1) for j in range(128)]
    mesh=bpy.data.meshes.new("Circular sweep");mesh.from_pydata(co,[],quads);mesh.update()
    for poly in mesh.polygons:poly.use_smooth=True
    stage=bpy.data.objects.new("Turntable floor",mesh);scene.collection.objects.link(stage)
    if floor is not None:stage.data.materials.append(floor.data.materials[0])
    # Both the ground and the figure have fixed positions. Only the camera moves.
    cam=camera("Turntable",(0,-2.7,.9),(0,0,.68),1.54);scene.camera=cam
    dest=OUT/"turntable-frames";dest.mkdir(exist_ok=True)
    for i in range(args.frames):
        angle=np.deg2rad(-24+360*i/args.frames)
        target=Vector((0,-.01,.684))
        cam.location=target+Vector((2.65*np.sin(angle),-2.65*np.cos(angle),.15))
        cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
        scene.render.filepath=str(dest/f"{i:04}.png")
        bpy.ops.render.render(write_still=True)


if __name__=="__main__":main()

