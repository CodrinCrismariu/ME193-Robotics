"""Reimport the written GLB and photograph it with the source scene's actual cameras and lights."""
import argparse
from pathlib import Path
import sys
import bpy


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("glb",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--frame",type=int,default=1)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:]);a.out.mkdir(parents=True,exist_ok=True)
    scene=bpy.context.scene
    for obj in list(scene.objects):
        if obj.name.startswith(("GEO-vincent_","PROXY-vincent_")):obj.hide_render=True
    bpy.ops.import_scene.gltf(filepath=str(a.glb.resolve()),import_pack_images=True)
    scene.frame_set(a.frame);scene.render.use_sequencer=False;scene.render.engine="CYCLES"
    scene.cycles.samples=12;scene.cycles.use_denoising=True
    scene.render.threads_mode="FIXED";scene.render.threads=3;scene.render.resolution_percentage=100
    scene.render.resolution_x=432;scene.render.resolution_y=500
    for name in ("Portrait","Reference front","Reference profile","Full character"):
        scene.camera=bpy.data.objects[name]
        scene.render.filepath=str((a.out/(name.lower().replace(" ","-")+".png")).resolve())
        bpy.ops.render.render(write_still=True)


if __name__=="__main__":main()
