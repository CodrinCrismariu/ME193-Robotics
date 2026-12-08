"""Import the actual face GLB into Blender and render the registered design views under soft area lights."""
import sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Vector

args=sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
root=Path(__file__).resolve().parents[2];folder=root/"assets/likeness/private/clay-portrait/face"
use_hair="--hair" in args
scene=bpy.context.scene;bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene
src=folder/"face.glb";bpy.ops.import_scene.gltf(filepath=str(src))
if use_hair:bpy.ops.import_scene.gltf(filepath=str(folder.parent/"hair/hair.glb"))
native=np.array([[1,0,0],[0,0,-1],[0,1,0]],float)
def v(point):return Vector(native@np.asarray(point))
def area(name,pos,energy,size,color):
    data=bpy.data.lights.new(name,"AREA");data.energy=energy;data.shape="DISK";data.size=size;data.color=color
    obj=bpy.data.objects.new(name,data);scene.collection.objects.link(obj);obj.location=v(pos)
    obj.rotation_euler=(v((0,.015,.015))-obj.location).to_track_quat('-Z','Y').to_euler()
area("Large neutral key",(-.35,.45,.36),15.0,.36,(1.,.93,.84))
area("Studio fill",(.39,.13,.39),2.75,.43,(.86,.91,1.))
area("Back edge",(.13,.38,-.31),10.0,.31,(.98,.89,.76))
world=bpy.data.worlds.new("Studio wrap");world.use_nodes=True
world.node_tree.nodes.get("Background").inputs["Color"].default_value=(.51,.55,.54,1)
world.node_tree.nodes.get("Background").inputs["Strength"].default_value=.17
scene.world=world;scene.render.engine="CYCLES";scene.cycles.samples=20;scene.cycles.use_denoising=True
scene.cycles.use_adaptive_sampling=True;scene.render.threads_mode="FIXED";scene.render.threads=2
scene.view_settings.view_transform="AgX";scene.view_settings.look='AgX - Medium High Contrast'
scene.view_settings.exposure=-.34
scene.render.film_transparent=True;scene.render.resolution_x=480;scene.render.resolution_y=819
scene.render.resolution_percentage=100;scene.render.image_settings.file_format="PNG";scene.render.image_settings.color_mode="RGBA"
camera=bpy.data.cameras.new("Photographic registration");obj=bpy.data.objects.new("Photo camera",camera);scene.collection.objects.link(obj)
camera.type="ORTHO";camera.sensor_fit="VERTICAL";scene.camera=obj;data=np.load(folder/"fit-camera-prior.npz")
output=folder/("blender-with-hair" if use_hair else "blender-neutral");output.mkdir(exist_ok=True)
for name in ("clay-reverse-0","clay-reverse-1","clay-reverse-2"):
    i=list(data["names"]).index(name);R=data["R"][i];s=data["scale"][i];shift=data["shift"][i]
    center=(240.-shift[0])/s*R[0]+(shift[1]-409.5)/s*R[1]+1.2*R[2]
    M=np.eye(4);M[:3,:3]=native@R.T;M[:3,3]=native@center
    obj.matrix_world=Matrix(M);camera.ortho_scale=819/s
    scene.render.filepath=str(output/(name+".png"));bpy.ops.render.render(write_still=True)
print("Rendered",output,flush=True)

