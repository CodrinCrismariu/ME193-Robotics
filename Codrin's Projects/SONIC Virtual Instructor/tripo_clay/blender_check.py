"""Run headless in Blender to independently import and render the saved glTF geometry."""
import bpy
import sys
import json
from pathlib import Path
from mathutils import Vector
files=sys.argv[sys.argv.index("--")+1:];source=Path(files[0]).resolve();dest=source.parent
bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=str(source))
meshes=[o for o in bpy.context.scene.objects if o.type=="MESH"]
points=[o.matrix_world@v.co for o in meshes for v in o.data.vertices]
lo=Vector(tuple(min(q[i] for q in points) for i in range(3)));hi=Vector(tuple(max(q[i] for q in points) for i in range(3)));center=(lo+hi)*.5
camdat=bpy.data.cameras.new("Inspection");cam=bpy.data.objects.new("Inspection",camdat);bpy.context.collection.objects.link(cam)
camdat.type="ORTHO";camdat.ortho_scale=(hi.z-lo.z)*1.18
cam.location=center+Vector((-.19,-2.8,.08));cam.rotation_euler=(center-cam.location).to_track_quat("-Z","Y").to_euler()
scene=bpy.context.scene;scene.camera=cam;scene.render.engine="BLENDER_WORKBENCH";scene.display.shading.color_type="TEXTURE" if "source-colored" in source.stem else "VERTEX";scene.display.shading.light="FLAT";scene.display.shading.background_type="WORLD"
scene.display.shading.show_backface_culling=True
scene.view_settings.view_transform="Standard"
scene.world=bpy.data.worlds.new("Inspection world");scene.world.color=(.025,.042,.045)
scene.render.resolution_x=640;scene.render.resolution_y=640;scene.render.resolution_percentage=100;scene.render.image_settings.file_format="PNG"
scene.render.filepath=str(dest/(source.stem+"-blender.png"));bpy.ops.render.render(write_still=True)
report=dict(blender=bpy.app.version_string,backface_culling=True,vertices=sum(len(o.data.vertices) for o in meshes),faces=sum(len(o.data.polygons) for o in meshes),color_attributes=[a.name for o in meshes for a in o.data.color_attributes],geometry_objects=len(meshes))
(dest/(source.stem+"-blender.json")).write_text(json.dumps(report,indent=2))
print(report)

