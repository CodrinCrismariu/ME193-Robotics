"""Edit and photograph the intact Blender Studio Vincent character, with its original rig and weights."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector


ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"runs/phrasing-review/human-base"
ART=ROOT/"assets/likeness/private/human-base/vincent"
SRC=ROOT/"assets/likeness/private/human-base/donors/studio/vincent/vincent.blend"
STAGE="Professor portrait studio"


def area(col,name,loc,at,power,diameter,color):
    light=bpy.data.lights.new(name,'AREA')
    light.energy=power;light.shape='DISK';light.size=diameter;light.color=color
    ob=bpy.data.objects.new(name,light);col.objects.link(ob);ob.location=loc
    ob.rotation_euler=(Vector(at)-ob.location).to_track_quat('-Z','Y').to_euler()


def cam(col,name,focus,yaw,elevation,span):
    d=bpy.data.cameras.new(name);d.type="ORTHO";d.ortho_scale=span;d.clip_start=.01;d.display_size=.06
    o=bpy.data.objects.new(name,d);col.objects.link(o)
    y,e=np.deg2rad([yaw,elevation])
    o.location=Vector(focus)+Vector((math.sin(y)*math.cos(e),-math.cos(y)*math.cos(e),math.sin(e)))*2.55
    o.rotation_euler=(Vector(focus)-o.location).to_track_quat('-Z','Y').to_euler()
    return o


def setup():
    s=bpy.context.scene
    if STAGE in bpy.data.collections:return
    for o in list(s.objects):
        if o.type in ("LIGHT","CAMERA") or o.name=="Background":o.hide_render=True
    col=bpy.data.collections.new(STAGE);s.collection.children.link(col)
    if s.world:s.world=s.world.copy()
    else:s.world=bpy.data.worlds.new('Studio ambient')
    world=s.world;world.use_nodes=True
    tree=world.node_tree
    tree.nodes.clear()
    env=tree.nodes.new('ShaderNodeBackground');env.inputs[0].default_value=(.51,.56,.61,1);env.inputs[1].default_value=.17
    back=tree.nodes.new('ShaderNodeBackground');back.inputs[0].default_value=(.06,.11,.118,1);back.inputs[1].default_value=.60
    ray=tree.nodes.new('ShaderNodeLightPath')
    mix=tree.nodes.new('ShaderNodeMixShader')
    tree.links.new(ray.outputs["Is Camera Ray"],mix.inputs[0]);tree.links.new(env.outputs[0],mix.inputs[1]);tree.links.new(back.outputs[0],mix.inputs[2])
    end=tree.nodes.new('ShaderNodeOutputWorld');tree.links.new(mix.outputs[0],end.inputs[0])
    subject=(0,-.045,1.37)
    area(col,"Window • portrait key",(-.74,-1.05,2.13),subject,68,.90,(1,.92,.84))
    area(col,"Cream bounce",(.85,-.82,1.51),subject,20.,.78,(.85,.92,1))
    area(col,"Hair • soft rim",(.51,.38,2.04),(0,0,1.50),45.,.66,(1,.95,.83))
    area(col,"Full length fill",(-.80,-.76,.96),(0,0,.72),11.,1.,(.82,.88,1.))
    area(col,"Eye catchlight",(.12,-1.02,1.72),(0,0,1.52),1.45,.145,(1,.98,.95))
    ys=[(-4.,-.009),(.83,-.009)]
    for t in np.linspace(0,np.pi/2,19)[1:]:ys.append((.83+1.4*np.sin(t),-.009+1.4*(1-np.cos(t))))
    ys.append((2.23,5.))
    verts=[(x,y,z) for y,z in ys for x in (-8.,8.)]
    faces=[(2*i,2*i+1,2*i+3,2*i+2) for i in range(len(ys)-1)]
    m=bpy.data.meshes.new('Seamless paper');m.from_pydata(verts,[],faces);m.update()
    for row in m.polygons:row.use_smooth=True
    floor=bpy.data.objects.new('Studio sweep',m);col.objects.link(floor)
    mat=bpy.data.materials.new('Blue grey photo paper');mat.use_nodes=True
    sh=mat.node_tree.nodes.get('Principled BSDF')
    sh.inputs['Base Color'].default_value=(.103,.166,.173,1);sh.inputs['Roughness'].default_value=.89
    mat.diffuse_color=(.103,.166,.173,1);m.materials.append(mat)
    cameras=[('Portrait',(0,-.063,1.462),-22,3,.640),('Reference front',(0,-.067,1.482),0,2,.593),
             ('Reference profile',(0,-.052,1.475),-85,2,.622),('Hair and collar',(0,-.045,1.426),148,6,.690),
             ('Full character',(0,-.030,.857),-13,4,1.915),('Teaching',(0,-.032,1.223),-14,3,1.12)]
    for name,target,ang,alt,fov in cameras:cam(col,name,target,ang,alt,fov)
    s.camera=bpy.data.objects['Full character']
    s.render.engine='CYCLES';s.cycles.use_denoising=True;s.cycles.samples=30
    s.render.threads_mode='FIXED';s.render.threads=4
    s.render.film_transparent=False;s.render.use_sequencer=False;s.render.use_compositing=False
    s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast';s.view_settings.exposure=-.30
    s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB'
    s.render.resolution_percentage=100
    s.render.resolution_x=800;s.render.resolution_y=900
    s.unit_settings.system='METRIC'
    for screen in bpy.data.screens:
        for region in screen.areas:
            if region.type=='VIEW_3D':
                view=region.spaces.active;view.region_3d.view_perspective='CAMERA'
                view.overlay.show_overlays=False;view.shading.type='SOLID';view.shading.color_type='TEXTURE'


def archive_maps():
    art=ART/"original";art.mkdir(parents=True,exist_ok=True)
    for img in bpy.data.images:
        if img.packed_file:
            (art/(Path(img.name).stem+'.png')).write_bytes(img.packed_file.data)
    for key in ('head','hair','body'):
        obj=bpy.data.objects['GEO-vincent_'+key];mesh=obj.data;mesh.calc_loop_triangles()
        xyz=np.array([v.co[:] for v in mesh.vertices]);M=np.array(obj.matrix_world);xyz=xyz@M[:3,:3].T+M[:3,3]
        loop=np.array([t.loops[:] for t in mesh.loop_triangles])
        uv=np.array([v.uv[:] for v in mesh.uv_layers.active.data])
        np.savez_compressed(art/(key+'-uv.npz'),xyz=xyz,tri=[t.vertices[:] for t in mesh.loop_triangles],
             uv=uv[loop],material_index=[t.material_index for t in mesh.loop_triangles],
             slots=[slot.material.name if slot.material else "" for slot in obj.material_slots])


def side_window(scene):
    """Modeling light for the portrait. The original and edited comparison uses the even studio lights."""
    scene.view_settings.exposure = -.79
    powers = {"Window • portrait key": 63., "Cream bounce": 6., "Hair • soft rim": 30.,
              "Full length fill": 6.5, "Eye catchlight": 1.25}
    for name, energy in powers.items():
        bpy.data.lights[name].energy = energy
    key = bpy.data.objects["Window • portrait key"]
    key.location = (-.87, -.83, 2.11)
    key.rotation_euler = (Vector((0, -.045, 1.40)) - key.location).to_track_quat('-Z', 'Y').to_euler()
    key.data.size = .67
    ambient = scene.world.node_tree.nodes.get("Background")
    if ambient:
        ambient.inputs["Strength"].default_value = .12


def draw(args):
    s=bpy.context.scene;setup()
    if args.lighting == "side-window": side_window(s)
    if args.frame is not None:s.frame_set(args.frame)
    s.render.resolution_x,s.render.resolution_y=args.size;s.cycles.samples=args.samples;s.render.threads=args.threads
    target=(args.out or OUT/"studio").resolve();target.mkdir(parents=True,exist_ok=True)
    for name in args.views:
        s.camera=bpy.data.objects[name]
        s.render.filepath=str(target/(name.lower().replace(' ','-')+'.png'));bpy.ops.render.render(write_still=True)


def save(path):
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('mode',choices=['source','look','edit','render'])
    p.add_argument('--out',type=Path);p.add_argument('--views',nargs='+',default=['Portrait','Full character'])
    p.add_argument('--size',type=int,nargs=2,default=(640,750));p.add_argument('--samples',type=int,default=18)
    p.add_argument('--lighting',choices=['studio','side-window'],default='studio')
    p.add_argument('--threads',type=int,default=4);p.add_argument('--frame',type=int)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    OUT.mkdir(parents=True,exist_ok=True);ART.mkdir(parents=True,exist_ok=True)
    if a.mode=='render':draw(a);return
    if Path(bpy.data.filepath).name.lower()!='vincent.blend':raise ValueError("Start this edit from Blender Studio's original Vincent file")
    archive_maps()
    setup()
    if a.mode=='source':
        save(OUT/'Vincent-source-stage.blend');return
    if a.mode=='edit':
        from character.human_base.sculpt_vincent import apply as sculpt
        sculpt()
    from character.human_base.materials import apply as finish
    finish()
    if a.mode=='edit':save(OUT/'Vincent-professor-neutral.blend')
    else:save(ART/'look-dev.blend')


if __name__=='__main__':main()

