"""Read the artist's original editable/deform rig, drivers and object structure."""
import bpy, sys, json
from pathlib import Path
from mathutils import Matrix
def v(x):
    try:return [round(float(y),5) for y in x]
    except (TypeError,ValueError):return str(x)
def prop(owner):
    return {str(k):x if isinstance(x,(int,float,str)) else v(x) for k,x in owner.items() if k!='_RNA_UI'}
def cons(c):
    return [c.name,c.type,getattr(getattr(c,'target',None),'name',''),getattr(c,'subtarget',''),round(float(c.influence),4)]
s=bpy.context.scene
out={'scene':s.name,'texts':{t.name:t.as_string() for t in bpy.data.texts},'objects':{}}
for o in s.objects:
    a={'type':o.type,'parent':o.parent.name if o.parent else None,'source':o.data.name if o.data else None}
    if o.type=='ARMATURE':
        a['matrix']=[v(x) for x in o.matrix_world]
        a['props']=prop(o)
        a['bones']={p.name:{'head':v(p.bone.head_local),'tail':v(p.bone.tail_local),'matrix':[v(x) for x in p.bone.matrix_local],'parent':p.parent.name if p.parent else None,'deform':p.bone.use_deform,'shape':p.custom_shape.name if p.custom_shape else None,'coll':[c.name for c in p.bone.collections],'props':prop(p),'loc_lock':list(p.lock_location),'rot_lock':list(p.lock_rotation),'rotmode':p.rotation_mode,'constraints':[cons(c) for c in p.constraints]} for p in o.pose.bones}
        a['drivers']=[(f.data_path,f.array_index,f.driver.expression,[(x.name,[((t.id.name if t.id else None),t.data_path,t.bone_target) for t in x.targets]) for x in f.driver.variables]) for f in o.animation_data.drivers] if o.animation_data else []
    if o.type=='MESH' and o.name.startswith('GEO'):
        a.update(verts=len(o.data.vertices), polys=len(o.data.polygons), groups=[g.name for g in o.vertex_groups],mods=[(m.name,m.type) for m in o.modifiers],keys=[k.name for k in o.data.shape_keys.key_blocks] if o.data.shape_keys else [])
    out['objects'][o.name]=a
path=Path(sys.argv[sys.argv.index('--')+1])
path.write_text(json.dumps(out),encoding='utf8')
print('native rig',path)
