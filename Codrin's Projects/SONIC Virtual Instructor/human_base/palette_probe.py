import json
from pathlib import Path
import bpy

out=Path(__file__).resolve().parents[1]/"assets/likeness/private/human-base/vincent"
result={}
for name in ("vincent_eyeball","vincent_shirt","vincent_shirt.001","vincent_skin","vincent_hair","vincent_pants"):
    m=bpy.data.materials[name];vals={}
    for node in m.node_tree.nodes:
        if node.type=="VALTORGB":vals[node.name]=[(e.position,list(e.color)) for e in node.color_ramp.elements]
        if node.type=="MIX":
            vals[node.name]=[(i,x.name,list(x.default_value) if hasattr(x.default_value,'__len__') else x.default_value,x.is_linked) for i,x in enumerate(node.inputs) if hasattr(x,'default_value')] + [node.blend_type]
        if node.type=='BSDF_DIFFUSE':vals[node.name]=list(node.inputs['Color'].default_value)
    result[name]=vals
(out/'original-palettes.json').write_text(json.dumps(result,indent=2),encoding="utf8")

