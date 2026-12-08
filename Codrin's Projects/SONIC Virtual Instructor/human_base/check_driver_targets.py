"""Inspect original BlenRig driver targets that Blender's migration cannot resolve automatically."""
from pathlib import Path
import bpy
import json

rig=bpy.data.objects["RIG-Vincent"];rows=[]
for fc in rig.animation_data.drivers:
    if fc.driver.is_valid:continue
    info=[]
    for var in fc.driver.variables:
        for t in var.targets:
            status=''
            if t.id and t.data_path:
                try:status=str(t.id.path_resolve(t.data_path))
                except ValueError:status='unresolved'
            info.append((var.name,var.type,t.id_type,t.id.name if t.id else None,t.bone_target,t.data_path,t.transform_type,t.transform_space,status))
    rows.append((fc.data_path,fc.array_index,fc.driver.expression,info))
(root:=Path(__file__).resolve().parents[1]/'assets/likeness/private/human-base/vincent'/'obsolete-drivers.json').write_text(json.dumps(rows,indent=2),encoding='utf8')

