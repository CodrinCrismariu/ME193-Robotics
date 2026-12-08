"""Record the native artist's facial control locations for registering clay pigment to Vincent's UVs."""
from pathlib import Path
import json
import bpy

p=Path(__file__).resolve().parents[1]/"assets/likeness/private/human-base/vincent/original"
rig=bpy.data.objects["RIG-Vincent"]
co={bone.name:[list(rig.matrix_world@bone.head_local),list(rig.matrix_world@bone.tail_local)] for bone in rig.data.bones}
(p/"control-positions.json").write_text(json.dumps(co),encoding="utf8")

