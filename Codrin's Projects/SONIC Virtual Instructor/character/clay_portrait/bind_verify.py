"""Cross-check the source sculpt's geometry, pigments, speaking bones and WAV after full-body export."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import mujoco
from character.avatar import display_model
from character.clay_portrait.bind import RIG,ROOT as PORTRAIT,rig_info
from character.clay_portrait.bind_source import read_glb
from character.export_instructor import AXES
from make_model_viewer import glb_info
from motion.sonic import ROOT
from character.stylized.sculpt import robot


def run(file,out):
    rec=rig_info();parts={}
    for tag in ("face","hair"):
        for p in read_glb(PORTRAIT/tag/(tag+".glb")):parts[tag,p.name]=p
    compiled={s.name:s for s in read_glb(file)}
    model=display_model(True,style="animated");rest=mujoco.MjData(model);mujoco.mj_forward(model,rest)
    h=model.body("instructor_head").id;errors=[];col_error=0;tx_count=0;ntriangles=0;ncolor=0
    for entry in rec["parts"]:
        src=parts[entry["region"],entry["source_node"]];mesh=compiled[entry["name"]]
        expected=(robot(src.vertices)@rest.xmat[h].reshape(3,3).T+rest.xpos[h])@AXES.T
        errors.append(float(1000*np.linalg.norm(expected-mesh.vertices,axis=1).max()))
        if not np.array_equal(src.faces,mesh.faces):raise ValueError("Source face indices changed: "+entry["name"])
        ntriangles+=len(src.faces)
        if src.colors is not None:
            col_error=max(col_error,float(np.abs(src.colors-mesh.colors).max()));ncolor+=len(src.colors)
        if src.texture is not None:
            if src.texture!=mesh.texture or not np.array_equal(src.uv,mesh.uv):
                raise ValueError("Source pigment bytes or UVs changed: "+entry["name"])
            tx_count+=1
    d=glb_info(file);anim=d["animations"][0]
    channels={d["nodes"][q["target"]["node"]]["name"]+":"+q["target"]["path"] for q in anim["channels"]}
    soft=sorted(k for k in channels if k.startswith("portrait_lip_"))
    if len(soft)!=12:raise ValueError(f"Missing a translation or roll on a soft lip bone: {soft}")
    bound=set(m["name"] for m in d["meshes"])
    for k in ["left_arm_and_articulated_hand","right_arm_and_articulated_hand","neck_to_clavicles","tailored_pique_polo"]:
        if k not in bound:raise ValueError("Missing full-body part: "+k)
    if max(errors)>.0003 or col_error>1.e-6:raise ValueError(f"Unexpected source deviation {max(errors)}, {col_error}")
    wave=(ROOT/"runs/phrasing-review/professor-feedback/voice.wav").read_bytes()
    track=d["asset"]["extras"]["speech"]
    if hashlib.sha256(wave).hexdigest()!=track["sha256"]:raise ValueError("Embedded recording digest differs")
    result=dict(source_nodes=len(parts),preserved_triangles=ntriangles,original_triangle_indices_identical=True,
                max_source_vertex_position_difference_mm=max(errors),source_textured_surfaces_checked=tx_count,
                original_base_color_png_bytes_and_uv_identical=True,linear_color_vertices=ncolor,maximum_vertex_pigment_difference=col_error,
                moving_lip_channels=soft,glb_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                source_face_sha256=rec["geometry_sources"]["face"],source_hair_sha256=rec["geometry_sources"]["hair"],
                audio_sha256=track["sha256"],keyframes=d["accessors"][anim["samplers"][0]["input"]]["count"])
    out.write_text(json.dumps(result,indent=2),encoding="utf8");print(result,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    base=ROOT/"runs/phrasing-review/clay-portrait"
    p.add_argument("--glb",type=Path,default=base/"instructor.glb");p.add_argument("--out",type=Path,default=base/"portable-verification.json")
    a=p.parse_args();os.environ["INSTRUCTOR_CLAY_SOURCE"]="clay-portrait";run(a.glb,a.out)
