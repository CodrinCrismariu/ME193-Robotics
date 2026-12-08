"""Mount the locally sculpted stop-motion interpretation on the display-only G1 skeleton."""
from functools import lru_cache
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
ASSET_DIR=ROOT/"assets/likeness/private/stylized"


def values(v):
    return " ".join(f"{float(x):.7f}" for x in v)


def articulated(parent,name,pivot,joints=()):
    body=ET.SubElement(parent,"body",name=name,pos=values(pivot))
    ET.SubElement(body,"inertial",pos="0 0 0",mass=".00025",diaginertia=".000001 .000001 .000001")
    for joint,axis,lo,hi in joints:
        ET.SubElement(body,"joint",name=joint,type="hinge",axis=values(axis),range=values([lo,hi]))
    return body


def mount(root,head,bodies=None):
    import os
    selected=os.environ.get("INSTRUCTOR_CLAY_CANDIDATE")
    reconstructed=(ASSET_DIR/"image-reconstruction/reconstruction.json").is_file()
    if selected=="1" or (selected is None and reconstructed):
        from character.stylized.clay_mount import mount as mount_reconstruction
        return mount_reconstruction(root,head,bodies)
    meta_path=ASSET_DIR/"character.json"
    if not meta_path.is_file():
        raise FileNotFoundError("Build the fitted animated character with python -m character.stylized.build.")
    meta=json.loads(meta_path.read_text(encoding="utf-8"))
    anchors={k:np.array(v) for k,v in meta["anchors"].items()}
    for old in list(head.findall("geom")):
        head.remove(old)
    # Use diffuse studio lighting across the raised features and fine silver strands.
    for lamp in root.findall("worldbody/light"):
        lamp.set("castshadow","false")
    asset=root.find("asset")
    deform=root.find("deformable")
    if deform is None:
        deform=ET.SubElement(root,"deformable")
    ET.SubElement(asset,"texture",type="2d",name="sculpt_face_pigment",file=str(ASSET_DIR/"clay.png"))
    ET.SubElement(asset,"material",name="sculpt_face_clay",texture="sculpt_face_pigment",specular=".105",shininess=".15",emission=".085")
    ET.SubElement(deform,"skin",name="sculpt_facial_surface",file=str(ASSET_DIR/"character-face.skn"),material="sculpt_face_clay",group="1")
    ET.SubElement(head,"body",name="stylized_facial_rig")
    parts={"head":head,
           "jaw":articulated(head,"instructor_jaw",anchors["jaw"],[("instructor_speech_jaw",[0,1,0],0,.31)])}
    for side in ("left","right"):
        for feature,axes in (("brow",(("height",[0,0,1],-.006,.009),)),
                             ("corner",(("height",[0,0,1],-.004,.005),("span",[0,1,0],-.005,.005)))):
            key=feature+"_"+side
            parts[key]=articulated(head,"sculpt_"+key,anchors[key])
            for axis_name,axis,lo,hi in axes:
                ET.SubElement(parts[key],"joint",name="sculpt_"+key+"_"+axis_name,
                              type="slide",axis=values(axis),range=values([lo,hi]))
        key="eye_"+side
        parts[key]=articulated(head,"sculpt_"+key,anchors[key],[
            ("sculpt_gaze_yaw_"+side,[0,0,1],-.36,.36),
            ("sculpt_gaze_pitch_"+side,[0,1,0],-.28,.28)])
        for lid,low,high in (("upper",0,.88),("lower",-.32,0)):
            key=lid+"_"+side
            parts[key]=articulated(head,"sculpt_"+key,anchors[key],[("sculpt_blink_"+key,[0,1,0],low,high)])
    for desc in meta["parts"]:
        name=desc["name"];key=desc["bone"]
        mesh="sculpt_mesh_"+name; material="sculpt_mat_"+name
        ET.SubElement(asset,"mesh",name=mesh,file=str(ASSET_DIR/(name+".obj")))
        ET.SubElement(asset,"material",name=material,rgba=values(desc["rgba"]),specular=str(desc["shine"]),
                      shininess=str(desc["gloss"]),emission=".065")
        ET.SubElement(parts[key],"geom",name="avatar_mouth" if name=="avatar_mouth" else "sculpt_"+name,
                      type="mesh",mesh=mesh,material=material,pos=values(-anchors.get(key,np.zeros(3))),
                      density="0",contype="0",conaffinity="0",group="1")
    if bodies:
        for skin in list(deform.findall("skin")):
            if skin.get("name")=="throat_and_collar":
                deform.remove(skin)
                continue
            if skin.get("name")=="forearm_skin":
                skin.set("rgba",".84 .595 .447 1")
        for side in ("left","right"):
            for item in root.iter("body"):
                if item.get("name","").startswith("instructor_"+side+"_"):
                    for geom in item.findall("geom"):
                        if geom.get("group")=="1" and geom.get("rgba"):
                            geom.set("rgba",".84 .595 .447 1")
        for mat in asset.findall("material"):
            colors={"blue_shirt_fabric":".94 .91 .98 1","blue_collar_fabric":".90 .88 .98 1",
                    "denim_fabric":".89 .87 .91 1","office_shoes_fabric":".91 .79 .68 1"}
            if mat.get("name") in colors:
                mat.set("rgba",colors[mat.get("name")])
                mat.set("specular",".035")


def speech(model,data,amount):
    opening=float(np.clip(amount,0,1))
    index=model.jnt_qposadr[model.joint("instructor_speech_jaw").id]
    data.qpos[index]=.175*opening
    eyes(model,data)


def eyes(model,data,blink=(0.,0.),gaze=(0.,0.)):
    """Drive the sculpt's real lid/eye joints from normalized left/right blinks and gaze in radians."""
    portrait=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_NUMERIC,"portrait_lid_travel")
    fitted_lids=model.numeric_data[model.numeric_adr[portrait]:model.numeric_adr[portrait]+4] if portrait>=0 else None
    reconstructed=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SKIN,"clay_reconstructed_head")>=0
    for k,(side,amount) in enumerate(zip(("left","right"),blink)):
        base=0. if reconstructed or fitted_lids is not None else (.095 if side=="left" else .145)
        closed=base+(1.-base)*float(np.clip(amount,0,1))
        upper,lower=fitted_lids[k*2:k*2+2] if fitted_lids is not None else (.74,-.21)
        for part,value in (("blink_upper_",upper*closed),("blink_lower_",lower*closed),
                           ("gaze_yaw_",gaze[0]),("gaze_pitch_",gaze[1])):
            j=model.joint("sculpt_"+part+side).id
            data.qpos[model.jnt_qposadr[j]]=np.clip(value,*model.jnt_range[j])
