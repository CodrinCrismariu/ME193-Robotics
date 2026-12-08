"""Mount the selected external generator result on the same face and G1 joints used during simulation."""
import json,os
from pathlib import Path
from xml.etree import ElementTree as ET
from motion.sonic import ASSETS
from character.external_likeness.source import colorspace_factor

BASE=ASSETS/"likeness/private/external-clay"


def candidate():
    source=os.environ.get("INSTRUCTOR_CLAY_SOURCE", "").lower()
    if source in ("legacy-texture-atlas", "atlas"):
        return None
    override=os.environ.get("INSTRUCTOR_EXTERNAL_CLAY")
    if override:
        folder=Path(override).resolve()
        if not (folder/"external.json").is_file():raise FileNotFoundError(folder/"external.json")
        return folder
    if source=="triposr":
        folder=BASE/"triposr-lip-continuity"
        if not (folder/"external.json").is_file():raise FileNotFoundError(folder/"external.json")
        return folder
    selection=BASE/"selected.json"
    if not selection.is_file():return None
    record=json.loads(selection.read_text(encoding="utf-8"));folder=(BASE/record["folder"]).resolve()
    if not folder.is_relative_to(BASE.resolve()) or not (folder/"external.json").is_file():
        raise FileNotFoundError("The selected external instructor assets are missing.")
    return folder


def mount(root,head,bodies,folder):
    from character.stylized.clay_mount import mount as attach_rig
    attach_rig(root,head,bodies)
    deform=root.find("deformable");asset=root.find("asset")
    old=deform.find("skin[@name='clay_reconstructed_head']")
    if old is not None:deform.remove(old)
    for key in ("texture[@name='clay_photo_atlas']","material[@name='clay_photo_skin']"):
        unused=asset.find(key)
        if unused is not None:asset.remove(unused)
    info=json.loads((folder/"external.json").read_text(encoding="utf-8"))
    drop=float(info.get("presentation_head_lowering_m",0.))
    if drop:
        position=[float(v) for v in head.get("pos").split()]
        position[2]-=drop
        head.set("pos"," ".join(f"{v:.8g}" for v in position))
    custom=root.find("custom")
    if custom is None:custom=ET.SubElement(root,"custom")
    ET.SubElement(custom,"numeric",name="external_generator_geometry",data="1")
    if info["appearance"]=="approved-views" or info.get("source_baked_appearance"):
        ET.SubElement(custom,"numeric",name="external_projected_appearance",data="1")
    for i,part in enumerate(info["surfaces"]+info.get("collar_support",[])):
        name=f"external_clay_{i:02d}" if i<len(info["surfaces"]) else "external_clay_neck"
        mat=name+"_material"
        factor=colorspace_factor(part["linear_rgba"])
        attrs=dict(name=mat,rgba=" ".join(f"{x:.7g}" for x in factor),specular=".055",shininess=".15",emission=".12")
        if part["texture"]:
            attrs["texture"]=name+"_color"
            ET.SubElement(asset,"texture",type="2d",name=attrs["texture"],file=str((folder/part["texture"]).resolve()))
        ET.SubElement(asset,"material",**attrs)
        ET.SubElement(deform,"skin",name=name,file=str((folder/(part["stem"]+".skn")).resolve()),material=mat,group="1")
    insert=info.get("oral_insert")
    if insert:
        for key,mesh,geom,color in (("interior","clay_oral","avatar_mouth",".20 .057 .062 1"),
                                    ("teeth","clay_teeth","clay_teeth",".76 .70 .60 1")):
            asset.find(f"mesh[@name='{mesh}']").set("file",str((folder/insert[key]).resolve()))
            head.find(f"geom[@name='{geom}']").set("rgba",color)
    if info.get("source_has_oral_geometry"):
        for g in list(head.findall("geom")):
            if g.get("name") in ("avatar_mouth","clay_teeth"):head.remove(g)
