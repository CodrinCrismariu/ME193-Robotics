"""Mount the independent multiview, full-color reconstruction on the speech/face rig."""
import json
import xml.etree.ElementTree as ET
import numpy as np
from character.stylized.clay_views import CANDIDATE
from character.stylized.character import articulated,values

def mount(root,head,bodies=None):
    info=json.loads((CANDIDATE/"reconstruction.json").read_text())
    a={k:np.asarray(v) for k,v in info["anchors"].items()}
    for g in head.findall("geom"):head.remove(g)
    for lamp in root.findall("worldbody/light"):lamp.set("castshadow","false")
    asset=root.find("asset");deform=root.find("deformable")
    if deform is None:deform=ET.SubElement(root,"deformable")
    filler=deform.find("skin[@name='throat_and_collar']")
    if filler is not None:deform.remove(filler)
    ET.SubElement(asset,"texture",name="clay_photo_atlas",type="2d",file=str(CANDIDATE/"clay-color.png"))
    ET.SubElement(asset,"material",name="clay_photo_skin",texture="clay_photo_atlas",specular=".035",shininess=".11",emission=".225")
    ET.SubElement(deform,"skin",name="clay_reconstructed_head",file=str(CANDIDATE/"clay-head.skn"),group="1",material="clay_photo_skin")
    ET.SubElement(head,"body",name="stylized_facial_rig")
    articulated(head,"instructor_jaw",a["jaw"],[("instructor_speech_jaw",[0,1,0],0,.31)])
    for side in ("left","right"):
        key="eye_"+side
        articulated(head,"sculpt_"+key,a[key],[( "sculpt_gaze_yaw_"+side,[0,0,1],-.36,.36),("sculpt_gaze_pitch_"+side,[0,1,0],-.28,.28)])
        for key,lo,hi in (("upper_"+side,0,.88),("lower_"+side,-.32,0)):
            articulated(head,"sculpt_"+key,a[key],[("sculpt_blink_"+key,[0,1,0],lo,hi)])
        for feature,axes in (("brow",(("height",[0,0,1],-.006,.009),)),("corner",(("height",[0,0,1],-.004,.005),("span",[0,1,0],-.005,.005)))):
            key=feature+"_"+side
            b=articulated(head,"sculpt_"+key,a[key])
            for label,axis,lo,hi in axes:
                ET.SubElement(b,"joint",name="sculpt_"+key+"_"+label,type="slide",axis=values(axis),range=values([lo,hi]))
    for mesh,name,rgba in (("oral","avatar_mouth",".185 .073 .067 1"),("teeth","clay_teeth",".79 .70 .57 1")):
        ET.SubElement(asset,"mesh",name="clay_"+mesh,file=str(CANDIDATE/(mesh+".obj")))
        ET.SubElement(head,"geom",name=name,mesh="clay_"+mesh,type="mesh",group="1",rgba=rgba,contype="0",conaffinity="0",density="0")

