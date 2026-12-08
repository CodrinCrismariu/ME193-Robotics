"""Dress the render-only G1 and mount the locally reconstructed instructor if available."""
from xml.etree import ElementTree as ET
import os
import mujoco
import numpy as np
from motion.sonic import ASSETS
from character.avatar_rig import attach_hand,attach_head,coordinates,moving_body

COAT=".08 .44 .43 1"
SHIRT=".94 .92 .78 1"
PANTS=".16 .20 .27 1"
SHOES=".12 .13 .16 1"
SKIN=".77 .48 .32 1"
HAIR=".18 .13 .12 1"
FRAME=".085 .10 .13 1"
IRIS=".12 .13 .13 1"


FITTED=ASSETS/"likeness/private/fitted"
PHOTOGRAPHIC=ASSETS/"likeness/private/photographic-backup"
CLAY_PORTRAIT=ASSETS/"likeness/private/clay-portrait"


def clay_portrait_selected():
    source=os.environ.get("INSTRUCTOR_CLAY_SOURCE","").strip().lower()
    if source:
        return source=="clay-portrait"
    if os.environ.get("INSTRUCTOR_EXTERNAL_CLAY"):
        return False
    return (CLAY_PORTRAIT/"selected.json").is_file() and (CLAY_PORTRAIT/"rig/rig.json").is_file()


def mount_likeness(root,head,folder=None):
    """Attach an interviewer-derived, photographically textured, skinned mesh to the display rig."""
    if folder is None:
        folder=PHOTOGRAPHIC if (PHOTOGRAPHIC/"head.skn").is_file() else FITTED
    for geom in list(head.findall("geom")):
        head.remove(geom)
    with np.load(folder/"head-rig.npz",allow_pickle=False) as meta:
        pivot=meta["pivot"]
        has_fitted_throat="torso" in meta.files
        baked_photo="baked_photo" in meta.files and bool(meta["baked_photo"])
    if baked_photo:
        custom=root.find("custom")
        if custom is None:
            custom=ET.SubElement(root,"custom")
        ET.SubElement(custom,"numeric",name="photographic_head_appearance",data="1")
    asset=root.find("asset")
    ET.SubElement(asset,"texture",type="2d",name="instructor_portrait",file=str((folder/"head-color.png").resolve()))
    ET.SubElement(asset,"material",name="instructor_skin",texture="instructor_portrait",specular=".05",shininess=".12",
                  emission=".17",reflectance="0")
    deform=root.find("deformable")
    if deform is None:
        deform=ET.SubElement(root,"deformable")
    if has_fitted_throat:
        collar = deform.find("skin[@name='throat_and_collar']")
        if collar is not None:
            deform.remove(collar)
    ET.SubElement(deform,"skin",name="instructor_likeness",file=str((folder/"head.skn").resolve()),material="instructor_skin",group="1")
    jaw=moving_body(head,"instructor_jaw",coordinates(pivot))
    ET.SubElement(jaw,"joint",type="hinge",axis="0 1 0",range="0 .26",name="instructor_speech_jaw")
    ET.SubElement(asset,"texture",type="2d",name="instructor_oral_photo",file=str((folder/"mouth-color.png").resolve()))
    ET.SubElement(asset,"material",name="instructor_oral",texture="instructor_oral_photo",specular="0",emission=".12")
    ET.SubElement(asset,"mesh",name="instructor_oral_geometry",file=str((folder/"mouth.obj").resolve()))
    ET.SubElement(head,"geom",name="avatar_mouth",type="mesh",mesh="instructor_oral_geometry",
                  material="instructor_oral",contype="0",conaffinity="0",density="0",group="1")


def update_speech_mouth(model,data,amount):
    if mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_NUMERIC,"multipart_clay_portrait")>=0:
        from character.clay_portrait.bind_speech import drive
        drive(model,data,strength=amount)
        return
    if mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"stylized_facial_rig") >= 0:
        from character.stylized.character import speech
        speech(model,data,amount)
        return
    joint=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,"instructor_speech_jaw")
    if joint>=0:
        opening=float(np.clip(amount,0,1))
        data.qpos[model.jnt_qposadr[joint]]=opening*.125
        model.geom_rgba[model.geom("avatar_mouth").id,3]=min(1,opening*14)
    else:
        model.geom_size[model.geom("avatar_mouth").id,2]=.005+.014*amount


def selected_style(style=None):
    choice = (style or os.environ.get("INSTRUCTOR_AVATAR", "auto")).lower()
    if choice == "auto":
        if clay_portrait_selected():return "animated"
        from character.external_likeness.mount import candidate
        if candidate() is not None:return "animated"
        if (PHOTOGRAPHIC/"head.skn").is_file() or (FITTED/"head.skn").is_file():return "realistic"
        return "generic"
    if choice not in ("realistic", "animated", "generic"):
        raise ValueError("Choose realistic, animated, or generic for the instructor.")
    return choice


def display_model(avatar, style=None, studio=False):
    scene=ET.parse(ASSETS/"robot/scene.xml")
    root=scene.getroot()
    root.find("compiler").set("meshdir",str((ASSETS/"robot/meshes").resolve()))
    for site in root.iter("site"):
        site.set("rgba","0 0 0 0")
    vis=root.find("visual")
    vis.find("headlight").set("ambient",".48 .48 .50")
    vis.find("headlight").set("diffuse",".64 .64 .60")
    sky=root.find(".//texture[@type='skybox']")
    sky.set("rgb1",".15 .22 .28")
    sky.set("rgb2",".042 .067 .096")
    grid=root.find(".//texture[@name='groundplane']")
    grid.set("rgb1",".13 .18 .21")
    grid.set("rgb2",".11 .16 .19")
    grid.set("markrgb",".20 .26 .29")
    root.find(".//material[@name='groundplane']").set("reflectance",".05")
    if studio:
        vis.find("global").set("offwidth","1280")
        vis.find("global").set("offheight","960")
        sky.set("rgb1",".25 .285 .32")
        sky.set("rgb2",".16 .19 .22")
        grid.set("rgb1",".25 .28 .30")
        grid.set("rgb2",".25 .28 .30")
        grid.set("mark","none")
        vis.find("headlight").set("ambient",".53 .53 .53")
        vis.find("headlight").set("diffuse",".37 .37 .37")
        light=root.find("worldbody/light")
        light.set("dir","-.55 .45 -1")
        light.set("diffuse",".42 .40 .37")
        light.set("specular",".06 .06 .06")
        root.find(".//material[@name='groundplane']").set("reflectance","0")
    if not avatar:
        return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    for g in root.findall(".//body/geom"):
        g.set("group","3")
    bodies={b.get("name"):b for b in root.iter("body")}

    def shape(body,kind,size,color,pos=None,ends=None,name=None):
        attrs={"type":kind,"size":size,"rgba":color,"contype":"0","conaffinity":"0","density":"0","group":"1"}
        if pos:
            attrs["pos"]=pos
        if ends:
            attrs["fromto"]=ends
        if name:
            attrs["name"]=name
        return ET.SubElement(bodies[body],"geom",attrs)

    def oval(body,pos,size,color,name=None):
        return shape(body,"ellipsoid",size,color,pos=pos,name=name)

    def line(body,ends,radius,color):
        return shape(body,"capsule",str(radius),color,ends=ends)

    torso="torso_link"
    oval("pelvis","0 0 -.035",".107 .133 .106",PANTS)
    oval(torso,"0 0 .125",".113 .155 .171",COAT)
    oval(torso,".101 0 .163",".023 .070 .105",SHIRT)
    line(torso,".123 0 .215 .126 0 .116",.014,".77 .37 .14 1")
    line(torso,".111 .06 .18 .120 .024 .093",.009,COAT)
    line(torso,".111 -.06 .18 .120 -.024 .093",.009,COAT)
    oval(torso,".008 0 .29",".070 .066 .067",SKIN)
    oval(torso,".012 0 .384",".096 .094 .119",SKIN)
    oval(torso,"-.002 0 .440",".098 .099 .068",HAIR)
    oval(torso,"-.046 0 .400",".063 .090 .081",HAIR)
    oval(torso,".106 0 .380",".023 .020 .024",SKIN)
    oval(torso,".100 0 .349",".008 .028 .008",".38 .16 .13 1","avatar_mouth")
    for side,sign in (("left",1),("right",-1)):
        y=.043*sign
        oval(torso,f".094 {y} .406",".010 .022 .014",SHIRT)
        oval(torso,f".103 {y} .405",".006 .008 .010",IRIS)
        for h in (.388,.423):
            line(torso,f".106 {y-.032} {h} .106 {y+.032} {h}",.004,FRAME)
        for dy in (-.032,.032):
            line(torso,f".106 {y+dy} .389 .106 {y+dy} .422",.004,FRAME)
        oval(torso,f"0 {.092*sign} .380",".021 .017 .030",SKIN)
        line(torso,f".081 {.069*sign} .442 .094 {.026*sign} .440",.006,HAIR)
        line(side+"_shoulder_yaw_link","0 0 .070 .016 0 -.079",.044,COAT)
        oval(side+"_shoulder_roll_link","0 0 -.018",".056 .053 .064",COAT)
        line(side+"_elbow_link",".004 0 0 .154 0 -.009",.037,COAT)
        line(side+"_elbow_link",".142 0 -.009 .174 0 -.009",.034,SHIRT)
        attach_hand(bodies[side+"_wrist_yaw_link"],side,SKIN)
        line(side+"_hip_yaw_link",f".015 0 .085 -.078 {.002*sign} -.177",.063,PANTS)
        line(side+"_knee_link","0 0 -.005 0 0 -.270",.048,PANTS)
        oval(side+"_ankle_roll_link",".044 0 -.029",".104 .053 .037",SHOES)
    line(torso,".107 -.016 .411 .107 .016 .411",.004,FRAME)
    attach_head(bodies[torso])
    style=selected_style(style)
    if style in ("realistic","animated"):
        head=bodies[torso].find("body[@name='instructor_head']")
        for geom in list(bodies[torso].findall("geom")):
            if geom.get("pos")==".008 0 .29":
                bodies[torso].remove(geom)
        from character.instructor_clothing import dress
        wardrobe=CLAY_PORTRAIT/"wardrobe"
        if (style=="animated" and clay_portrait_selected()
                and (wardrobe/"wardrobe.xml").is_file()):
            dress(root,bodies,wardrobe=wardrobe)
        else:
            dress(root,bodies)
        if style=="realistic":
            if not ((PHOTOGRAPHIC/"head.skn").is_file() or (FITTED/"head.skn").is_file()):
                raise FileNotFoundError("Fit the reference photos using character/likeness/build.py, or select the generic avatar.")
            mount_likeness(root,head)
        else:
            if clay_portrait_selected():
                from character.clay_portrait.bind import mount as mount_portrait
                mount_portrait(root,head,bodies)
            else:
                from character.external_likeness.mount import candidate,mount as mount_external
                external=candidate()
                if external is not None:
                    mount_external(root,head,bodies,external)
                else:
                    from character.stylized.character import mount
                    mount(root,head,bodies)
    return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))

