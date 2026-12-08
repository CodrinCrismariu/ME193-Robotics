"""Display-only articulation attached to the G1 wrist and upper torso."""
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from motion.performer_detail import DIGITS,Detail


def moving_body(parent,name,pos):
    body=ET.SubElement(parent,"body",name=name,pos=pos)
    ET.SubElement(body,"inertial",pos="0 0 0",mass=".004",diaginertia=".000004 .000004 .000004")
    return body


def coordinates(v):
    return " ".join(f"{a:.6f}" for a in v)


def attach_head(torso):
    pivot=np.array([.007,0,.289])
    head=moving_body(torso,"instructor_head",coordinates(pivot))
    ET.SubElement(head,"joint",name="instructor_neck",type="ball")
    # The head elements are authored in the existing torso frame.
    for geom in list(torso.findall("geom")):
        if geom.get("group")!="1":
            continue
        key="fromto" if geom.get("fromto") else "pos"
        if geom.get(key) is None:
            continue
        points=np.fromstring(geom.get(key),sep=" ").reshape(-1,3)
        if points[:,2].min()<.33:
            continue
        geom.set(key,coordinates((points-pivot).ravel()))
        torso.remove(geom)
        head.append(geom)


def attach_hand(wrist,side,skin):
    sign=1 if side=="left" else -1
    attrs=dict(contype="0",conaffinity="0",density="0",group="1",rgba=skin)
    ET.SubElement(wrist,"geom",type="ellipsoid",pos=".056 0 0",size=".050 .018 .040",**attrs)
    # The rubber-hand meshes spread the fingers along local Z; the palm normal is local Y.
    digits={"index":(.027,.031,.028),"middle":(.008,.035,.032),
            "little":(-.026,.024,.021),"ring":(-.010,.032,.027),"thumb":(.032,.023,.024)}
    for name in DIGITS:
        z,first,second=digits[name]
        thumb=name=="thumb"
        x=.043 if thumb else .094-abs(z)*.18
        y=-.011*sign if thumb else 0
        prefix=f"instructor_{side}_{name}"
        proximal=moving_body(wrist,prefix,coordinates((x,y,z)))
        if thumb:
            orient=Rotation.from_euler("zy",[-sign*.50,-.62]).as_quat()[[3,0,1,2]]
            proximal.set("quat",coordinates(orient))
        ET.SubElement(proximal,"joint",name=prefix+"_spread",type="hinge",axis="0 1 0")
        ET.SubElement(proximal,"joint",name=prefix+"_curl",type="hinge",axis=f"0 0 {-sign}")
        rad=.0090 if thumb else (.0071 if name=="little" else .0081)
        ET.SubElement(proximal,"geom",type="capsule",size=str(rad),fromto=f"0 0 0 {first} 0 0",**attrs)
        distal=moving_body(proximal,prefix+"_tip",f"{first} 0 0")
        ET.SubElement(distal,"joint",name=prefix+"_bend",type="hinge",axis=f"0 0 {-sign}")
        ET.SubElement(distal,"geom",type="capsule",size=str(rad*.86),fromto=f"0 0 0 {second} 0 0",**attrs)


class Rig:
    def __init__(self,robot,avatar,poses,voice,behavior,detail=None,word_spans=None):
        import mujoco
        self.articulated_voice=None
        if mujoco.mj_name2id(avatar,mujoco.mjtObj.mjOBJ_NUMERIC,"multipart_clay_portrait")>=0:
            from character.clay_portrait.bind_acoustics import AcousticTake
            self.articulated_voice=AcousticTake(voice,word_spans)
        self.robot_slots=[]
        for j in range(robot.njnt):
            target=0 if j==0 else avatar.joint(robot.joint(j).name).id
            addr=int(avatar.jnt_qposadr[target])
            self.robot_slots.extend(range(addr,addr+(7 if j==0 else 1)))
        self.neck=int(avatar.jnt_qposadr[avatar.joint("instructor_neck").id])
        names=[f"instructor_{side}_{digit}_{axis}" for side in ("left","right") for digit in DIGITS
               for axis in ("spread","curl","bend")]
        self.fingers=[int(avatar.jnt_qposadr[avatar.joint(n).id]) for n in names]
        generated=detail is not None
        if detail is None:
            detail=Detail.load().animate(poses,voice,behavior)
        elif np.shape(detail)!=(len(poses),33):
            raise ValueError("Expected synchronized neck and finger articulation for each physics pose.")
        head=Rotation.from_rotvec(detail[:,:3])
        if generated:
            from motion.sonic import ROOT
            from motion.whole_body import neutral_gaze_pitch
            # The photographed face looks forward in its bind pose. Align its
            # sagittal axis once using the single speaker's training posture.
            pitch=neutral_gaze_pitch(ROOT/"checkpoints/semtalk_context.npz")
            head=head*Rotation.from_euler("y",-pitch)
        self.orientation=head.as_quat()[:,[3,0,1,2]]
        self.shapes=detail[:,3:]

    def apply(self,data,frame,pose):
        data.qpos[self.robot_slots]=pose
        data.qpos[self.neck:self.neck+4]=self.orientation[frame]
        data.qpos[self.fingers]=self.shapes[frame]
        if self.articulated_voice is not None:
            from motion.sonic import FPS
            data.userdata[-57]=float(self.articulated_voice.channels is not None)
            data.userdata[-56:]=self.articulated_voice.sample(frame/FPS)

