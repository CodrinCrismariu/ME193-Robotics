"""Read CMU ASF/AMC at its recorded rate and express its bones in the retargeter's bind pose."""
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

# SMPL-X joint order. ASF names describe the rotating bone beginning at that joint.
BONES = ["root","lfemur","rfemur","lowerback","ltibia","rtibia","upperback","lfoot",
         "rfoot","thorax","ltoes","rtoes","lowerneck","lclavicle","rclavicle","head",
         "lhumerus","rhumerus","lradius","rradius","lhand","rhand"]
PARENT = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]

def read_capture(folder, subject, trial):
    asf=(Path(folder)/(subject+".asf")).read_text()
    amc=(Path(folder)/(subject+"_"+trial+".amc")).read_text()
    bones={}
    for block in re.findall(r"\bbegin\b(.*?)\bend\b",asf.split(":bonedata")[1].split(":hierarchy")[0],re.S):
        fields={r[0]:r[1:] for s in block.splitlines() if (r:=s.split())}
        name=fields["name"][0]
        bones[name]=(Rotation.from_euler("xyz",list(map(float,fields["axis"][:3])),degrees=True).as_matrix(),
                     fields.get("dof",[]),np.array(fields["direction"],float))
    hierarchy={}
    for line in asf.split(":hierarchy")[1].splitlines():
        words=line.split()
        if len(words)>1:
            for name in words[1:]: hierarchy[name]=words[0]
    frames=[]; frame={}
    for line in amc.splitlines():
        words=line.split()
        if not words or words[0][0] in "#:":continue
        if words[0].isdigit():
            frame={};frames.append(frame)
        else:frame[words[0]]=list(map(float,words[1:]))
    frames=frames[::4]
    root=np.array([f["root"] for f in frames])
    world={"root":Rotation.from_euler("xyz",root[:,3:],degrees=True).as_matrix()}
    for name,parent in hierarchy.items():
        C,dof,direction=bones[name]
        angles=np.zeros((len(frames),3))
        for i,ch in enumerate(dof):
            angles[:,"xyz".index(ch[1])]=[f[name][i] for f in frames]
        world[name]=world[parent] @ C @ Rotation.from_euler("xyz",angles,degrees=True).as_matrix() @ C.T
    adapted=[]
    for name in BONES:
        R=world[name]
        if name in ("lfemur","rfemur","ltibia","rtibia"):
            # CMU's bind legs are splayed by 20 degrees. Preserve the captured limb direction.
            bind=Rotation.align_vectors(bones[name][2][None],np.array([[0.,-1.,0.]]))[0].as_matrix()
            R=R@bind
        adapted.append(R)
    poses=np.zeros((len(frames),55,3))
    for i,parent in enumerate(PARENT):
        local=adapted[i] if parent<0 else adapted[parent].transpose(0,2,1)@adapted[i]
        poses[:,i]=Rotation.from_matrix(local).as_rotvec()
    return {"poses":poses,"translation":(root[:,:3]-root[0,:3])*(.0254/.45)}

