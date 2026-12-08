"""Export the G1 kinematic tree; verify landmarks and derivatives against MuJoCo."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from head_display.spatial_reach import ReachGeometry
from sonic import ASSETS, REST


def export(path):
    m=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    data=mujoco.MjData(m)
    if m.nq!=36 or np.any(m.body_jntnum>1) or not np.allclose(m.jnt_pos[1:],0):
        raise ValueError("Unsupported robot joint tree")
    landmarks={"head":("mesh","head_link"),"torso":("body","torso_link"),"pelvis":("body","pelvis")}
    for side in ("left","right"):
        landmarks[side+"_palm"]=("mesh",side+"_rubber_hand")
        for part,origin in (("shoulder","shoulder_pitch"),("hip","hip_pitch"),("elbow","elbow"),("knee","knee"),("foot","ankle_roll")):
            landmarks[side+"_"+part]=("body",side+"_"+origin+"_link")
    bodies=[];offsets=[];elements=[]
    for kind,name in landmarks.values():
        if kind=="mesh":
            geom=int(np.flatnonzero((m.geom_type==mujoco.mjtGeom.mjGEOM_MESH)&(m.geom_dataid==m.mesh(name).id))[0])
            elements.append((kind,geom));bodies.append(m.geom_bodyid[geom]);offsets.append(m.geom_pos[geom])
        else:
            body=m.body(name).id
            elements.append((kind,body));bodies.append(body);offsets.append(np.zeros(3))
    joint=np.full(m.nbody,-1);axis=np.zeros((m.nbody,3))
    ancestor=np.zeros((m.nbody,29),bool)
    parents=m.body_parentid.copy()
    for i in range(1,m.nbody):
        ancestor[i]=ancestor[parents[i]]
        mj=m.body_jntadr[i]
        if mj>0:
            j=m.jnt_qposadr[mj]-7
            joint[i]=j;axis[i]=m.jnt_axis[mj];ancestor[i,j]=True
    translation=m.body_pos.copy();translation[m.body("pelvis").id]=0
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,names=list(landmarks),bodies=bodies,offsets=offsets,parents=parents,joint=joint,axis=axis,
                        translation=translation,orientation=Rotation.from_quat(m.body_quat[:,[1,2,3,0]]).as_matrix(),
                        limits=m.jnt_range[1:],ancestors=ancestor)
    body=ReachGeometry(path);rng=np.random.default_rng(193)
    worst_pos=worst_jac=0.
    for _ in range(12):
        q=np.clip(REST+rng.normal(0,.32,29),*m.jnt_range[1:].T)
        data.qpos[:]=np.r_[0,0,0,1,0,0,0,q];mujoco.mj_forward(m,data)
        pts,j=body.forward(q)
        ref=np.stack([data.geom_xpos[i] if k=="mesh" else data.xpos[i] for k,i in elements])
        worst_pos=max(worst_pos,float(np.max(np.abs(pts-ref))))
        for n,point in enumerate(ref):
            jac=np.zeros((3,m.nv));mujoco.mj_jac(m,data,jac,None,point,int(bodies[n]))
            worst_jac=max(worst_jac,float(np.max(np.abs(j[n]-jac[:,6:]))))
    if max(worst_jac,worst_pos)>1e-6:raise ValueError((worst_jac,worst_pos))
    print(f"MuJoCo parity: position {worst_pos:.3e} m, Jacobian {worst_jac:.3e} m/rad",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("out",type=Path);export(ap.parse_args().out)
