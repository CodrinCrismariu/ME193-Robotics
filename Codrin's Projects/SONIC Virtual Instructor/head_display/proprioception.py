"""Body-local G1 measurements in MuJoCo joint order, suitable for the action generator."""
import zlib
import numpy as np


def state(joints, joint_velocity, root_wxyz, angular_velocity):
    q=np.asarray(root_wxyz,dtype=np.float32)
    q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-8)
    w,x,y,z=np.moveaxis(q,-1,0)
    gravity=np.stack((2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1),axis=-1)
    return np.concatenate((joints,joint_velocity,gravity,angular_velocity),axis=-1).astype("f4")


def verify_references(trace,planned):
    indices=trace["indices"]
    if "source_crc" in trace:
        expected=np.asarray([zlib.crc32(row.astype("<f4").tobytes()) for row in planned[indices]],dtype="u4")
        if not np.array_equal(trace["source_crc"],expected):raise ValueError("Planned SONIC packets differ from the board trace")
    elif not np.array_equal(trace["tokens"],planned[indices]):
        raise ValueError("The simulated SONIC references differ from the board turn")
