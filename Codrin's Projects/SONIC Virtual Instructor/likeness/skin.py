"""Write MuJoCo's documented little-endian SKN interchange format."""
import struct
import numpy as np


def write_skin(path,vertices,uv,triangles,jaw,pivot,torso=None):
    if torso is None:
        bones=(("instructor_head",[0,0,0],1-jaw),("instructor_jaw",pivot,jaw))
    else:
        bones=(("instructor_head",[0,0,0],(1-jaw)*(1-torso)),("instructor_jaw",pivot,jaw*(1-torso)),
               ("torso_link",[-.007,0,-.289],torso))
    with path.open("wb") as f:
        f.write(struct.pack("<4i",len(vertices),len(uv),len(triangles),len(bones)))
        for arr,typ in ((vertices,"<f4"),(uv,"<f4"),(triangles,"<i4")):
            f.write(np.asarray(arr,typ).tobytes())
        for body,position,weights in bones:
            ids=np.flatnonzero(weights>0)
            f.write(struct.pack("<40s7fi",body.encode("ascii"),*position,1,0,0,0,len(ids)))
            f.write(np.asarray(ids,"<i4").tobytes())
            f.write(np.asarray(weights[ids],"<f4").tobytes())
