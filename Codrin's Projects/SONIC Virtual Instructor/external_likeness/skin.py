"""Transfer the existing physical face/neck rig onto original generator vertices."""
import struct
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

def donor(path):
    with Path(path).open("rb") as f:
        n,nuv,nf,nb=struct.unpack("<4i",f.read(16))
        pos=np.frombuffer(f.read(n*12),"<f4").reshape(n,3)
        f.read(nuv*8+nf*12)
        names=[];frame=[];weights=np.zeros((n,nb),"f4")
        for i in range(nb):
            name,*original,num=struct.unpack("<40s7fi",f.read(72))
            names.append(name.partition(bytes([0]))[0].decode("ascii"));frame.append(original)
            ix=np.frombuffer(f.read(num*4),"<i4");weights[ix,i]=np.frombuffer(f.read(num*4),"<f4")
    return pos,names,np.asarray(frame),weights


class Transfer:
    def __init__(self,path):
        self.vertices,self.names,self.bind,self.source=donor(path)
        self.tree=cKDTree(self.vertices)

    def weights(self,points):
        d,near=self.tree.query(points,k=5,workers=2)
        quality=1/np.maximum(.00035,d)**2
        w=np.einsum("ni,nij->nj",quality,self.source[near])/quality.sum(1)[:,None]
        # A distant hair point belongs to the rigid head. Nearby brow, lip and
        # eyelid points retain the learned rig's local articulation.
        hair=(points[:,2]>.08)&(d[:,0]>.023)
        w[hair]=0.;w[hair,self.names.index("instructor_head")]=1.
        w[w<.0015]=0
        w/=np.maximum(1.e-8,w.sum(1)[:,None])
        return w.astype("f4"),d[:,0]

    def dressable(self,p,d):
        # Below the jaw restrict a bust reconstruction to its neck so that the
        # separately fitted, independently moving shirt is visible.
        above=(p[:,2]>.060)&(np.abs(p[:,1])<.150)&(p[:,0]>-.225)&(p[:,0]<.19)
        neck=(p[:,2]>-.025)&(p[:,2]<=.070)&(np.abs(p[:,1])<.077)&(d<.023)
        return above|neck


def write(path,xyz,faces,uv,weights,names,bind):
    uv=np.empty((0,2),'f4') if uv is None else np.column_stack((uv[:,0],1-uv[:,1]))
    used=np.flatnonzero(np.max(weights,axis=0)>0)
    with path.open("wb") as stream:
        stream.write(struct.pack("<4i",len(xyz),len(uv),len(faces),len(used)))
        for item,dtype in ((xyz,"<f4"),(uv,"<f4"),(faces,"<i4")):stream.write(np.asarray(item,dtype).tobytes())
        for i in used:
            name=names[i]
            index=np.flatnonzero(weights[:,i]>0)
            stream.write(struct.pack("<40s7fi",name.encode("ascii"),*bind[i],len(index)))
            stream.write(index.astype("<i4").tobytes());stream.write(weights[index,i].astype("<f4").tobytes())
