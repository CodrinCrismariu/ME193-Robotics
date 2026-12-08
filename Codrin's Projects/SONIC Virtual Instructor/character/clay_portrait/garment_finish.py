"""Lay the upper jeans under the polo and restore the anatomical chest inside the open collar."""
import numpy as np
from scipy.spatial import cKDTree

from character.instructor_clothing import numbers


def smooth(a,b,x):
    q=np.clip((x-a)/(b-a),0,1)
    return q*q*(3-2*q)


def layer(root,garment):
    cloth=garment[0]
    pants=root.find("skin[@name='denim']")
    v=np.fromstring(pants.get("vertex"),sep=" ").reshape(-1,3)
    f=np.fromstring(pants.get("face"),sep=" ",dtype=int).reshape(-1,3)
    xycenter=np.array([-.006,0.])
    nearby=cloth[(cloth[:,2]<.845)&(cloth[:,2]>.63)]
    delta=nearby[:,:2]-xycenter
    radius=np.linalg.norm(delta,axis=1)
    direction=delta/radius[:,None]
    tree=cKDTree(np.column_stack((direction*.125,nearby[:,2])))
    d=v[:,:2]-xycenter
    r=np.linalg.norm(d,axis=1).clip(.0001)
    polar=d/r[:,None]
    dist,ix=tree.query(np.column_stack((polar*.125,v[:,2])),k=18)
    influence=1/(.0012+dist)**2
    surface=(radius[ix]*influence).sum(1)/influence.sum(1)
    # Hidden waistband and belt loops should not puncture the shirt when the pelvis bends.
    alpha=smooth(.625,.704,v[:,2])
    tucked=r+alpha*(np.minimum(r,surface-.030)-r)
    v[:,:2]=xycenter+polar*tucked[:,None]
    directions=np.linspace(-np.pi,np.pi,181)
    theta=np.arctan2(direction[:,1],direction[:,0])
    local_hem=[]
    for t in directions:
        close=np.cos(theta-t)>np.cos(.13)
        local_hem.append(np.percentile(nearby[close,2],1.5) if close.any() else np.min(nearby[:,2]))
    hem=np.interp(np.arctan2(polar[:,1],polar[:,0]),directions,local_hem)
    keep=np.any(v[f,2]<(hem+.039)[f],axis=1)
    pants.set("vertex",numbers(v));pants.set("face"," ".join(map(str,f[keep].ravel())))
    # The soft boot upper sits beneath the denim cuffs.
    shoe=root.find("skin[@name='office_shoes']")
    sv=np.fromstring(shoe.get("vertex"),sep=" ").reshape(-1,3)
    a=smooth(.054,.125,sv[:,2]);centers=np.column_stack((np.full(len(sv),-.002),np.sign(sv[:,1])*.105))
    sv[:,:2]=centers+(sv[:,:2]-centers)*(1-.30*a[:,None])
    shoe.set("vertex",numbers(sv))
    return dict(overlap_mm=39,hidden_waistband_triangles_trimmed=int(np.sum(~keep)),
                max_tuck_mm=round(float(np.max(r-tucked))*1000,2))

