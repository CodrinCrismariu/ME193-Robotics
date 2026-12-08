"""Factor actual evaluated vertices into rigid travel and measured shape corrections."""
import numpy as np
from scipy import sparse


def decompose(points):
    points=np.ascontiguousarray(points,dtype="f4")
    count,n,_=points.shape
    anchors=np.linspace(0,n-1,min(n,2500)).astype(int)
    translation=points.mean(axis=1,dtype=np.float64).astype("f4")
    centered=points-translation[:,None]
    base=centered[0]
    cov=np.einsum("pi,tpj->tij",base[anchors],centered[:,anchors],optimize=True)
    u,_,vt=np.linalg.svd(cov)
    orientation=np.linalg.det(u@vt)
    u[:,:,2]*=np.where(orientation<0,-1.,1.)[:,None]
    rotation=(u@vt).transpose(0,2,1)
    native=centered@rotation
    delta=native-base
    sample=delta[:,anchors,:].reshape(count,-1)
    values,vectors=np.linalg.eigh(sample@sample.T)
    temporal=vectors[:,::-1].copy()
    max_rank=min(42,count-1,int(np.count_nonzero(values>max(1.e-11,values.max()*1.e-10))))
    # Aim below a millimetre across the full body while preserving small facial deformations.
    limit_rms=.00012;limit_q=.00058
    if np.sqrt(np.mean(sample**2)*3)<limit_rms*.45 and np.linalg.norm(sample.reshape(count,-1,3),axis=2).max()<limit_q:
        rank=0
    else:
        rank=max_rank
        for number in range(1,max_rank+1):
            if number not in (1,2,3,4,6,8,10,12,16,20,24,30,36,42) and number!=max_rank:continue
            v=temporal[:,:number]
            distances=np.linalg.norm((v@(v.T@sample)-sample).reshape(count,-1,3),axis=2)
            if np.sqrt(np.mean(distances**2))<limit_rms and np.quantile(distances,.999)<limit_q:
                rank=number;break
    if rank:
        v=temporal[:,:rank]
        scale=np.max(np.abs(v),axis=0)
        weights=v/scale
        modes=((v.T@delta.reshape(count,-1))*scale[:,None]).reshape(rank,n,3)
    else:
        weights=np.zeros((count,0),"f4");modes=np.zeros((0,n,3),"f4")
    total=0.;worst=0.;hits=0
    for i in range(0,count,12):
        j=min(count,i+12)
        estimated=(weights[i:j]@modes.reshape(rank,n*3)).reshape(j-i,n,3)
        dist=np.linalg.norm(estimated-delta[i:j],axis=2)
        total+=float(np.sum(dist**2,dtype=np.float64));worst=max(worst,float(dist.max()));hits+=dist.size
    errors=dict(modes=int(rank),vertices=n,rms_mm=round(1000*np.sqrt(total/hits),4),max_mm=round(1000*worst,4))
    return translation,rotation,weights.astype("f4"),modes.astype("f4"),errors


def normal_modes(points,topology,rotation,weights):
    """Project observed surface-normal changes into the position trajectories' time basis."""
    count,n,_=points.shape;rank=weights.shape[1]
    if not rank:return []
    tri=topology
    vertex_rows=tri.ravel();face_columns=np.repeat(np.arange(len(tri)),3)
    gather=sparse.csr_matrix((np.ones(len(vertex_rows),"f4"),(vertex_rows,face_columns)),shape=(n,len(tri)))
    inv=np.linalg.pinv(weights).astype("f4")
    modes=np.zeros((rank,n,3),"f4")
    neutral=None
    for i in range(count):
        x=points[i]
        cross=np.cross(x[tri[:,1]]-x[tri[:,0]],x[tri[:,2]]-x[tri[:,0]])
        normals=gather@cross
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-12)
        local=normals@rotation[i]
        if neutral is None:neutral=local.copy()
        modes+=inv[:,i,None,None]*(local-neutral)[None,:,:]
    return modes
