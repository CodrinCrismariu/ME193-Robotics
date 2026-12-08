"""Identify the two independent anatomical sides of the mouth and measure the true neutral seal."""
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def classify(vertices,faces,curves):
    up,lo=curves["lip_upper"],curves["lip_lower"]
    x,y,z=vertices.T
    center=(np.interp(x,up[:,0],up[:,1])+np.interp(x,lo[:,0],lo[:,1]))*.5
    depth=(np.interp(x,up[:,0],up[:,2])+np.interp(x,lo[:,0],lo[:,2]))*.5
    zone=(x>up[:,0].min()-.007)&(x<up[:,0].max()+.007)&(np.abs(y-center)<.018)&(z>depth-.011)
    ind=np.flatnonzero(zone)
    faces_zone=faces[zone[faces].all(axis=1)]
    edges=np.unique(np.sort(np.vstack((faces_zone[:,[0,1]],faces_zone[:,[1,2]],faces_zone[:,[0,2]])),axis=1),axis=0)
    edge_len=np.linalg.norm(vertices[edges[:,0]]-vertices[edges[:,1]],axis=1)
    network=coo_matrix((edge_len,edges.T),shape=(len(vertices),len(vertices))).tocsr()
    top=np.flatnonzero(zone&(y-center>.0037)&(y-center<.007)&(z>depth-.004))
    bot=np.flatnonzero(zone&(center-y>.0037)&(center-y<.007)&(z>depth-.004))
    d1=dijkstra(network,indices=top,directed=False,min_only=True);d2=dijkstra(network,indices=bot,directed=False,min_only=True)
    return zone,np.where(d1<d2,1,-1)


def sample_rim(v,f,role,tgt):
    # Project to same-side surface triangles; ordinary 3D nearest sampling can choose the wrong sealed lip.
    candidates=np.flatnonzero(role[f].sum(axis=1)>=2);centers=v[f[candidates]].mean(axis=1)
    idx=cKDTree(centers).query(tgt,k=28)[1]
    face_group=candidates[idx];tri=v[f[face_group.ravel()]]
    nearest=trimesh.triangles.closest_point(tri,np.repeat(tgt,len(idx[0]),axis=0)).reshape(len(tgt),-1,3)
    best=np.linalg.norm(nearest-tgt[:,None],axis=2).argmin(1);rows=np.arange(len(tgt))
    point=nearest[rows,best];fi=face_group[rows,best]
    bar=trimesh.triangles.points_to_barycentric(v[f[fi]],point)
    return point,fi,bar


def true_rims(v,f,controls):
    zone,kind=classify(v,f,controls)
    out={}
    for name,sign in (("lip_upper",1),("lip_lower",-1)):
        point,indices,bary=sample_rim(v,f,zone&(kind==sign),controls[name])
        out[name]=(point,indices,bary)
    return out,zone,kind



def seal(vertices,faces,controls):
    rings,zone,classification=true_rims(vertices,faces,controls)
    upper=rings["lip_upper"][0];lower=rings["lip_lower"][0]
    taper=np.sin(np.linspace(0.,np.pi,len(upper)))**.50
    centers=(upper+lower)*.50
    gap=taper[:,None]*np.array([0.,.000075,.000055])
    out=vertices.copy()
    original=np.linalg.norm(upper-lower,axis=1)
    for name,sign in (("lip_upper",1),("lip_lower",-1)):
        current=rings[name][0];goal=centers+sign*gap
        ids=np.flatnonzero(zone&(classification==sign))
        distance,index=cKDTree(current).query(vertices[ids],k=4)
        weight=np.exp(-(distance/.00145)**2)
        change=(goal-current)[index]
        avg=np.einsum("ij,ijk->ik",weight,change)/np.maximum(1e-8,weight.sum(1)[:,None])
        fade=np.exp(-(distance[:,0]/.00275)**2)*np.interp(vertices[ids,0],centers[:,0],taper)
        out[ids]+=avg*fade[:,None]
        controls[name]=goal
    result,zone,side=true_rims(out,faces,controls)
    for name in result:controls[name]=result[name][0]
    delta=result["lip_upper"][0]-result["lip_lower"][0];middle=slice(6,-6)
    stats={"samples":len(upper),"central_samples":len(upper[middle]),"upper_lower_triangles_are_distinct":bool(np.all(result["lip_upper"][1]!=result["lip_lower"][1])),
           "preseal_median_euclidean_mm":float(np.median(original[middle])*1000),
           "rest_rim_median_euclidean_mm":float(np.median(np.linalg.norm(delta[middle],axis=1))*1000),
           "rest_rim_median_vertical_mm":float(np.median(delta[middle,1])*1000),
           "rest_rim_p90_euclidean_mm":float(np.quantile(np.linalg.norm(delta[middle],axis=1),.9)*1000)}
    return out,controls,result,side,stats
