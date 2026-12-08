"""Give existing source-mesh edges and visible ocular surfaces their facial skin bindings."""
import numpy as np
import cv2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

UPPER=[78,191,80,81,82,13,312,311,310,415,308]
LOWER=[78,95,88,178,87,14,317,402,318,324,308]
EYES=[("right",[33,7,163,144,145,153,154,155,133],[33,246,161,160,159,158,157,173,133]),
      ("left",[263,249,390,373,374,380,381,382,362],[263,466,388,387,386,385,384,398,362])]


def eye_weights(pos,weights,marks,names):
    changed={}
    for side,low,high in EYES:
        contour=marks[low+high[-2:0:-1]]
        if not np.isfinite(contour).all():continue
        mid=contour.mean(0);local=pos-mid
        span=np.ptp(contour[:,1]);rad=.012
        ix=np.flatnonzero((np.abs(local[:,0])<.012)&(np.abs(local[:,1])<span*.66)&(np.abs(local[:,2])<.012))
        if not len(ix):continue
        eye=np.asarray(contour[:,[1,2]]*1000,"f4")
        test=(pos[ix][:,[1,2]]*1000).astype("f4")
        inside=np.array([cv2.pointPolygonTest(eye,tuple(map(float,q)),True) for q in test])
        # The aperture is measured on the generator surface. Its pupil and
        # iris follow its one eye joint, fading into its measured lid edges.
        amt=np.clip((inside+.35)/1.3,0,1)
        w=weights[ix].copy();w*=1-amt[:,None];w[:,names.index("sculpt_eye_"+side)]+=amt
        weights[ix]=w
        changed[side]=int((amt>.65).sum())
    return changed


def lower_fan(tri, vertex, previous, following, center_height):
    """Classify the two triangle fans touching an actual cut edge chain."""
    faces=np.flatnonzero((tri==vertex).any(axis=1))
    boundary={vertex,previous,following}
    fans=[]
    for face in faces:
        neighbors=set(tri[face])-boundary
        touching=[i for i,(edges,_) in enumerate(fans) if edges & neighbors]
        members=[face]
        for i in reversed(touching):
            edges,existing=fans.pop(i)
            neighbors.update(edges);members.extend(existing)
        fans.append((neighbors,members))
    if len(fans)!=2:
        return faces[center_height[faces]<0]
    return np.asarray(min((members for _,members in fans),key=lambda fs:center_height[fs].mean()))


def separate_lips(pos,tri,weights,marks,names,continuous=False):
    curve=(marks[UPPER]+marks[LOWER])*.5
    if not np.isfinite(curve).all():return tri,np.arange(len(pos)),weights,0
    curve=curve[np.argsort(curve[:,1])];xlat=pos[:,1]
    base=np.interp(xlat,curve[:,1],curve[:,2]);front=np.interp(xlat,curve[:,1],curve[:,0])
    dv=abs(pos[:,2]-base);df=abs(pos[:,0]-front)
    region=(xlat>=curve[0,1]-.004)&(xlat<=curve[-1,1]+.004)&(dv<.0085)&(df<.0085)
    want=np.flatnonzero(region)
    if len(want)<15:return tri,np.arange(len(pos)),weights,0
    left=want[np.argmin(np.linalg.norm(pos[want]-curve[0],axis=1))]
    right=want[np.argmin(np.linalg.norm(pos[want]-curve[-1],axis=1))]
    edge=np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]))
    edge=np.unique(np.sort(edge[region[edge].all(axis=1)],axis=1),axis=0)
    if not len(edge):return tri,np.arange(len(pos)),weights,0
    cost=np.linalg.norm(pos[edge[:,1]]-pos[edge[:,0]],axis=1)*(1+dv[edge].mean(1)/.0012+df[edge].mean(1)/.003)
    graph=coo_matrix((cost,(edge[:,0],edge[:,1])),shape=(len(pos),len(pos))).tocsr()
    _,prev=dijkstra(graph,directed=False,indices=left,return_predecessors=True)
    path=[right]
    while path[-1]!=left:
        nxt=int(prev[path[-1]])
        if nxt<0 or len(path)>len(want):return tri,np.arange(len(pos)),weights,0
        path.append(nxt)
    path=np.array(path[::-1]);cut=path[1:-1]
    if len(cut)<5:return tri,np.arange(len(pos)),weights,0
    order=np.argsort(pos[path,1])
    center=pos[tri].mean(1);line=np.interp(center[:,1],pos[path[order],1],pos[path[order],2])
    lower=center[:,2]<line
    # Duplicate an existing chain of mesh edges. Triangle count and every
    # resting position are preserved exactly; the lower copy can now open.
    copy=np.arange(len(pos));copy[cut]=np.arange(len(cut))+len(pos)
    output=tri.copy()
    if continuous:
        for index,vertex in enumerate(cut):
            faces=lower_fan(tri,vertex,path[index],path[index+2],center[:,2]-line)
            local=output[faces].copy()
            local[local==vertex]=copy[vertex]
            output[faces]=local
    else:
        output[lower]=copy[output[lower]]
    original=np.r_[np.arange(len(pos)),cut]
    w=weights[original].copy()
    j=names.index("instructor_jaw");h=names.index("instructor_head")
    if continuous:
        # Intermediate vertices on one lip should travel with that lip. Blend
        # back into the transferred cheek weights over the surrounding tissue.
        signed=pos[:,2]-np.interp(xlat,pos[path[order],1],pos[path[order],2])
        edge_fade=np.clip(np.minimum(xlat-xlat[path].min(),xlat[path].max()-xlat)/.004,0,1)
        fade=edge_fade*np.clip((.0085-abs(signed))/.0045,0,1)*np.clip((.011-df)/.004,0,1)
        near=np.flatnonzero(fade>0)
        portion=w[near,j]+w[near,h]
        amount=fade[near]
        jaw=w[near,j]*(1-amount)+amount*portion*np.where(signed[near]<0,.96,.025)
        w[near,j]=jaw;w[near,h]=portion-jaw
    for ids,ratio in ((cut,.025),(np.arange(len(pos),len(original)),.95)):
        portion=w[ids,j]+w[ids,h]
        w[ids,j]=portion*ratio;w[ids,h]=portion*(1-ratio)
    return output,original,w,int(len(cut))


def articulate(pos,tri,weights,marks,names,continuous=False,weld_uv=False):
    if marks is None:return tri,np.arange(len(pos)),weights,{}
    if weld_uv:
        # Use identical positions across UV islands for edge connectivity only.
        # Restore each original UV corner and duplicate only the two lip sides.
        _,first,remap=np.unique(pos,axis=0,return_index=True,return_inverse=True)
        tri2,_,w,report=articulate(pos[first],remap[tri].reshape(-1,3),weights[first],
                                   marks,names,continuous)
        pairs,indices=np.unique(np.column_stack((tri.ravel(),tri2.ravel())),axis=0,return_inverse=True)
        report["coincident_positions_joined_for_rig"]=len(pos)-len(first)
        return indices.reshape(-1,3).astype("i4"),pairs[:,0],w[pairs[:,1]],report
    eyes=eye_weights(pos,weights,marks,names)
    output,src,w,edges=separate_lips(pos,tri,weights,marks,names,continuous)
    return output,src,w,dict(source_ocular_vertices=eyes,lip_edge_vertices_split=edges,continuous_lip_fans=continuous)
