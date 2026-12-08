"""Fit continuous upper/lower lip control weights and calibration points to the artist's surface."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point,points_to_barycentric
from character.stylized.sculpt import robot

LEVELS=("upper","lower")
BANDS=("right","mid","left")

def key(level,band):
    return f"portrait_lip_{level}_{band}"

def add_anchors(anchors,reg):
    for level in LEVELS:
        rim=reg["lip_"+level]
        for band,frac in zip(BANDS,(.18,.50,.82)):
            p=rim[round(frac*(len(rim)-1))].copy()
            # A hinge behind the vermilion turns its visible lip lining while
            # the other slides independently control closure and protrusion.
            p[2]-=.0023
            anchors[key(level,band)]=robot(p).tolist()


def lower_incisor_target(upper_teeth,reg,path):
    v=upper_teeth.vertices;rim=reg["lip_lower"];target=[]
    for x in rim[:,0]:
        slice_=v[np.argsort(abs(v[:,0]-x))[:125]]
        edge=slice_[slice_[:,1]<np.quantile(slice_[:,1],.18)]
        edge=edge[np.argsort(edge[:,2])[-max(3,len(edge)//3):]]
        p=np.median(edge,axis=0);p[0]=x
        p[1]-=.00025;p[2]+=.00045
        target.append(p)
    np.save(path,robot(np.asarray(target)).astype("f4"))

def locate(reg):
    v=reg["skin_positions"];tri=reg["skin_faces"]
    j=reg["weights"][:,list(reg["weight_names"]).index("jaw")]
    bounds=[reg["lip_"+k] for k in LEVELS];found=[]
    for name,rim in zip(LEVELS,bounds):
        if "lip_"+name+"_face_ids" in reg:
            found.append((tri[reg["lip_"+name+"_face_ids"]],reg["lip_"+name+"_barycentric"]))
            continue
        high=name=="upper";mask=j[tri].mean(1)<.38 if high else j[tri].mean(1)>.68
        candidates=np.flatnonzero(mask&(abs(v[tri,0].mean(1))<.041)&(v[tri,2].mean(1)>.034)
                                   &(abs(v[tri,1].mean(1)-np.median(rim[:,1]))<.019))
        qtri=tri[candidates];tree=cKDTree(v[qtri].mean(1))
        nearest=tree.query(rim,k=18)[1];corners=qtri[nearest]
        sample=np.repeat(rim,nearest.shape[1],axis=0)
        q=closest_point(v[corners.reshape(-1,3)],sample).reshape(corners.shape)
        branch=np.argmin(np.linalg.norm(q-rim[:,None],axis=2),axis=1)
        ids=corners[np.arange(len(rim)),branch];point=q[np.arange(len(rim)),branch]
        bary=points_to_barycentric(v[ids],point)
        if not np.isfinite(bary).all():raise ValueError("Degenerate original lip surface under a calibration point.")
        found.append((ids,bary))
    return found

def fit(reg,names,w,record_path):
    skin=reg["skin_positions"]
    welded=reg["skin_vertices_welded"];tri=reg["skin_faces_welded"];original=reg["original_subdiv_vertex"]
    edge=np.sort(np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),axis=1)
    edge=np.unique(edge,axis=0);edge=np.vstack((edge,edge[:,::-1]))
    graph=coo_matrix((np.linalg.norm(welded[edge[:,1]]-welded[edge[:,0]],axis=1),edge.T),shape=(len(welded),)*2).tocsr()
    found=locate(reg);d=[]
    for level,(ids,bary) in zip(LEVELS,found):
        inner=ids[np.arange(len(ids)),np.argmax(bary,axis=1)]
        outer=reg["lip_outer_"+level+"_indices"]
        seeds=original[np.r_[inner[5:-5],outer[5:-5]]]
        dist=dijkstra(graph,indices=np.unique(seeds),min_only=True,limit=.031)[original]
        d.append(np.minimum(.034,dist))
    du,dl=d
    weight=np.exp(-.5*(np.minimum(du,dl)/.0081)**2)
    weight[weight<.007]=0
    # Height alone confuses the two overlapping edges in a closed-mouth bind pose.
    # The distances follow each folded anatomical surface to its distinct source rim.
    choose=np.clip(.5+(dl-du)/.005,0,1)
    jac=w[:,names.index("instructor_jaw")].copy()
    neutral=reg["lip_upper"];mid=(neutral[:,0].min()+neutral[:,0].max())/2
    half=np.ptp(neutral[:,0])*.5
    side=np.clip((skin[:,0]-mid)/half,-1,1)
    across=np.column_stack((np.maximum(-side,0),1-abs(side),np.maximum(side,0)))
    ambiguity=(abs(dl-du)<.004)
    choose[ambiguity]=.24*choose[ambiguity]+.76*(1-np.clip((jac[ambiguity]-.14)/.64,0,1))
    # The commissure keeps the original cheek and the existing smile/frown actuator.
    weight*=1-.86*np.clip((abs(side)-.77)/.23,0,1)**2
    w=w*(1-weight[:,None])
    for level,mix in zip(LEVELS,(choose,1-choose)):
        for band,frac in zip(BANDS,across.T):
            w[:,names.index(key(level,band))]+=weight*mix*frac
    # The upper and lower orbicularis meet in a single commissure on each
    # side. Carry that side's cheek and both folded lip returns together,
    # progressively releasing the medial lip into the opening. A simple jaw
    # binding would instead expose a nearly vertical, flesh-colored side wall.
    u=np.clip((abs(side)-.36)/.64,0,1)
    source_rim=np.vstack([reg["lip_"+k] for k in LEVELS])
    proximity=cKDTree(source_rim).query(skin,k=1)[0]
    merge=u**2*(3-2*u)*np.exp(-.5*(proximity/.012)**2)
    w*=1-merge[:,None]
    w[:,names.index("sculpt_corner_right")]+=merge*(side<0)
    w[:,names.index("sculpt_corner_left")]+=merge*(side>=0)
    w[w<.00050]=0
    w=(w/np.maximum(1.e-8,w.sum(1,keepdims=True))).astype("f4")
    payload={}
    for level,(idx,bary) in zip(LEVELS,found):
        payload[level+"_vertices"]=robot(skin[idx]).astype("f4")
        payload[level+"_weights"]=w[idx]
        payload[level+"_bary"]=bary.astype("f4")
    np.savez_compressed(record_path,**payload)
    return w


def mount(head,bodies,anchors):
    from xml.etree import ElementTree as ET
    from character.stylized.character import articulated,values
    for level in LEVELS:
        parent=head if level=="upper" else bodies["instructor_jaw"]
        origin=np.zeros(3) if level=="upper" else np.array(anchors["instructor_jaw"])
        for band in BANDS:
            k=key(level,band);p=np.asarray(anchors[k])-origin
            b=articulated(parent,k,p)
            for label,axis,lo,hi in (("forward",[1,0,0],-.012,.014),("width",[0,1,0],-.009,.009),
                                     ("height",[0,0,1],-.018,.018)):
                ET.SubElement(b,"joint",name=k+"_"+label,type="slide",axis=values(axis),range=values([lo,hi]))
            ET.SubElement(b,"joint",name=k+"_roll",type="hinge",axis="0 1 0",range="-.55 .55")
