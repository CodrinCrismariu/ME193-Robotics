"""Fit the polo opening and sew a continuous clay surface from the registered neck to the clavicles."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
import trimesh

from character.instructor_clothing import ASSETS, BODY_AXES, read_obj
from character.clay_portrait.polo import OUT,write_skin
from character.stylized.sculpt import robot
from character.stylized.clay_fit import sample
from character.clay_portrait.garment_finish import smooth


def tailor(xyz):
    v=xyz.copy()
    origin=np.array([-.020,0.])
    d=v[:,:2]-origin
    r=np.linalg.norm(d,axis=1)
    roll=smooth(1.074,1.128,v[:,2])*(1-smooth(.072,.135,r))
    # Bring the authored collar stand and turn-down together while leaving its roll and lap intact.
    v[:,0]-=.21*roll*d[:,0]
    v[:,1]-=.28*roll*d[:,1]
    v[:,2]+=.0048*roll*(.55+.45*np.clip(-d[:,0]/.055,-1,1))
    return v


def normalized(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def sew(root,binder):
    folder=OUT.parent/"face"
    data=np.load(folder/"face-registration.npz")
    raw=data["skin_vertices_welded"]
    faces=data["skin_faces_welded"]
    all_edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    e,count=np.unique(all_edges,axis=0,return_counts=True)
    boundary=e[(count==1)&(raw[e,1].max(1)<-.125)]
    neighbours={}
    for a,b in boundary:
        neighbours.setdefault(a,[]).append(b);neighbours.setdefault(b,[]).append(a)
    if any(len(adj)!=2 for adj in neighbours.values()):raise ValueError("Expected a single closed neck rim")
    start=min(neighbours,key=lambda i:raw[i,2])
    ring=[start];prev=-1;point=start
    while True:
        nxt=next(x for x in neighbours[point] if x!=prev)
        if nxt==start:break
        ring.append(nxt);prev,point=point,nxt
    if len(ring)!=len(neighbours):raise ValueError("Incomplete neck seam")
    ring=np.array(ring)
    # Use the installed head mount's actual rest offset for both the neck and torso.
    offset=binder.rest.xpos[binder.robot.body("torso_link").id]+[.007,0,.289]
    rig=OUT.parent/"rig/rig.json"
    offset[2]-=json.loads(rig.read_text())["lowering_m"] if rig.is_file() else .0345
    surface=robot(raw)+offset
    inner=surface[ring]
    mid=inner[:,:2].mean(0)
    rhat=normalized(inner[:,:2]-mid)
    geom=trimesh.Trimesh(surface,faces,process=False)
    around=normalized(np.roll(inner,-1,axis=0)-np.roll(inner,1,axis=0))
    normals=np.asarray(geom.vertex_normals)[ring]
    tangent=normalized(np.cross(around,normals))
    if np.median(tangent[:,2])>0:tangent*=-1
    outer_xy=inner[:,:2]+rhat*(.075-.020*np.abs(rhat[:,0]))[:,None]
    human=read_obj(ASSETS/"human.obj")[0]
    pts=human@BODY_AXES.T
    h=pts@binder.transforms[1][0].T+binder.transforms[1][1]
    valid=(h[:,2]>1.00)&(h[:,2]<1.145)&(abs(h[:,1])<.16)&(binder.weights[:,1]>.7)
    chest=h[valid]
    dt,ix=cKDTree(chest[:,:2]).query(outer_xy,k=12)
    hmax=np.percentile(chest[ix,2],76,axis=1)
    outer=np.column_stack((outer_xy,np.minimum(1.11,hmax)-.011))
    outer[:,2]=gaussian_filter1d(outer[:,2],2.4,mode="wrap")
    # The original rim and its tangent make the collarbone surface meet the neck under the same light.
    p1=inner+tangent*.010
    p2=outer*.67+inner*.33
    p2[:,2]+=.0025
    steps=18;t=np.linspace(0,1,steps+1)[:,None,None]
    points=(1-t)**3*inner+3*(1-t)**2*t*p1+3*(1-t)*t*t*p2+t**3*outer
    points=np.concatenate((points,points[:,:1]),axis=1)
    cols=len(ring)+1
    i,j=np.indices((steps,cols-1));a=(i*cols+j).ravel()
    f=np.vstack((np.c_[a,a+1,a+cols],np.c_[a+1,a+cols+1,a+cols]))
    xyz=points.reshape(-1,3)
    cn=np.cross(xyz[f[:,1]]-xyz[f[:,0]],xyz[f[:,2]]-xyz[f[:,0]])
    if np.median((cn[:len(ring)]*normals).sum(1))<0:f=f[:,[0,2,1]]
    weights=np.zeros((len(xyz),len(binder.names)))
    weights[:,binder.names.index("torso_link")]=1
    us,vs=np.meshgrid(np.linspace(0,1,cols),np.linspace(0,1,steps+1))
    write_skin(root,"neck_to_clavicles",xyz,np.c_[us.ravel(),vs.ravel()],f,weights,binder,"neck_clay_fabric")
    # Sample the exact pigment of the adjoining UV triangle. The baked strip repeats only at the nape.
    split_uv=data["skin_uv"]
    remap=data["original_subdiv_vertex"]
    uv=np.stack([split_uv[np.flatnonzero(remap==i)[0]] for i in ring])
    source=np.array(Image.open(folder/"skin-color.png").convert("RGB")).astype("f4")
    H,W=source.shape[:2]
    color=sample(source,uv*[W-1,1-H]+[0,H-1])
    n=1024
    angular=np.linspace(0,len(ring),n)
    c=np.stack([np.interp(angular,np.arange(cols),np.r_[color[:,k],color[0,k]]) for k in range(3)],axis=-1)
    c=gaussian_filter1d(c,1.7,axis=0,mode="wrap")
    skin=np.asarray(Image.open(OUT/"clay-hand-pigment.png").convert("RGB"))
    grain=skin[260:516,100:1124].astype("f4")
    grain-=np.median(grain,axis=(0,1))
    t=np.linspace(0,1,256)[:,None,None]
    base=np.array([174,114,81])
    rgb=c[None]*(1-.52*t)+base*.52*t+(.12+.18*t)*np.clip(grain,-31,31)
    Image.fromarray(rgb.clip(0,255).astype("u1")).save(OUT/"neck_clay.png")
    return dict(neck_rim_vertices=len(ring),chest_triangles=len(f),seam_rest_gap_mm=float(np.abs(points[0,:-1]-inner).max()*1000))

