"""Subdivide the anatomical head and fit a volumetric short hairstyle to segmented views."""
import io
import zipfile
import hashlib
import pickle
import cv2
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation
from scipy import ndimage as ndi
from numba import njit
from build import sample, project, soft


@njit(cache=True)
def raster(p,f,depth,width,height):
    ids=np.full((height,width),-1,np.int32)
    bary=np.zeros((height,width,3),np.float32)
    z=np.full((height,width),-1.e8,np.float32)
    for t in range(len(f)):
        a,b,c=f[t]
        x0,y0=p[a];x1,y1=p[b];x2,y2=p[c]
        det=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(det)<1.e-8:continue
        for v in range(max(0,int(np.floor(min(y0,y1,y2)))),min(height-1,int(np.ceil(max(y0,y1,y2))))+1):
            for u in range(max(0,int(np.floor(min(x0,x1,x2)))),min(width-1,int(np.ceil(max(x0,x1,x2))))+1):
                x=u+.5;y=v+.5
                a0=((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/det
                a1=((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/det
                a2=1-a0-a1
                if min(a0,a1,a2)<-.0001:continue
                value=a0*depth[a]+a1*depth[b]+a2*depth[c]
                if value>z[v,u]:
                    ids[v,u]=t;z[v,u]=value
                    bary[v,u,0]=a0;bary[v,u,1]=a1;bary[v,u,2]=a2
    return ids,bary,z


def split(f,vcount,smooth):
    n=len(f);edge=np.stack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]),axis=1)
    e,rev=np.unique(np.sort(edge.reshape(-1,2),axis=1),axis=0,return_inverse=True)
    rev=rev.reshape(n,3);mid=rev+vcount
    out=np.vstack((np.stack([f[:,0],mid[:,0],mid[:,2]],axis=1),np.stack([f[:,1],mid[:,1],mid[:,0]],axis=1),
                   np.stack([f[:,2],mid[:,2],mid[:,1]],axis=1),mid))
    rows=list(range(vcount));cols=list(range(vcount));weights=[1.]*vcount
    if smooth:
        adjacency=[set() for i in range(vcount)]
        for a,b in e:adjacency[a].add(b);adjacency[b].add(a)
        for i,adj in enumerate(adjacency):
            if adj:
                beta=3/(8*len(adj)) if len(adj)>3 else 3/16
                weights[i]=1-len(adj)*beta
                rows.extend([i]*len(adj));cols.extend(adj);weights.extend([beta]*len(adj))
    for i,(a,b) in enumerate(e):
        rows.extend((vcount+i,vcount+i));cols.extend((a,b));weights.extend((.5,.5))
    if smooth:
        count=np.bincount(rev.ravel(),minlength=len(e));valid=count==2
        offsets=(weights.__len__()-2*len(e))
        for i in np.flatnonzero(valid):
            weights[offsets+2*i]=weights[offsets+2*i+1]=.375
        for corner in range(3):
            use=valid[rev[:,corner]]
            rows.extend((rev[use,corner]+vcount).tolist());cols.extend(f[use,(corner+2)%3].tolist())
            weights.extend([.125]*int(use.sum()))
    transform=coo_matrix((weights,(rows,cols)),shape=(vcount+len(e),vcount)).tocsr()
    return out.astype(np.int32),transform


def at_vertices(cam,mesh,faces,normals):
    xy=project(cam,mesh)
    dep=(mesh@cam.cam[2]).astype("f4")
    _,_,zbuf=raster(xy.astype("f4"),faces,dep,cam.rgb.shape[1],cam.rgb.shape[0])
    ii=np.rint(xy).astype(int)
    z=zbuf[ii[:,1].clip(0,zbuf.shape[0]-1),ii[:,0].clip(0,zbuf.shape[1]-1)]
    vis=(1-soft(.32,1.4,z-dep))*np.maximum(0,normals@cam.cam[2])
    return xy,vis,zbuf


def anatomical_regions(model,sub):
    from fit import BASE
    archive=BASE/"models/flame-masks.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest()!="c196afebe600b360d8b905e0f777f997a6de73e481d328503edc324924c5dd31":
        raise ValueError("Unverified FLAME vertex regions")
    class IndexFile(pickle.Unpickler):
        def find_class(self,module,name):
            permitted={("numpy.core.multiarray","_reconstruct"):np.core.multiarray._reconstruct,
                       ("numpy","ndarray"):np.ndarray,("numpy","dtype"):np.dtype}
            return permitted[(module,name)]
    with zipfile.ZipFile(archive) as z:
        groups=IndexFile(io.BytesIO(z.read("FLAME_masks.pkl")),encoding="latin1").load()
    ear=np.zeros(len(model.v))
    ear[np.r_[groups["left_ear"],groups["right_ear"]]]=1
    return sub@ear


def anatomy(model,cams,primary):
    # Keep the expression seen in the neutral interview frame but allow the speech rig to open the jaw.
    neutral=model.local(primary)
    f,sub=split(model.f,len(neutral),True)
    fuv,uvsub=split(model.fuv,len(model.uv),False)
    uv=uvsub@model.uv
    jaw=sub@model.jw
    ear=anatomical_regions(model,sub)
    pos=sub@neutral
    normals=trimesh.Trimesh(pos,f,process=False).vertex_normals.copy()
    x,y,z=pos.T
    angle=np.abs(np.arctan2(x,z+4.8))
    hairline=np.interp(angle,[0,.65,1.3,1.7,2.2,np.pi],[7.8,6.2,3.1,.4,-2.3,-4.2])
    hair_base=soft(hairline-.7,hairline+.65,y)
    bald=np.zeros(len(pos));sum_w=np.zeros(len(pos));thickness=np.zeros(len(pos));support=np.zeros(len(pos))
    chosen=[c for c in cams if c.name in (primary.name,"stagewide","manifold","lecture","conversation","profile","interview-16.01")]
    for cam in chosen:
        posed=sub@model.local(cam)
        xy,vis,zbuf=at_vertices(cam,posed,f,normals)
        mask=(cam.labels==1).astype("f4")
        labels=sample(cv2.GaussianBlur(mask,(0,0),1.6),xy)
        # The attendee in front of the near-profile photograph hides one ear and temple.
        if cam.name=="conversation":
            vis*=soft(89,111,xy[:,0])+((xy[:,1]<114)&(xy[:,0]<89))
        if cam.name=="profile":vis*=.25
        if cam.name=="manifold":vis*=.50
        if cam is primary:vis*=3.5
        bald+=labels*vis;sum_w+=vis
        dots=np.abs(normals@cam.cam[2])
        tangent=(1-soft(.10,.47,dots))*(y>0)*soft(.005,.20,vis)
        if not tangent.any():continue
        best=np.full(len(pos),-.1)
        for d in np.arange(0,2.9,.16):
            ok=sample(mask,project(cam,posed+d*normals))>.4
            best=np.where(ok,d,best)
        weight=tangent*(best>0)
        thickness+=best*weight;support+=weight
    hair=(bald+hair_base*.35)/(sum_w+.35)
    protect=1-soft(-.4,2.2,z)*soft(0,2.2,3.8-y)
    nape_limit=soft(-5.5,-4.3,y)
    hair=soft(.18,.78,hair)*protect*nape_limit*(1-.99*ear)
    measured=(thickness+.65*(.66+.70*soft(3,12,y)))/(support+.65)
    disp=normals*((.26+measured*.88)*hair)[:,None]
    # Diminish shell-like transitions through the temporal hairline and smooth anatomical neighbors.
    offs=trimesh.smoothing.laplacian_calculation(trimesh.Trimesh(pos,f,process=False),equal_weight=True)
    for _ in range(3):disp=.60*disp+.40*(offs@disp)
    pos+=disp
    # The true FLAME torso is wider than the G1 collar. Ease its neck into the shirt.
    join=-3.3-5.8*soft(-8,2,z)
    blend=1-soft(join-4.7,join,y)
    center_z=-5.25
    ellipse=np.sqrt((pos[:,0]/4.12)**2+((pos[:,2]-center_z)/4.05)**2)
    taper=1-blend*(1-1/np.maximum(1,ellipse))
    shifted=pos.copy()
    shifted[:,0]*=taper;shifted[:,2]=center_z+(pos[:,2]-center_z)*taper
    neckshift=shifted-pos;pos=shifted
    # Retain a short length below the modeled collar for all supported neck rotations.
    retained=np.ones(len(f),bool)
    return dict(pos=pos,f=f[retained],uv=uv,fuv=fuv[retained],sub=sub,disp=disp,neckshift=neckshift,
                jaw=jaw,hair=hair,ear=ear,chosen=chosen,neutral=neutral)
