"""Subdivide the continuous head and recover the hair silhouette and visible sculpt relief."""
import sys
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.sparse import eye
import trimesh
from character.stylized.sculpt import ROOT,load_uv,smooth
from character.stylized.clay_fit import CTR,rough_hair,sample
from character.stylized.geometry import unit
sys.path.insert(0,str(ROOT/"character/likeness"))
from flame_surface import split,raster

def normals(v,f):
    n=trimesh.Trimesh(v,f,process=False).vertex_normals.copy()
    return unit(n)

def depthmap(c,v,f):
    xy=c.project(v).astype("f4")
    dep=(v@c.R[2]).astype("f4")
    _,_,depth=raster(xy,f,dep,c.rgb.shape[1],c.rgb.shape[0])
    return depth

def inflate_hair(v,views,eye_mask):
    direct=unit(v-CTR)
    region=rough_hair(v)*(1-eye_mask)
    # The head outlines constrain the largest supported radial expansion. A prior regularizes
    # rays between the discrete observation angles, particularly near the pole.
    scores=np.zeros(len(v));covers=np.zeros(len(v))
    for c in views:
        angle=np.maximum(0,direct@c.R[2])**4
        scores+=angle*sample((c.labels==1).astype("f4"),c.corrected(v));covers+=angle
    measured=smooth(.23,.73,scores/np.maximum(.001,covers))
    region=np.maximum(region,.92*measured*smooth(-.08,-.027,v[:,1]))*(1-eye_mask)
    radius=np.full(len(v),.031)
    active=region>.001
    for c in views:
        mask=c.foreground
        signed=ndi.distance_transform_edt(mask)-ndi.distance_transform_edt(~mask)
        uv=c.project(v[active]);ray=direct[active]
        d=sample(signed.astype("f4"),uv)
        # Estimate the derivative of the silhouette distance along the projected 3-D ray.
        end=sample(signed.astype("f4"),c.project(v[active]+.0025*ray))
        grad=(d-end)/(.0025*c.scale)
        change=np.where(grad>.44,d/(np.maximum(grad,.2)*c.scale),.038)
        radius[active]=np.minimum(radius[active],np.clip(change,-.003,.036))
    displacement=region*(.82*radius+.18*.0115)
    # The free tips on the forward hairline have thickness visible in the elevation studies.
    frontal=np.maximum(0,direct[:,2])**1.1
    tips=smooth(.020,.062,v[:,1])*(1-smooth(.085,.126,v[:,1]))*measured*frontal
    result=v+direct*(displacement+.0075*tips)[:,None]
    space=[]
    for c in views:
        if c.name.startswith("clay-crown"):continue
        mask=c.foreground;has=mask.any(0)
        q=c.project(result)
        col=np.rint(q[:,0]).astype(int).clip(0,mask.shape[1]-1)
        top=np.argmax(mask,axis=0)
        space.append(np.where(has[col],(q[:,1]-top[col])/c.scale,.014))
    lift=np.clip(np.quantile(np.stack(space),.22,axis=0),0,.015)*.76
    result[:,1]+=region*smooth(.42,.89,direct[:,1])*lift
    return result,region

def surface(v,f,eyes,views,levels=2):
    uv,fu=load_uv(f)
    n=len(v);T=eye(n,format="csr");eye_mask=np.zeros(n)
    for ids in eyes:eye_mask[ids]=1
    for i in range(levels):
        fs,A=split(f,T.shape[0],True)
        fu,B=split(fu,len(uv),False)
        uv=B@uv;f=fs;T=A@T
    base=T@v
    eye_part=T@eye_mask>.99
    head,hair=inflate_hair(base,views,eye_part)
    norm=normals(head,f);direction=unit(head-CTR)
    detail=np.zeros(len(head));ws=np.zeros(len(head))
    for c in views:
        xy=c.corrected(head);raw=c.project(head)
        depth=depthmap(c,head,f)
        front=1-smooth(.0011,.008,sample(depth,raw,cv2.INTER_NEAREST)-head@c.R[2])
        angle=np.maximum(0,(.74*norm+.26*direction)@c.R[2])
        visibility=front*angle**5
        cls=sample(c.foreground.astype("f4"),xy)
        weight=visibility*cls*(2.25 if c is views[0] else 1)
        gray=cv2.cvtColor(c.rgb,cv2.COLOR_RGB2GRAY).astype("f4")
        band=cv2.GaussianBlur(gray,(0,0),.9)-cv2.GaussianBlur(gray,(0,0),5.5)
        relief=sample(band,xy)*(.000027+.000085*hair)
        detail+=np.clip(relief,-.0023,.0020)*weight;ws+=weight
    # Keep the pupil, lip seam, and lid edge round and clear during animation.
    x,y,z=base.T
    eyes_lips=np.exp(-((abs(x)-.032)/.016)**6-((y-.022)/.007)**4)+np.exp(-(x/.024)**6-((y+.046)/.0045)**4)
    detail=np.where(eye_part,0,detail/np.maximum(ws,.0001)*(1-.91*np.clip(eyes_lips,0,1)))
    result=head+norm*detail[:,None]
    return dict(geometry=result,base=base,f=f.astype('i4'),uv=uv,fu=fu.astype('i4'),T=T,hair=hair,eye=eye_part,depth=detail)

def display_geometry(v):
    # Tuck the lower anatomical neck under the shirt. The upper head keeps its registered proportions.
    p=v.copy();x,y,z=p.T;neck=smooth(.089,.150,-y)
    p[:,0]=x*(1-.41*neck)
    p[:,2]=z*(1-.24*neck)+.023*neck+.020*neck*smooth(.055,.126,-z)
    p[:,1]=y-.025*neck
    return p
