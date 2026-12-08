"""Bake original non-photographic clay pigment onto the styled landmark-fitted face."""
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

def surface_map(v, f, uv, fu, size=900):
    pos=np.full((size,size,3),np.nan,np.float32)
    quv=uv.copy()
    quv[:,1]=1-quv[:,1]
    quv*=size-1
    for ids,tex in zip(f,fu):
        a,b,c=quv[tex]
        lo=np.maximum(np.floor(np.min((a,b,c),axis=0)).astype(int),0)
        hi=np.minimum(np.ceil(np.max((a,b,c),axis=0)).astype(int),size-1)
        if (hi<lo).any():
            continue
        y,x=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        ux,uy=(b-a);vx,vy=(c-a)
        area=ux*vy-uy*vx
        if abs(area)<1e-8:
            continue
        px=x-a[0];py=y-a[1];w=(px*vy-py*vx)/area;z=(ux*py-uy*px)/area
        good=(w>=-.015)&(z>=-.015)&(w+z<=1.015)
        out=v[ids[0]]+w[...,None]*(v[ids[1]]-v[ids[0]])+z[...,None]*(v[ids[2]]-v[ids[0]])
        dst=pos[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        dst[good]=out[good]
    bad=np.isnan(pos[...,0])
    idx=distance_transform_edt(bad,return_distances=False,return_indices=True)
    return pos[tuple(idx)]

def skin(path, v, f, uv,fu, lm):
    xyz=surface_map(v,f,uv,fu)
    x,y,z=xyz.transpose(2,0,1);absx=abs(x)
    def g(x0,y0,rx,ry):
        return np.exp(-((absx-x0)/rx)**2-((y-y0)/ry)**2)
    front=np.clip((z+.010)/.045,0,1)
    color=np.empty_like(xyz);color[:]=[222,178,146]
    def tint(rgb,alpha):
        nonlocal color
        a=np.clip(alpha,0,1)[...,None]
        color=color*(1-a)+np.array(rgb)*a
    tint([240,194,151],g(.010,.064,.075,.055)*.64*front)
    tint([210,152,128],g(.043,-.012,.024,.020)*.23*front)
    tint([218,151,131],g(0,-.014,.015,.018)*.30*front)
    tint([161,116,115],g(.032,.010,.021,.008)*.41*front)
    tint([197,136,122],g(.031,.028,.023,.007)*.49*front)
    tint([221,157,137],g(.022,-.062,.05,.029)*.42*front)
    outer=1/(1+np.exp(np.clip(-(absx-.062)/.004,-45,45)))
    tint([208,132,116],outer*np.exp(-((y+.013)/.031)**2)*.50)
    # Upper/lower vermilion contours come from the professor's fitted mouth landmarks.
    def line(ids):
        a=np.array([lm[i] for i in ids if i in lm]);a=a[np.argsort(a[:,0])]
        return np.interp(x,a[:,0],a[:,1])
    top=line((61,40,37,0,267,270,291));low=line((61,91,84,17,314,321,291))
    mid=line((78,80,82,13,312,310,308))
    width=(lm[291][0]-lm[61][0])/2
    lip = np.minimum((top-y+.00045)/.00135,(y-low+.00055)/.00125)
    lip*=np.clip((width+.001-absx)/.002,0,1)
    tint([204,147,132],np.clip(lip,0,1)*front*.90)
    tint([168,117,103],np.clip(lip,0,1)*np.clip((y-mid)/.002+.25,0,1)*front*.60)
    tint([238,160,141],np.clip(lip,0,1)*np.exp(-((y-low-.0015)/.0014)**2)*front*.50)
    # Broad, softly painted fold below the cheek. The eyelid and brow have their own geometry.
    fold=.010+.019*np.clip((-y-.022)/.031,0,1)
    crease=np.exp(-((absx-fold)/.00145)**2)*np.exp(-((y+.036)/.014)**2)
    tint([182,126,109],crease*front*.39)
    for height,length in ((.061,.026),(.069,.034)):
        edge=height+.0022*(absx/.035)**2+.0007*np.sin(118*x)
        tint([185,137,114],np.exp(-((y-edge)/.00085)**2-(x/length)**4)*front*.18)
    from character.stylized.reference_paint import paint
    color+=paint(xyz,lm)
    rng=np.random.default_rng(406)
    fleck=rng.normal(0,1.25,x.shape)+gaussian_filter(rng.normal(0,9,x.shape),3.)
    color+=fleck[...,None]
    Image.fromarray(np.clip(color,0,255).astype('u1')).save(path)

