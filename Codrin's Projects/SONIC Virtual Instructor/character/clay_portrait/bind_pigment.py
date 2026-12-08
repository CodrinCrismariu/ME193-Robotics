"""Preserve a textured colored sculpt in MuJoCo's single-texture material model."""
from io import BytesIO
import math
import numpy as np
from PIL import Image
from character.clay_portrait.bind_source import display_rgb

def modulate(pixels,weight):
    rgb=pixels[...,:3].astype("f4")/255
    linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    out=np.empty(pixels.shape,"u1")
    out[...,:3]=np.rint(display_rgb(linear*weight[...,:3])*255).astype("u1")
    out[...,3]=np.rint(pixels[...,3]*weight[...,3]).astype("u1")
    return out


def combined(part):
    """Use full-density UV charts on constant-color faces and interpolate each thin side wall."""
    img=np.asarray(Image.open(BytesIO(part.texture)).convert("RGBA"))
    h,w=img.shape[:2];size=np.array([w,h]);xy=part.uv*size
    lo=np.maximum(np.floor(xy.min(0)).astype(int)-2,0)
    hi=np.minimum(np.ceil(xy.max(0)).astype(int)+2,size)
    width,height=hi-lo;crop=img[lo[1]:hi[1],lo[0]:hi[0]]
    tri=part.faces;col=part.colors[tri];static=np.max(np.ptp(col,axis=1),axis=1)<1.e-5
    unique,ix=np.unique(col[static,0],axis=0,return_inverse=True)
    if len(unique)>24:
        static[:]=False;unique=np.empty((0,4));ix=np.empty(0,int)
    other=np.flatnonzero(~static);tile=8
    atlas_w=max(int(width*len(unique)),int(np.ceil(np.sqrt(len(other))))*tile,tile)
    chart_h=int(height) if len(unique) else 0
    cols=atlas_w//tile;atlas_h=chart_h+math.ceil(len(other)/cols)*tile
    atlas=np.zeros((atlas_h,atlas_w,4),"u1");uv=np.empty((len(tri),3,2))
    for i,paint in enumerate(unique):
        atlas[:height,i*width:(i+1)*width]=modulate(crop,paint)
    if len(ix):
        pixel=(xy[tri[static]]-lo)
        pixel[:,:,0]+=ix[:,None]*width
        uv[static]=pixel
    if len(other):
        u=np.arange(len(other))%cols*tile;v=np.arange(len(other))//cols*tile+chart_h
        orig=xy[tri[other]]-.5;color=col[other]
        for j in range(tile):
            for i in range(tile):
                a=np.clip((i-.75)/(tile-2.5),0,1);b=np.clip((j-.75)/(tile-2.5),0,1)
                if a+b>1:a,b=a/(a+b),b/(a+b)
                bary=np.array([1-a-b,a,b])
                px=np.clip(np.einsum("i,nij->nj",bary,orig),[0,0],[w-1,h-1])
                low=px.astype(int);high=np.minimum(low+1,[w-1,h-1]);frac=px-low
                x0,y0=low.T;x1,y1=high.T;fx,fy=frac.T
                source=(1-fy[:,None])*((1-fx[:,None])*img[y0,x0]+fx[:,None]*img[y0,x1])+fy[:,None]*((1-fx[:,None])*img[y1,x0]+fx[:,None]*img[y1,x1])
                atlas[v+j,u+i]=modulate(source,np.einsum("i,nij->nj",bary,color))
        uv[other]=np.stack((np.stack([u+1.25,u+tile-1.25,u+1.25],axis=1),
                            np.stack([v+1.25,v+1.25,v+tile-1.25],axis=1)),axis=-1)
    uv/=np.array([atlas_w,atlas_h])
    corners=np.column_stack((tri.ravel(),np.rint(uv.reshape(-1,2)*1.e8).astype(int)))
    _,first,remap=np.unique(corners,axis=0,return_inverse=True,return_index=True)
    return tri.ravel()[first],remap.reshape(-1,3).astype("i4"),uv.reshape(-1,2)[first].astype("f4"),Image.fromarray(atlas)
