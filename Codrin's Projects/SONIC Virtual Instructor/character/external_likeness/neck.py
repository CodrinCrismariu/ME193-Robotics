"""Continue the generator's measured neck cross-sections invisibly underneath the polo."""
import numpy as np
from scipy import ndimage
from PIL import Image
from character.external_likeness.skin import write


def intersect(pos,faces,uv,weights,center,height,angles,image,color):
    """Find the visible exterior of a triangle/plane slice at each angular ray."""
    z=pos[:,2]
    cross=faces[(z[faces].min(1)<height)&(z[faces].max(1)>=height)]
    if not len(cross):raise ValueError("No exterior neck slice at this height.")
    corners=[];attributes=[]
    spans=np.column_stack((uv,weights)) if uv is not None else np.column_stack((np.zeros((len(pos),2)),weights))
    for a,b in ((0,1),(1,2),(2,0)):
        start,end=cross[:,a],cross[:,b]
        active=(z[start]<height)!=(z[end]<height)
        t=(height-z[start])/np.where(z[start]==z[end],1,z[end]-z[start])
        p=pos[start,:2]+t[:,None]*(pos[end,:2]-pos[start,:2])
        attr=spans[start]+t[:,None]*(spans[end]-spans[start])
        corners.append(p);attributes.append(attr)
        if a==0:valid=active[:,None]
        else:valid=np.column_stack((valid,active))
    pairs=np.argsort(~valid,axis=1)[:,:2];row=np.arange(len(cross))[:,None]
    seg=np.stack(corners,axis=1)[row,pairs];value=np.stack(attributes,axis=1)[row,pairs]
    origin=seg[:,0]-center;edge=seg[:,1]-seg[:,0]
    radii=[];colors=[];skin=[]
    def determinant(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
    image=np.asarray(image.convert("RGB"),dtype=float) if image is not None else None
    for angle in angles:
        direction=np.array([np.cos(angle),np.sin(angle)])
        denom=determinant(direction,edge);d=np.where(abs(denom)>1e-9,denom,1.)
        t=determinant(origin,edge)/d;s=determinant(origin,direction)/d
        good=(abs(denom)>1e-9)&(t>0)&(s>=-.001)&(s<=1.001)
        if good.any():
            pick=np.argmax(np.where(good,t,-1));p=value[pick,0]+np.clip(s[pick],0,1)*(value[pick,1]-value[pick,0])
            distance=t[pick]
        else:
            a=np.arctan2(origin[:,1],origin[:,0]);pick=np.argmin(abs((a-angle+np.pi)%(2*np.pi)-np.pi))
            p=value[pick,0];distance=np.linalg.norm(origin[pick])
        radii.append(distance);skin.append(p[2:])
        if image is not None and uv is not None:
            h,w=image.shape[:2];x,y=np.asarray([p[0]*(w-1),(1-p[1])*(h-1)]).clip([0,0],[w-1.001,h-1.001])
            i,j=int(x),int(y);fx,fy=x-i,y-j
            rgb=(1-fy)*((1-fx)*image[j,i]+fx*image[j,i+1])+fy*((1-fx)*image[j+1,i]+fx*image[j+1,i+1])
        else:rgb=np.array(color[:3])*255
        colors.append(rgb)
    return np.asarray(radii),np.asarray(colors),np.asarray(skin)


def create(out,pos,faces,uv,image,color,weights,rig):
    low=float(pos[:,2].min())
    if low<-.046:return None
    q=pos[(pos[:,2]>low+.004)&(pos[:,2]<low+.019)]
    if len(q)<24 or np.max(np.ptp(q[:,:2],axis=0))>.17:return None
    center=(np.percentile(q[:,:2],3,axis=0)+np.percentile(q[:,:2],97,axis=0))*.5
    angles=np.linspace(-np.pi,np.pi,257,endpoint=True)
    src_height=np.array([.002,.0045,.007,.010,.014,.019,.025,.032,.042])+low
    rings=[];pixels=[];bone=[]
    for height in src_height:
        r,c,w=intersect(pos,faces,uv,weights,center,height,angles,image,color)
        rings.append(r);pixels.append(c);bone.append(w)
    rings=np.array(rings);pixels=np.array(pixels);bone=np.array(bone)
    # The surface begins within the original neck, shares its exact contours
    # and warm skin at the join, then surrounds the otherwise visible cut cap.
    height=np.array([low+.031,low+.025,low+.019,low+.014,low+.010,low+.007,low+.0045,low+.002,
                     low-.003,low-.012,low-.028,low-.050,min(-.086,low-.075)])
    src_ix=[7,6,5,4,3,2,1,0,0,0,1,2,3]
    mult=np.array([.974,.984,.992,.998,1.001,1.006,1.012,1.013,1.012,.985,.885,.66,.42])
    # Exterior extent of the actual flat base. Its last sliver is inside the
    # continuation, including while the original neck tilts with the head.
    bottom=np.max(rings[:4],axis=0)
    direction=np.column_stack((np.cos(angles),np.sin(angles)));vertices=[];tex=[];values=[]
    for k,z in enumerate(height):
        r=rings[src_ix[k]].copy()
        if k>=7:r=bottom
        r=ndimage.gaussian_filter1d(r,1.,mode="wrap")*mult[k]
        xy=center+r[:,None]*direction
        vertices.append(np.column_stack((xy,np.full(len(angles),z))))
        tex.append(np.column_stack((np.linspace(0,1,len(angles)),np.full(len(angles),1-k/(len(height)-1)))))
        w=bone[src_ix[k]].copy();frac=np.clip((low+.004-z)/.047,0,1)
        w*=1-frac;w[:,rig.names.index("torso_link")]+=frac
        values.append(w)
    n=len(angles);i=np.arange(n-1)
    triangles=[]
    for k in range(len(height)-1):
        a=k*n+i;b=a+1;c=a+n;d=c+1
        triangles.extend((np.c_[a,c,b],np.c_[b,c,d]))
    # Preserve real per-ray color along the contact ring, with a smooth
    # continuation toward the neckline. Below the join no texture is tiled.
    rows=[]
    for k in range(len(height)):
        c=pixels[src_ix[k]].copy()
        if k>=7:
            mix=np.clip((k-7)/5,0,1)
            c=(1-mix)*pixels[0]+mix*(.48*pixels[3]+.52*pixels[5])
            c=ndimage.gaussian_filter1d(c,1.+3*mix,axis=0,mode="wrap")
        rows.append(c)
    from scipy.interpolate import PchipInterpolator
    texture=PchipInterpolator(np.arange(len(rows)),np.asarray(rows),axis=0)(np.linspace(0,len(rows)-1,160))
    name="collar-continuation";Image.fromarray(texture.clip(0,255).astype("u1")).save(out/(name+".png"))
    v=np.vstack(vertices);f=np.vstack(triangles).astype("i4")
    write(out/(name+".skn"),v,f,np.vstack(tex),np.vstack(values),rig.names,rig.bind)
    return dict(name="Neck continuation under the shirt",stem=name,texture=name+".png",linear_rgba=[1,1,1,1],
                mesh_vertices=len(v),triangles=len(f),source_base_z_m=low,extent_z_m=[min(height),max(height)])


def refresh(folder):
    """Rebuild only the connector, retaining the exact persisted external rig and mesh."""
    import json,struct,tempfile
    from pathlib import Path
    from types import SimpleNamespace
    from character.external_likeness.skin import donor
    folder=Path(folder);metadata=json.loads((folder/"external.json").read_text());part=metadata["surfaces"][0]
    path=folder/(part["stem"]+".skn");p,names,bind,weights=donor(path)
    with path.open("rb") as f:
        n,nu,nf,nb=struct.unpack("<4i",f.read(16));f.seek(16+n*12)
        uv=np.frombuffer(f.read(nu*8),"<f4").reshape(-1,2).copy();uv[:,1]=1-uv[:,1]
        tri=np.frombuffer(f.read(nf*12),"<i4").reshape(-1,3)
    image=Image.open(folder/part["texture"]) if part["texture"] else None
    rig=SimpleNamespace(names=names,bind=bind)
    with tempfile.TemporaryDirectory(dir=folder) as work:
        out=Path(work);support=create(out,p,tri,uv,image,part["linear_rgba"],weights,rig)
        metadata["collar_support"]=[support] if support else []
        for q in out.iterdir():q.replace(folder/q.name)
        temp=out/"external.json";temp.write_text(json.dumps(metadata,indent=2),encoding="utf-8");temp.replace(folder/temp.name)


if __name__=="__main__":
    import sys
    refresh(sys.argv[1])
