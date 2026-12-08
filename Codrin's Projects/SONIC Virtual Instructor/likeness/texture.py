"""Project photographic appearance across partial views and blend them over multiple scales."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import Delaunay


def step(a,b,x):
    k=np.clip((x-a)/(b-a),0,1)
    return k*k*(3-2*k)


def normalize_exposure(view,skin_ref,hair_ref):
    rgb=view.rgb.astype(np.float32)
    labels=view.labels
    out=rgb.copy()
    for lab,target,amount in [((2,3),skin_ref,.64),((1,),hair_ref,.40)]:
        support=np.isin(labels,lab).astype("f4")
        den=cv2.GaussianBlur(support,(0,0),24)
        mean=cv2.GaussianBlur(rgb*support[...,None],(0,0),24)/np.maximum(.003,den[...,None])
        delta=np.clip(target/np.maximum(7,mean),.60,1.75)**amount
        alpha=cv2.GaussianBlur(support,(0,0),3)[...,None]
        out*=1+alpha*(delta-1)
    return np.clip(out,0,255)


def patches(views,shape,reference):
    """Quilt patches from the observed hair. The back of the haircut has no direct photograph."""
    rng=np.random.default_rng(1932)
    source=[]
    for view in views:
        mask=view.labels==1
        pad=9
        centers=np.argwhere(ndi.distance_transform_edt(mask)>pad*1.45)
        if len(centers)<10:continue
        sample=view.rgb.astype(float)
        sample*=reference/np.maximum(1,np.median(sample[mask],axis=0))
        for y,x in centers[::max(1,len(centers)//400)]:
            patch=sample[y-pad:y+pad,x-pad:x+pad]
            if patch.shape==(pad*2,pad*2,3) and np.std(patch[:,:,0])>3:
                source.append(patch)
    h,w=shape
    out=np.zeros((h+pad*2,w+pad*2,3),"f4")
    weights=np.zeros(out.shape[:2],"f4")
    feather=(.03+np.hanning(pad*2))[:,None]*(.03+np.hanning(pad*2))[None,:]
    for y in range(0,h,10):
        for x in range(0,w,10):
            candidates=rng.integers(0,len(source),size=7)
            existing=out[y:y+2*pad,x:x+2*pad]/np.maximum(.001,weights[y:y+2*pad,x:x+2*pad,None])
            overlap=weights[y:y+2*pad,x:x+2*pad]>.08
            if overlap.any():
                costs=[np.abs(existing[overlap]-source[k][overlap]).mean() for k in candidates]
                chosen=candidates[np.argmin(costs)]
            else:chosen=candidates[0]
            out[y:y+2*pad,x:x+2*pad]+=source[chosen]*feather[...,None]
            weights[y:y+2*pad,x:x+2*pad]+=feather
    return (out/np.maximum(.0001,weights[...,None]))[pad//2:pad//2+h,pad//2:pad//2+w]


def multiband(colors,weights,levels=6):
    sizes=[colors[0].shape[:2]]
    for _ in range(levels):sizes.append(tuple((s+1)//2 for s in sizes[-1]))
    signals=[np.zeros(s+(3,),"f4") for s in sizes]
    energies=[np.zeros(s,"f4") for s in sizes]
    for rgb,weight in zip(colors,weights):
        pyramid=[rgb.astype("f4")];masks=[weight.astype("f4")]
        for _ in range(levels):
            pyramid.append(cv2.pyrDown(pyramid[-1]));masks.append(cv2.pyrDown(masks[-1]))
        for i,(p,w) in enumerate(zip(pyramid,masks)):
            lap=p if i==levels else p-cv2.pyrUp(pyramid[i+1],dstsize=(p.shape[1],p.shape[0]))
            signals[i]+=lap*w[...,None];energies[i]+=w
    bands=[x/np.maximum(1e-7,w[...,None]) for x,w in zip(signals,energies)]
    merged=bands.pop()
    for b in reversed(bands):
        merged=cv2.pyrUp(merged,dstsize=(b.shape[1],b.shape[0]))+b
    return merged


def bake(points,face,views,primary,project,sample):
    grid=cv2.resize(points.astype("float32"),(1024,768),interpolation=cv2.INTER_LINEAR)
    smooth=ndi.gaussian_filter(grid,(3,4,0),mode=("nearest","wrap","nearest"))
    normals=np.cross(np.gradient(smooth,axis=1),np.gradient(smooth,axis=0))
    normals/=np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),1e-6)
    triang=Delaunay(face[:,:2]);query=grid[...,:2].reshape(-1,2)
    simplex=triang.find_simplex(query);inside=simplex>=0
    idx=np.maximum(simplex,0);transform=triang.transform[idx]
    w=np.einsum("nij,nj->ni",transform[:,:2],query-transform[:,2])
    bary=np.c_[w,1-w.sum(1)];tri=triang.simplices[idx]
    face_z=(bary*face[tri,2]).sum(axis=1).reshape(grid.shape[:2])
    support=inside.reshape(grid.shape[:2])*np.exp(-((grid[...,2]-face_z)/2.2)**2)
    x,y,z=grid.transpose(2,0,1)
    az=np.arctan2(x,z+3.4)
    barrier=.62*np.exp(-((z+3.4)/2.8)**2-((y-.4)/3.4)**2)
    front=step(.08,.84,np.cos(az))
    rgb=primary.rgb
    skin=np.median(rgb[primary.labels==3],axis=0).astype("f4")
    hair=np.median(rgb[primary.labels==1],axis=0).astype("f4")
    used=[v for v in views if v.name in (primary.name,"lecture","conversation","profile","interview-16.01")]
    hair_texture=patches(used,grid.shape[:2],hair)
    scalp=step(-5.3,-3.5,y-1.8*np.cos(az)+.9*np.cos(az*2))
    scalp*=1-barrier
    # A high-frequency sample of the interview neck preserves skin grain in unsupported areas.
    skin_pixels=cv2.GaussianBlur(rgb.astype("f4"),(0,0),4)
    grain=(rgb.astype("f4")-skin_pixels)[-105:-82,201:233]
    gy,gx=np.indices(grid.shape[:2])
    grain=cv2.remap(grain,(gx*.4+gy*.09).astype("f4"),(gy*.45).astype("f4"),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    base_skin=skin+np.clip(grain,-8,8)*.6
    base=(scalp[...,None]*hair_texture+(1-scalp[...,None])*base_skin).astype("f4")
    colors=[];weights=[]
    for view in used:
        xy=project(view,grid)
        delta=view.points[:,:2]*[1,-1]-project(view,face)
        offsets=(bary[...,None]*delta[tri]).sum(axis=1).reshape(grid.shape[:2]+(2,))
        # Extend the landmark correction continuously across the facial perimeter.
        support_soft=cv2.GaussianBlur(support.astype("f4"),(0,0),6)
        for c in range(2):
            smooth_offset=cv2.GaussianBlur((offsets[...,c]*support).astype("f4"),(0,0),8)/np.maximum(.001,cv2.GaussianBlur(support.astype("f4"),(0,0),8))
            xy[...,c]+=smooth_offset*support_soft+(offsets[...,c]-smooth_offset)*support*step(.2,.8,support_soft)
        image=normalize_exposure(view,skin,hair)
        # No color samples from an occluder, the background or a shirt.
        mask=np.isin(view.labels,[1,2,3])
        # Ears have a separate anatomical surface projection below. Exclude their
        # source pixels here to prevent a second image appearing on the cheek.
        yy,xx=np.indices(mask.shape)
        if view.name=="lecture":
            ears=[(209,191,20,30)]
        elif view.name=="profile":
            ears=[(99,339,24,45),(377,341,20,44)]
        elif view.name.startswith("interview"):
            face_width=np.linalg.norm(view.points[234,:2]-view.points[454,:2])
            ears=[]
            for side,i in ((-1,234),(1,454)):
                cx,cy=view.points[i,:2]*[1,-1]
                ears.append((cx+side*.047*face_width,cy+.058*face_width,.090*face_width,.179*face_width))
        else:
            ears=[]
        for cx,cy,rx,ry in ears:
            mask&=((xx-cx)/rx)**2+((yy-cy)/ry)**2>1
        if view.name=="conversation":
            yy,xx=np.indices(mask.shape)
            mask&=(xx>np.interp(yy,[0,114,160,230,310],[0,0,110,88,108]))|(yy<112)
        nearest=ndi.distance_transform_edt(~mask,return_distances=False,return_indices=True)
        image=image[tuple(nearest)]
        color=sample(image.astype("f4"),xy)
        border=ndi.distance_transform_edt(mask)-ndi.distance_transform_edt(~mask)
        valid=step(-1,4,sample(border.astype("f4"),xy))
        valid*=step(-1,4,xy[...,0])*step(-1,4,view.rgb.shape[1]-1-xy[...,0])*step(-1,4,xy[...,1])*step(-1,4,view.rgb.shape[0]-1-xy[...,1])
        cosine=np.maximum(0,normals@view.cam[2])
        ix=np.rint(xy[...,0]).astype(int).clip(0,view.rgb.shape[1]-1)
        iy=np.rint(xy[...,1]).astype(int).clip(0,view.rgb.shape[0]-1)
        depth=grid@view.cam[2];zbuf=np.full(view.rgb.shape[:2],-100,dtype=np.float32)
        np.maximum.at(zbuf,(iy,ix),depth)
        visible=1-step(.35,1.5,ndi.maximum_filter(zbuf,3)[iy,ix]-depth)
        if view is primary:
            visible=np.maximum(visible,support_soft)
            weight=(.4+8.5*front**2)*cosine**2
        elif view.name=="interview-16.01":
            weight=(1-.89*front)*cosine**3*.9
        elif view.name=="profile":
            # The high-resolution studio photo is older and has a broad smile. Use only peripheral detail.
            weight=(1-.98*front)*cosine**4*.13
        else:
            weight=(1-.95*front)*cosine**3
        colors.append(color);weights.append((weight*visible*valid).astype("f4"))
    total=np.sum(weights,axis=0)
    confidence=step(.0008,.040,total)
    weights=[weight/np.maximum(.000001,total)*confidence for weight in weights]
    texture=multiband([*colors,base],[*weights,1-confidence])
    # The lecturer's stage-side pinna is unobstructed. Transfer that ear surface to both sides.
    # The conversation profile's nearer ear is covered by a second person's head.
    lecture=next(v for v in views if v.name=="lecture")
    ear_image=normalize_exposure(lecture,skin,hair)
    ear_u=(z+6.0+.12*(y-1.2))/1.65
    ear_v=(y-1.2)/2.72
    ear_xy=np.stack([207.8-15.5*ear_u+3*ear_v,190.0-25.5*ear_v],axis=-1)
    photographic_ear=sample(ear_image.astype("f4"),ear_xy)
    ear_r=np.hypot(ear_u,ear_v)
    ear_alpha=(1-step(.67,1.15,ear_r))*step(5.9,7.3,np.abs(x))
    texture=texture*(1-ear_alpha[...,None])+photographic_ear*ear_alpha[...,None]
    # The rear UV seam is outside all cameras. Crossfade opposite ends of the hair atlas.
    for i in range(40):
        a=.5*(1-step(0,39,i))
        left,right=texture[:,i].copy(),texture[:,-1-i].copy()
        texture[:,i]=(1-a)*left+a*right
        texture[:,-1-i]=(1-a)*right+a*left
    return np.flipud(np.clip(texture,0,255).astype("u1")).copy(),float(np.mean(confidence>.5))
