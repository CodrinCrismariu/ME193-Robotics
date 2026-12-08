"""Bake registered full-color source pixels to one static, occlusion-aware texture atlas."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from character.stylized.clay_fit import sample,CTR
from character.stylized.clay_surface import normals,depthmap,raster
from character.stylized.geometry import unit
from character.stylized.sculpt import smooth

def bake(surf,views,size=1792):
    v,f,uv,fu=surf["geometry"],surf["f"],surf["uv"],surf["fu"]
    pixels=(uv*[size-1,-size+1]+[0,size-1]).astype("f4")
    ids,bary,_=raster(pixels,fu,np.ones(len(uv),"f4"),size,size)
    live=ids>=0;tri=f[ids[live]];b=bary[live].astype("f4")
    def attr(a):
        if a.ndim==1:return np.einsum("ij,ij->i",b,a[tri]).astype("f4")
        return np.einsum("ij,ijk->ik",b,a[tri]).astype("f4")
    xyz=attr(v);normal=unit(attr(normals(v,f)));radial=unit(xyz-CTR)
    hair=attr(surf["hair"]);eye=attr(surf["eye"].astype("f4"))>.90
    offset=np.zeros((len(xyz),3),"f4");low=offset.copy();weights=np.zeros(len(xyz),"f4");best=weights.copy()
    winners=np.zeros(len(xyz),"u1")
    x,y,z=xyz.T
    front=smooth(-.01,.65,radial[:,2])*smooth(-.083,-.065,y)
    ear=smooth(.064,.08,abs(x))*np.exp(-((y+.016)/.04)**4-((z+.057)/.029)**4)
    neckline=smooth(.082,.122,-y)
    necksum=np.zeros_like(low);neckweight=np.zeros_like(weights)
    for i,c in enumerate(views):
        # Compute calibrated texture coordinates per vertex and perspectively visible maximum depth.
        xy=attr(c.corrected(v).astype("f4"));raw=attr(c.project(v).astype("f4"));depth=depthmap(c,v,f)
        view_depth=xyz@c.R[2];visible=1-smooth(.0014,.0085,sample(depth,raw,cv2.INTER_NEAREST)-view_depth)
        mask=c.foreground
        nearest=ndi.distance_transform_edt(~mask,return_distances=False,return_indices=True)
        dist=ndi.distance_transform_edt(mask)-ndi.distance_transform_edt(~mask)
        rgb=c.rgb[tuple(nearest)].astype("f4")
        # Match the global exposure of the two drawings cautiously; retain their painted color variation.
        base=cv2.GaussianBlur(rgb,(0,0),3.0)
        painted=sample(rgb,xy,cv2.INTER_CUBIC);broad=sample(base,xy,cv2.INTER_LINEAR)
        orientation=unit(normal*(1-.45*hair[:,None])+radial*(.45*hair[:,None]))
        cos=np.maximum(0,orientation@c.R[2])
        w=(.0009+cos**5.5)*visible*smooth(-6,2,sample(dist.astype("f4"),xy))
        # Preserve the original frontal sculpt's optical details and mouth on the revealed plane.
        if c is views[0]:w*=1+9.5*front**2*(1-.85*hair)
        if c.name.startswith("clay-crown"):
            w*=4.5*hair**2*smooth(.0,.68,orientation[:,1])*smooth(.01,.063,y)
        if abs(c.angle)>70 and abs(c.angle)<110:w*=1.25
        if abs(c.angle)>115:w*=1.28
        if c.name in ("clay-reverse-2","clay-right-2"):
            near=(x>0) if c.name=="clay-reverse-2" else (x<0)
            w*=1+17*ear*near
        # Lower-neck rays can land on a shirt in the side or rear drawing. Pull them from that
        # same drawing's visible warm neck, with angular weights around the true circumference.
        ny,nx=np.indices(mask.shape);red,green,blue=c.rgb.astype("f4").transpose(2,0,1)
        if c.name=="clay-reverse-3":top_neck,end_neck=.556,.655
        elif abs(c.angle)>110:top_neck,end_neck=.555,.635
        elif abs(c.angle)>70:top_neck,end_neck=.645,.718
        elif abs(c.angle)>20:top_neck,end_neck=.643,.751
        else:top_neck,end_neck=.64,.798
        neckmask=(mask&(red>green*1.095)&(green>blue*1.073)&(red>59)&
                  (ny>top_neck*len(mask))&(ny<end_neck*len(mask)))
        if neckmask.any() and not c.name.startswith("clay-crown"):
            close=ndi.distance_transform_edt(~neckmask,return_distances=False,return_indices=True)
            nc=sample(c.rgb[tuple(close)].astype("f4"),xy)
            neckdir=unit(np.column_stack((x,np.zeros_like(x),z+.052)))
            nw=np.maximum(.01,np.maximum(0,neckdir@c.R[2])**3)
            necksum+=nw[:,None]*nc;neckweight+=nw
        # The eyeballs are separate rigid surfaces. A live gaze rotates the actual frontal eye patch.
        if c is views[0]:
            for ring in ((33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246),
                         (263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466)):
                outline=np.rint(c.points[np.array(ring),:2]).astype("i4")
                aperture=np.zeros(mask.shape,"u1");cv2.fillPoly(aperture,[outline],255)
                pin=sample(cv2.GaussianBlur(aperture,(0,0),.65),xy[eye]).astype("f4")/255.
                # The small uncovered area receives the light paper-clay sclera typical of this sheet.
                region=(xyz[eye,0]<0) if ring[0]==33 else (xyz[eye,0]>=0)
                local=np.flatnonzero(eye)[region];a=pin[region,None]
                painted[local]=painted[local]*a+np.array([177,155,130])*(1-a)
                broad[local]=painted[local]
            w[eye]=1
        else:w[eye]=0
        low+=w[:,None]*broad;weights+=w
        stronger=w>best
        offset[stronger]=painted[stronger]-broad[stronger]
        winners[stronger]=i+1;best[stronger]=w[stronger]
    observed=weights>.00009
    value=low/np.maximum(.00001,weights[:,None])+offset
    value=value*(1-neckline[:,None])+necksum/np.maximum(.001,neckweight[:,None])*neckline[:,None]
    weights=np.maximum(weights,neckline*neckweight)
    full=np.zeros((size,size,3),"u1");full[live]=np.clip(value,0,255).astype("u1")
    known=np.zeros(live.shape,bool);known[live]=weights>.00009
    inds=ndi.distance_transform_edt(~known,return_distances=False,return_indices=True)
    result=full[tuple(inds)]
    stats=dict(surface_texels=int(live.sum()),directly_observed_fraction=float(observed.mean()),
               covered_including_neck_extension_fraction=float(known.sum()/live.sum()),
               dominant_texture_texels={c.name:int(np.sum(winners==i+1)) for i,c in enumerate(views)})
    return result,stats
