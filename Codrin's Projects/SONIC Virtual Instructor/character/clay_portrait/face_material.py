"""Estimate warm, matte clay pigment from registered skin, with ocular and brow surfaces separated."""
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

from character.clay_portrait.face_fit import OUT, BROWS, UPPER, LOWER, base_fit, sample, smooth, raster
from character.stylized.geometry import unit


def erase(mask,points,dilation=0):
    polygon=np.rint(points).astype("i4");cv2.fillPoly(mask,[polygon],1)
    if dilation:
        cv2.polylines(mask,[polygon],True,1,dilation*2+1)


def color_panel(cam):
    rgb=cam.rgb;h,w=rgb.shape[:2]
    keep=(cam.labels==3)&(rgb[:,:,0]>rgb[:,:,1]*1.05)
    if cam.points.size:
        remove=np.zeros((h,w),"u1")
        for side in BROWS:
            erase(remove,cam.points[UPPER[side]+LOWER[side][::-1],:2],2)
            a,b=BROWS[side];erase(remove,cam.points[a+b[::-1],:2],4)
        p=cam.points
        erase(remove,p[[78,81,13,311,308,318,14,88],:2],2)
        for ring in ([98,97,99,60],[327,326,328,290]):
            erase(remove,p[ring,:2],2)
        keep&=~remove.astype(bool)
    # Extreme highlights and black-cavity samples carry illumination instead of diffuse skin color.
    mean=rgb.mean(2)
    keep&=(mean>45)&(mean<238)
    idx=ndi.distance_transform_edt(~keep,return_distances=False,return_indices=True)
    clean=rgb[tuple(idx)].astype("f4")
    # Bilateral smoothing preserves the mouth's color while reducing fingerprints and exposure wrinkles.
    color=cv2.bilateralFilter(clean,9,14,5)
    broad=cv2.GaussianBlur(color,(0,0),8.2)
    lum=.28*broad[:,:,0]+.59*broad[:,:,1]+.13*broad[:,:,2]
    detail=color-broad
    d_lum=detail@np.array([.28,.59,.13],"f4")
    # Compress old shading and retain low-frequency warm/cool pigment. Studio lamps shade the new mesh.
    target=np.array([178,121,91],"f4")
    mean=np.array([187,139,109],"f4")
    chroma=broad-lum[:,:,None]
    base_chroma=mean-(mean@np.array([.28,.59,.13],"f4"))
    pigment=target+(.80*(lum-148))[:,:,None]+.98*(chroma-base_chroma)
    pigment+=.37*cv2.GaussianBlur(detail-d_lum[:,:,None],(0,0),1.5)+.43*cv2.GaussianBlur(d_lum,(0,0),1.75)[:,:,None]
    return np.clip(pigment,0,255).astype("f4"),keep


def main(size=1536):
    q=np.load(OUT/"fitted-surface.npz");v=q["vertices"];f=q["faces"];uv=q["uv"];fu=q["uv_faces"]
    _,cams=base_fit();from character.stylized.clay_surface import normals
    normal=normals(v,f)
    p=(uv*[size-1,1-size]+[0,size-1]).astype("f4")
    ids,bary,_=raster(p,fu.astype("i4"),np.ones(len(uv),"f4"),size,size)
    keep=ids>=0;tri=f[ids[keep]];b=bary[keep]
    xyz=np.einsum("ij,ijk->ik",b,v[tri]).astype("f4");ns=unit(np.einsum("ij,ijk->ik",b,normal[tri])).astype("f4")
    x,y,z=xyz.T;skin=np.array([180,124,93],"f4")
    num=np.broadcast_to(skin,(len(xyz),3)).copy()*.17;den=np.full(len(xyz),.17,"f4")
    for cam in [c for c in cams if c.name in {"clay-reverse-0","clay-reverse-1","clay-reverse-2","clay-right-1","clay-right-2"}]:
        paint,seen=color_panel(cam)
        xy=cam.project(v).astype("f4");dep=(v@cam.R[2]).astype("f4")
        _,_,zbuf=raster(xy,f.astype("i4"),dep,cam.rgb.shape[1],cam.rgb.shape[0])
        pixel=cam.project(xyz).astype("f4");sd=sample(zbuf,pixel,cv2.INTER_NEAREST)-xyz@cam.R[2]
        cos=np.maximum(0,ns@cam.R[2]);visible=1-smooth(.0014,.007,sd)
        weight=cos**4*visible*sample(cv2.GaussianBlur((cam.labels==3).astype("f4"),(0,0),2),pixel)
        if cam.name=="clay-reverse-0":weight*=2.7
        if abs(cam.angle)>70:
            # The eye and brow regions in the profile panels are often undetected by the landmarker.
            mask=np.exp(-((abs(x)-.038)/.027)**4-((y-.028)/.022)**4)*smooth(.0,.024,z)
            weight*=1-.97*mask
        num+=weight[:,None]*sample(paint,pixel);den+=weight
    result=num/den[:,None]
    # Clean material around both rims and the recessed alae. The nose and lids cast their own shadows.
    front=cams[0];xy=front.project(xyz)
    lips=np.zeros(front.labels.shape,"u1")
    cfg=[61,40,37,0,267,270,291,321,314,17,84,91]
    erase(lips,front.points[cfg,:2])
    lip_filter=sample(cv2.GaussianBlur(lips.astype("f4"),(0,0),1.75),xy)*smooth(.029,.047,z)
    result=result*(1-.52*lip_filter[:,None])+np.array([156,78,67],"f4")*(.52*lip_filter[:,None])
    # Find the returning inner oral walls using their actual depth behind the rest lip rim,
    # orientation and occlusion. This pigment is revealed by the moving jaw in the G1.
    from character.clay_portrait.face_parts import lip_curves
    rims=lip_curves(q["landmarks"]);upper=rims["lip_upper"];lower=rims["lip_lower"]
    hm=.5*(np.interp(x,upper[:,0],upper[:,1])+np.interp(x,lower[:,0],lower[:,1]))
    dm=.5*(np.interp(x,upper[:,0],upper[:,2])+np.interp(x,lower[:,0],lower[:,2]))
    xpos=smooth(upper[0,0]-.004,upper[0,0]+.001,x)*(1-smooth(upper[-1,0]-.001,upper[-1,0]+.004,x))
    depth_delta=dm-z
    dep=(v@front.R[2]).astype("f4");pv=front.project(v).astype("f4")
    _,_,buf=raster(pv,f.astype("i4"),dep,front.rgb.shape[1],front.rgb.shape[0])
    occlusion=sample(buf,xy,cv2.INTER_NEAREST)-xyz@front.R[2]
    returning=np.maximum(smooth(.00040,.0023,occlusion),1-smooth(.08,.49,ns@front.R[2]))
    mouth=xpos*np.exp(-((y-hm)/.012)**4)*smooth(-.0003,.0035,depth_delta)*returning
    mouth*=smooth(.006,.021,z)
    rose=np.array([117,55,54],"f4")
    result=result*(1-.91*mouth[:,None])+rose*(.91*mouth[:,None])
    # Warm actual nasal recesses at the two tiny measured apertures; the intervening tip remains skin.
    px,py=xy.T;nostril=np.zeros(len(xyz),"f4")
    for nx,ny,sgn in ((225.0,357.4,-1.),(264.0,357.9,1.)):
        dx=px-nx;dy=py-ny-sgn*.15*dx
        nostril+=np.exp(-(dx/5.4)**4-(dy/3.0)**4)
    nostril*=smooth(.044,.056,z)
    result=result*(1-.40*nostril[:,None])+np.array([93,45,32],"f4")*(.40*nostril[:,None])
    ears=smooth(.065,.082,abs(x))*np.exp(-((z+.045)/.046)**4-((y+.015)/.046)**4)
    result+=ears[:,None]*np.array([2.0,-3.2,-2.4])
    image=np.zeros((size,size,3),"u1");image[keep]=np.rint(result.clip(0,255)).astype("u1")
    near=ndi.distance_transform_edt(~keep,return_distances=False,return_indices=True)
    Image.fromarray(image[tuple(near)]).save(OUT/"skin-color.png")
    from character.clay_portrait.skin_detail import finish_color
    finish_color(OUT/"skin-color.png")
    print("Baked",size,"square pigment map to",OUT/"skin-color.png",flush=True)


if __name__=="__main__":
    with threadpool_limits(2):main()

