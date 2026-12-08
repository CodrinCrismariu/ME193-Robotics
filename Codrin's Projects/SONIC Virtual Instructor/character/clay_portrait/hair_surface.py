"""Recover a smooth, star-shaped support from the actual scalp and the illustrated head outlines."""
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.sparse.linalg import spsolve

from character.clay_portrait.hair_guides import OUT
from character.clay_portrait.hair_masks import contours
from character.stylized.clay_fit import View,fit_cameras,sample
from character.stylized.clay_views import CANDIDATE
from character.stylized.clay_surface import raster


CENTER=np.array([0.,.016,-.039])


def unit(x):
    return x/np.maximum(1e-10,np.linalg.norm(x,axis=-1,keepdims=True))


def direction(a,p):
    a,p=np.broadcast_arrays(a,p)
    return np.stack((np.sin(p)*np.sin(a),np.cos(p),np.sin(p)*np.cos(a)),axis=-1)


def grid(n,m,wrap=False):
    i,j=np.meshgrid(np.arange(n-1),np.arange(m if wrap else m-1),indexing="ij")
    left=i*m+j
    right=i*m+(j+1)%m
    return np.stack((np.stack((left,left+m,right),axis=-1),np.stack((right,left+m,right+m),axis=-1)),axis=-2).reshape(-1,3).astype("i4")


def bare_radii(verts,faces,phis,azimuth):
    """Raycast the exact finished cranium into a longitude/colatitude atlas.

    Keeping the farthest surface gives the outer dermis even where the native
    character also contains teeth or eyelid geometry. The two longitude copies
    avoid interpolating the front scalp across the rear seam.
    """
    xyz=verts-CENTER
    rad=np.linalg.norm(xyz,axis=1)
    d=unit(xyz)
    a=np.arctan2(d[:,0],d[:,2]);p=np.arccos(np.clip(d[:,1],-1,1))
    width,height=512,440
    limits=2.65
    px=np.stack(((a+np.pi)*width/(2*np.pi),p*height/limits),axis=1)
    slabs=px[faces].copy()
    seam=np.ptp(slabs[:,:,0],axis=1)>width*.5
    angular=slabs[seam,:,0]
    angular[angular<width*.5]+=width
    slabs[seam,:,0]=angular
    triangles=np.arange(len(faces)*3,dtype="i4").reshape(-1,3)
    _,_,buffer=raster(slabs.reshape(-1,2).astype("f4"),triangles,rad[faces].ravel().astype("f4"),width*2,height)
    surface=np.maximum(buffer[:,:width],buffer[:,width:])
    present=surface>0
    near=ndimage.distance_transform_edt(~present,return_distances=False,return_indices=True)
    surface=surface[tuple(near)]
    output=sample(np.column_stack((surface,surface[:,:1])),np.column_stack((np.tile((azimuth+np.pi)*width/(2*np.pi),len(phis)),
                      np.repeat(phis*height/limits,len(azimuth)))))
    return output.reshape(len(phis),len(azimuth))


def frames():
    path=OUT.parent/"face"/"fit-camera-prior.npz"
    if path.is_file():
        with np.load(path,allow_pickle=False) as data:
            v=data["v"];f=data["faces"]; views=[]
            for i,name in enumerate(data["names"]):
                item=np.load(CANDIDATE/"views"/(str(name)+".npz"))
                c=View(str(name),item["rgb"],item["labels"],item["points"],0)
                c.R=data["R"][i];c.scale=float(data["scale"][i]);c.shift=data["shift"][i]
                views.append(c)
    else:
        v,f,_,_,views,_=fit_cameras()
    for c in views:
        path=OUT/"masks"/(c.name+".png")
        if not path.is_file():
            raise FileNotFoundError("Run clay_portrait.hair_masks to produce "+str(path))
        c.mask=np.asarray(Image.open(path))>0
        c.signed=(ndimage.distance_transform_edt(c.mask)-ndimage.distance_transform_edt(~c.mask)).astype("f4")
        ordinary=c.foreground
        c.outline=(ndimage.distance_transform_edt(ordinary)-ndimage.distance_transform_edt(~ordinary)).astype("f4")
        near=ndimage.distance_transform_edt(~c.mask,return_distances=False,return_indices=True)
        c.albedo=c.rgb[tuple(near)]
        c.gray=cv2.cvtColor(c.albedo,cv2.COLOR_RGB2GRAY).astype("f4")
        c.low=cv2.GaussianBlur(c.gray,(0,0),c.scale*.0038)
        normal_file=OUT.parent/"normals"/(c.name+".npz")
        c.shading_normals=np.load(normal_file)["normal"].astype("f4") if normal_file.is_file() else None
        # The soft cross section of an observed lock ends in a narrow recessed seam.
        relief=np.zeros(c.gray.shape,"f4")
        for line in contours(c.name):
            if len(line)<3:
                continue
            mask=np.zeros(c.gray.shape,"u1");cv2.fillPoly(mask,[line],1)
            area=mask.sum()
            if area<.00012*c.scale**2 or area>.0026*c.scale**2 or (c.mask&mask.astype(bool)).sum()<area*.85:
                continue
            dist=cv2.distanceTransform(mask,cv2.DIST_L2,3)/c.scale
            lift=.0034*np.sin(np.minimum(dist/.009,1)*np.pi*.5)**.74
            relief=np.maximum(relief,lift)
        c.relief=relief
    return v,f,views


class Scalp:
    def __init__(self,v,f,views):
        self.views=views
        self.n_az=256;self.n_phi=147;self.pmax=2.54;self.pmin=.003
        self.az=np.linspace(-np.pi,np.pi,self.n_az,endpoint=False)
        phi=np.linspace(self.pmin,self.pmax,self.n_phi)
        self.d=direction(self.az[None,:],phi[:,None])
        rays=self.d.reshape(-1,3)
        fit=OUT.parent/"face"/"fitted-surface.npz"
        if fit.is_file():
            with np.load(fit) as current:
                self.bare=bare_radii(current["vertices"],current["faces"].astype("i4"),phi,self.az)
        else:
            self.bare=bare_radii(v,f,phi,self.az)
        exact=self.bare.copy()
        self.bare=ndimage.gaussian_filter(self.bare,(1.8,2.1),mode=("nearest","wrap"))
        bare=self.bare.ravel()
        boundaries=[]
        for c in views:
            maxoff=np.zeros(len(rays))-.0025
            for increase in np.linspace(-.0025,.025,12):
                test=CENTER+(bare+increase)[:,None]*rays
                visible=sample(c.outline,c.project(test))>=-.65
                maxoff[visible]=increase
            # A ray facing the camera is unconstrained unless it leaves the observed silhouette.
            boundaries.append(maxoff)
        constraints=np.asarray(boundaries)
        offs=np.quantile(constraints,.145,axis=0)
        front=np.maximum(0,rays[:,2])
        crown=np.maximum(0,rays[:,1])
        prior=.005+.003*crown+.0027*front*crown
        expansion=np.clip(.69*offs+.31*prior,.0062,.017)
        target=self.bare+ndimage.gaussian_filter(expansion.reshape(self.n_phi,-1),(2.5,3.0),mode=("nearest","wrap"))
        self.envelope=np.maximum(target,exact+.0055)
        # The radial ray at the ear first meets scalp and then auricle. Continue
        # the temporal scalp behind the helix instead of wrapping hair onto the
        # outside of the ear. The ear emerges in front of the lower-layer sweep.
        temp=CENTER+self.d*self.envelope[...,None]
        ax=np.abs(self.az)[None]
        side=np.exp(-((np.rad2deg(ax)-102)/14.5)**4)*np.exp(-((temp[:,:,1]+.008)/.027)**4)
        maxwidth=np.interp(temp[:,:,1],[-.068,-.040,-.023,-.004,.022,.044],[.057,.062,.066,.071,.075,.080])
        indent=np.maximum(0,np.abs(temp[:,:,0])-maxwidth)/np.maximum(np.abs(self.d[:,:,0]),.3)
        self.envelope-=side*indent
        xyz=CENTER+rays*self.envelope.ravel()[:,None]
        sum_w=np.zeros(len(xyz));sum_m=np.zeros(len(xyz))
        for c in views:
            facing=np.maximum(0,rays@c.R[2])
            w=facing**7
            signed=sample(c.signed,c.project(xyz))
            membership=np.clip(.5+signed/(.005*c.scale),0,1)
            sum_m+=w*membership;sum_w+=w
        belief=sum_m.reshape(self.n_phi,-1)/np.maximum(1e-8,sum_w.reshape(self.n_phi,-1))
        threshold=.47
        reliable=ndimage.binary_closing(belief>threshold,structure=np.ones((7,3)))
        count=np.argmax(reliable[::-1,:],axis=0)
        bound=phi[np.clip(len(phi)-1-count,0,len(phi)-1)]
        # The underlayer follows the denser roots. Free curls and individual nape tips pass over its edge.
        obs=ndimage.gaussian_filter1d(np.clip(bound,.57,2.5),2.6,mode="wrap")
        # Fit one connected hairline. The separate curls carry the small loops
        # seen on the forehead. The cap follows the recession at the temple,
        # passes in front of and then over the auricle, and ends at the nape.
        deg=np.rad2deg(np.abs(self.az))
        outline=PchipInterpolator([0,16,31,43,53,62,70,77,83,88,94,102,110,119,129,140,152,180],
            [.77,.78,.82,.84,.88,.94,1.04,1.24,1.53,1.68,1.60,1.42,1.44,1.81,2.10,2.26,2.34,2.39])(deg)
        self.bound=outline+np.clip(obs-outline,-.09,.09)*.66
        self.limit=self.bound-.023
        self.open=grid(self.n_phi,self.n_az,True)
        self.shell=CENTER+self.d*self.envelope[...,None]
        self.maps={}

    def angles(self,d):
        d=unit(d)
        return np.arctan2(d[:,0],d[:,2]),np.arccos(d[:,1].clip(-1,1))

    def at(self,d,offset=0):
        a,p=self.angles(d)
        column=(a+np.pi)*self.n_az/(2*np.pi)
        row=(p-self.pmin)*(self.n_phi-1)/(self.pmax-self.pmin)
        # Explicit wrap in longitude and clamp in latitude.
        extended=np.concatenate((self.envelope,self.envelope[:,:1]),axis=1)
        radius=ndimage.map_coordinates(extended,[row.clip(0,self.n_phi-1),column%self.n_az],order=1,mode="nearest")
        return CENTER+unit(d)*(radius+offset)[:,None]

    def paint(self,xyz,direction_hint=None):
        rays=unit(xyz-CENTER) if direction_hint is None else direction_hint
        numerator=np.zeros((len(xyz),3));ws=np.zeros(len(xyz));rock=np.zeros(len(xyz))
        for c in self.views:
            xy=c.project(xyz);ang=np.maximum(0,rays@c.R[2])
            signed=sample(c.signed,xy)
            w=ang**12*np.clip((signed+9)/15,.005,1)
            rgb=sample(c.albedo,xy)
            fine=sample(c.gray-c.low,xy)
            lift=sample(c.relief,xy)
            numerator+=w[:,None]*rgb
            rock+=w*(np.clip(fine/30,-1,1)*.0019 + lift*.72)
            ws+=w
        rgb=numerator/np.maximum(ws[:,None],1e-8)
        return rgb,rock/np.maximum(ws,1e-8)

    def projection(self,view):
        if view.name not in self.maps:
            raw=self.shell.reshape(-1,3)
            h,w=view.rgb.shape[:2]
            ids,b,_=raster(view.project(raw).astype("f4"),self.open,(raw@view.R[2]).astype("f4"),w,h)
            active=ids>=0
            near=ndimage.distance_transform_edt(~active,return_distances=False,return_indices=True)
            # Image coordinates interpolated back onto the curved, measured scalp in three dimensions.
            directions=np.zeros((h,w,3),"f4")
            tri=self.open[ids[active]]
            directions[active]=unit(np.einsum("ni,nij->nj",b[active],self.d.reshape(-1,3)[tri]))
            filled=directions[tuple(near)]
            smooth=cv2.GaussianBlur(filled,(0,0),1.05*view.scale/2200)
            self.maps[view.name]=(unit(smooth),active)
        return self.maps[view.name]

    def cast(self,view,pixels):
        dirs,valid=self.projection(view)
        return unit(sample(dirs,pixels))

    def hairline(self,a):
        return np.interp((a+np.pi)%(2*np.pi),np.linspace(0,2*np.pi,self.n_az+1),
                         np.r_[self.limit,self.limit[:1]])

    def cap_radius(self,d):
        a,p=self.angles(d)
        column=(a+np.pi)*self.n_az/(2*np.pi)
        chart=self.cap_chart
        row=((p/self.hairline(a)-.007)/.993)*(chart.shape[0]-1)
        extend=np.concatenate((chart,chart[:,:1]),axis=1)
        return ndimage.map_coordinates(extend,[np.clip(row,0,chart.shape[0]-1),column%self.n_az],order=1,mode="nearest")


def guided_relief(points,faces,directions,guide,fixed,maxdisplace=.0022):
    """Integrate the recovered normals over actual object edges without opening the outer rim."""
    edges=np.unique(np.sort(np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0)
    i,j=edges.T
    n=unit(guide[i]+guide[j])
    den=np.einsum("ij,ij->i",n,unit(directions[i]+directions[j]))
    delta=points[j]-points[i]
    length=np.linalg.norm(delta,axis=1)
    target=-np.einsum("ij,ij->i",n,delta)/np.maximum(den,.26)
    weight=np.clip((den-.16)/.5,0,1)
    target=np.clip(target,-.65*length,.65*length)
    rows=np.repeat(np.arange(len(i)),2)
    inc=sparse.csr_matrix((np.stack((-weight,weight),axis=1).ravel(),(rows,edges.ravel())),shape=(len(i),len(points)))
    strength=np.where(fixed,2.8,.24)
    system=inc.T@inc+sparse.diags(strength*strength)
    offsets=spsolve(system.tocsc(),inc.T@(weight*target))
    return points+directions*np.clip(offsets,-maxdisplace,maxdisplace)[:,None]


def view_normal(view,xy):
    value=view.shading_normals
    if value is None:
        return None
    ih,iw=view.rgb.shape[:2]
    h,w=value.shape[:2]
    # Camera basis rows point right, up and toward the observer.
    n=unit(sample(value,xy*np.array([(w-1)/(iw-1),(h-1)/(ih-1)],"f4")))
    return unit(n@view.R)
