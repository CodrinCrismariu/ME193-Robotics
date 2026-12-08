"""Register the design-sheet pixels to the exact learned TripoSR mesh and bake a fixed UV texture."""
import argparse
from dataclasses import dataclass
import json
import numpy as np
import cv2
from PIL import Image
import trimesh
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.interpolate import RBFInterpolator
from scipy.spatial.transform import Rotation
from stylized.clay_surface import raster
from stylized.clay_fit import sample
from stylized.clay_views import CANDIDATE
from tripo_clay.generate import OUT
from tripo_clay.probes import VIEWS,axes

def unit(x):return x/np.maximum(1.e-8,np.linalg.norm(x,axis=-1,keepdims=True))
def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
@dataclass
class Cam:
    name:str
    rgb:np.ndarray
    mask:np.ndarray
    lm:np.ndarray
    R:np.ndarray
    sc:float
    t:np.ndarray
    correction:np.ndarray
    probes:np.ndarray
    def project(self,v):return (v@self.R[:2].T)*[self.sc,-self.sc]+self.t
    def registered(self,v):
        uv=self.project(v);h,w=self.mask.shape
        correction=sample(self.correction,uv*np.array([95/(w-1),95/(h-1)]))
        return uv+correction

# Additional visible correspondences on the two fully side-on source views (the face detector sees one eye).
# Each row is a pair of (raw learned render, target panel) pixels. They calibrate appearance only.
PROFILE={
"clay-reverse-2":(np.array([[73,302],[106,303],[137,246],[99,348],[100,398],[251,302],[265,254],[243,350],[194,461]]),
                  np.array([[18,344],[64,351],[119,285],[76,411],[86,481],[296,343],[302,284],[282,394],[240,538]])),
"clay-right-2":(np.array([[487,302],[453,303],[424,246],[462,348],[460,398],[313,302],[303,254],[322,350],[367,461]]),
                np.array([[452,345],[415,351],[344,282],[395,411],[394,481],[181,343],[169,286],[201,395],[238,534]]))}

def projected_anchors(pix,ids,bary,v,f):
    h,w=ids.shape[:2];ix=np.rint(pix).astype(int)
    yy=ix[:,1].clip(0,h-1);xx=ix[:,0].clip(0,w-1)
    empty=ids[yy,xx]<0
    if empty.any():
        nearest=ndi.distance_transform_edt(ids<0,return_distances=False,return_indices=True)
        yy2,xx2=nearest[:,yy[empty],xx[empty]];yy[empty]=yy2;xx[empty]=xx2
    return np.einsum("nk,nkj->nj",bary[yy,xx],v[f[ids[yy,xx]]])

def register(v,f,name,base):
    sheet=np.load(CANDIDATE/"views"/(name+".npz"));rgb=sheet["rgb"];mask=sheet["labels"]>0;lm=sheet["points"]
    if name=="clay-reverse-0":mask=mask&(np.indices(mask.shape)[0]<601)
    H,W=mask.shape;d0=axes(*VIEWS[name]);center=np.mean([v.min(0),v.max(0)],axis=0)
    s0=.865*560/np.ptp(v[:,2]);physical=(v-center)@d0[:2].T
    probe=(physical*[s0,-s0]+280).astype("f4")
    ids,barys,_=raster(probe,f,(v@d0[2]).astype("f4"),560,560)
    raw=np.load(base/(name+"-points.npy"))
    obs=np.array([]);target=np.array([])
    if len(raw) and len(lm):
        explicit=np.arange(468)
        obs=projected_anchors(raw,ids,barys,v,f);target=lm[explicit,:2]
    elif name in PROFILE:
        raw,target=PROFILE[name];obs=projected_anchors(raw,ids,barys,v,f)
    if len(obs):
        weights=np.ones(len(obs));v2=obs@d0[:2].T
        initial=np.median((np.ptp(target,axis=0)/np.maximum(.06,np.ptp(v2,axis=0))))
        if name in PROFILE:initial=np.ptp(target[:,1])/np.ptp(v2[:,1])
        t0=target.mean(0)-(v2*[initial,-initial]).mean(0)
        def params(x):return (Rotation.from_rotvec(x[:3]).as_matrix()@d0,np.exp(x[3]),x[4:])
        def residual(x):
            R,s,t=params(x)
            return np.r_[((obs@R[:2].T)*[s,-s]+t-target).ravel(),x[:3]*(140 if len(target)>50 else 220)]
        x=least_squares(residual,np.r_[np.zeros(3),np.log(initial),t0],loss="soft_l1",f_scale=3.0,max_nfev=140).x
        R,sc,t=params(x);known=(obs@R[:2].T)*[sc,-sc]+t;errors=target-known
        # Surface/facial anchors plus sparse border samples keep the inferred crown and jaw from inheriting face shifts.
        ext=np.array([[0,0],[0,H],[W,0],[W,H],[W*.50,0],[0,H*.42],[W,H*.42],[W*.5,H*.94]])
        kidx=np.arange(len(known))[::2] if len(known)>350 else np.arange(len(known))
        warp=RBFInterpolator(np.vstack((known[kidx],ext))/W,np.vstack((errors[kidx],np.zeros_like(ext))),
                             smoothing=.00019 if len(known)>50 else .00006,kernel="thin_plate_spline")
        X,Y=np.meshgrid(np.linspace(0,W-1,96),np.linspace(0,H-1,96))
        corr=warp(np.c_[X.ravel(),Y.ravel()]/W).reshape(96,96,2).astype("f4")
    else:
        R=d0;q=v@R[:2].T;Y,X=np.indices(mask.shape)
        keep=mask&(Y<H*(.66 if name.startswith("clay-crown") else .61));yy,xx=np.nonzero(keep)
        sc=(np.quantile(xx,.997)-np.quantile(xx,.003))/(np.ptp(q[:,0])*.995)
        t=np.c_[[np.median([xx.min(),xx.max()])-sc*np.median([q[:,0].min(),q[:,0].max()]),yy.min()+sc*q[:,1].max()]].ravel()
        corr=np.zeros((96,96,2),"f4")
    return Cam(name,rgb,mask,lm,R,sc,t,corr,obs)

def shades(v,f,normal,cams):
    params=[]
    for c in cams:
        xy=c.project(v);z=v@c.R[2]
        _,_,db=raster(xy.astype("f4"),f,z.astype("f4"),c.rgb.shape[1],c.rgb.shape[0])
        nearest=ndi.distance_transform_edt(~c.mask,return_distances=False,return_indices=True)
        img=c.rgb[tuple(nearest)].astype("f4");broad=cv2.GaussianBlur(img,(0,0),4.0)
        sd=ndi.distance_transform_edt(c.mask)-ndi.distance_transform_edt(~c.mask)
        params.append(dict(raw=xy.astype("f4"),uv=c.registered(v).astype("f4"),z=z.astype("f4"),buf=db,
                           signed=sd.astype("f4"),rgb=img,base=broad))
    return params

def combine(v,normal,cams,params,base_color,interpolate):
    xyz=interpolate(v).astype("f4");n=unit(interpolate(normal));orig=interpolate(base_color)
    mid=(v.min(0)+v.max(0))*.5;radial=unit(xyz-mid)
    forward=smooth(.0,.72,radial[:,0])
    top=smooth(.36,.84,radial[:,2])
    prior=.002;sumlow=orig*prior;weights=np.full(len(xyz),prior,"f4")
    high=np.zeros_like(sumlow);best=np.zeros_like(weights);winner=np.zeros(len(xyz),"u1")
    for i,(c,info) in enumerate(zip(cams,params)):
        raw=interpolate(info["raw"]);xy=interpolate(info["uv"])
        d=sample(info["buf"],raw,cv2.INTER_NEAREST)-interpolate(info["z"])
        # Native learned mesh is approximately one unit high.
        vis=1-smooth(.007,.040,d)
        cosine=np.maximum(0,(.82*n+.18*radial)@c.R[2])
        obs=smooth(-5.5,2.5,sample(info["signed"],xy))
        w=cosine**5.5*vis*obs
        if i==0:w*=1+25*forward**2*(1-.92*top)
        elif c.name.startswith("clay-crown"):w*=top**2*4.6
        elif abs(VIEWS[c.name][0])>150:w*=1.55
        b=sample(info["base"],xy);fine=sample(info["rgb"],xy,cv2.INTER_CUBIC)-b
        sumlow+=b*w[:,None];weights+=w
        take=w>best;best[take]=w[take];winner[take]=i+1;high[take]=fine[take]
    out=np.clip(sumlow/weights[:,None]+high,0,255)
    return out.astype("u1"),winner

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--size",type=int,default=1792);a=ap.parse_args()
    base=OUT/"front";folder=base/"texture-calibration";mesh=trimesh.load_mesh(base/"learned-native.ply",process=False)
    v=np.asarray(mesh.vertices,"f4");f=np.asarray(mesh.faces,"i4");n=mesh.vertex_normals.copy().astype("f4")
    if np.mean(np.sum(n*(v-v.mean(0)),axis=1))<0:n*=-1
    raw=mesh.visual.vertex_colors[:,:3].astype("f4");cams=[register(v,f,name,folder) for name in VIEWS]
    info=shades(v,f,n,cams)
    color,observed=combine(v,n,cams,info,raw,lambda x:x)
    ref=cams[0]
    registered=ref.registered(v);front_visible=1-smooth(.004,.027,sample(info[0]["buf"],info[0]["raw"],cv2.INTER_NEAREST)-info[0]["z"])
    masks={}
    for key,ring in (("left_eye",(263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466)),
                     ("right_eye",(33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246))):
        area=np.zeros(ref.mask.shape,"u1");cv2.fillPoly(area,[np.rint(ref.lm[np.array(ring),:2]).astype("i4")],255)
        masks[key]=sample(cv2.GaussianBlur(area.astype("f4")/255,(0,0),1.3),registered)*front_visible
    np.savez_compressed(base/"source-color-per-vertex.npz",color_rgb=color,color_rgba=np.column_stack((color,np.full(len(v),255,"u1"))),
                        vertices_native=v,vertices_gltf=v[:,[1,2,0]],faces=f,
                        mp_landmarks_native=ref.probes,mp_landmarks_gltf=ref.probes[:,[1,2,0]],**masks)
    mesh.visual.vertex_colors=color;mesh.export(base/"source-colored-native.ply")
    print("saved original-order colors",len(color),flush=True)
    with np.load(base/"learned-uv.npz") as uv_source:
        if not np.array_equal(uv_source["faces"], f):
            raise ValueError("UV corner order differs from learned geometry. Re-run the Blender unwrap.")
        fuv=uv_source["uv"]
    lookup,ind=np.unique(np.stack((f.ravel(),np.round(fuv[...,0].ravel()*1e7),np.round(fuv[...,1].ravel()*1e7)),axis=1).astype("i8"),axis=0,return_inverse=True)
    original=lookup[:,0];uv=lookup[:,1:].astype("f4")/1.e7;fi=ind.reshape(-1,3).astype("i4");size=a.size
    tx=(uv*[size-1,1-size]+[0,size-1]).astype("f4")
    ids,bary,_=raster(tx,fi,np.ones(len(uv),"f4"),size,size);known=ids>=0
    triangles=f[ids[known]];b=bary[known]
    def interp(attr):
        if attr.ndim==1:return np.einsum("ij,ij->i",b,attr[triangles]).astype("f4")
        return np.einsum("ij,ijk->ik",b,attr[triangles]).astype("f4")
    painted,win=combine(v,n,cams,info,raw,interp)
    pixels=np.zeros((size,size,3),"u1");pixels[known]=painted
    near=ndi.distance_transform_edt(~known,return_distances=False,return_indices=True)
    atlas=Image.fromarray(pixels[tuple(near)]);atlas.save(base/"source-color.png")
    np.savez_compressed(base/"source-color-uv.npz",face_uv=fuv,faces=f,original_vertex=original,uv=uv,seam_faces=fi)
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial
    out=trimesh.Trimesh(v[original][:,[1,2,0]],fi,process=False,vertex_normals=n[original][:,[1,2,0]],
        visual=TextureVisuals(uv=uv,material=PBRMaterial(baseColorTexture=atlas,baseColorFactor=[255,255,255,255],metallicFactor=0,roughnessFactor=.90)))
    out.export(base/"source-colored-head.glb")
    dmax=np.abs(out.vertices[fi]-v[f][:,:,[1,2,0]]).max()
    report=dict(shape_source="Unmodified single-frame TripoSR learned mesh",color_source="Nine registered synthetic clay illustration panels, including elevated crown and rear",
                original_vertices=len(v),uv_vertices=len(original),triangle_count=len(f),maximum_triangle_coordinate_delta=float(dmax),
                raw_color_fallback_texels=int(np.sum(win==0)),active_uv_texels=len(win),atlas_size=size,
                holdout="clay-withheld.png excluded from source colors and shape")
    (base/"source-color-report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)
if __name__=="__main__":main()

