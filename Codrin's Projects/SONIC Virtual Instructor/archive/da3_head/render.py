"""Render neutral and colored novel views of the actual fused meshes and compare to an independent illustration."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from skimage.metrics import structural_similarity
from threadpoolctl import threadpool_limits
import trimesh
import imageio_ffmpeg

from da3_head.fetch import OUT, ROOT
from da3_head.fuse import triangulate
from stylized.clay_views import CANDIDATE, GUIDES
from tripo_clay.preview import raster
from tripo_clay.texture_preview import heldout as tripo_heldout, load as load_tripo


def axes(yaw,pitch):
    a,e=np.deg2rad([yaw,pitch])
    d=np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)],dtype="f4");r=np.array([np.cos(a),0,-np.sin(a)],dtype="f4")
    return np.stack((r,np.cross(d,r),d))


class Model:
    def __init__(self,path,raw_tripo=False):
        mesh=trimesh.load_mesh(path,process=False)
        self.v=np.array(mesh.vertices,dtype="f4");self.f=np.array(mesh.faces,dtype="i4")
        self.n=np.array(mesh.vertex_normals,dtype="f4");self.color=mesh.visual.vertex_colors[:,:3].astype("f4")
        if raw_tripo:
            self.v=self.v[:,[1,2,0]].copy();self.n=self.n[:,[1,2,0]].copy()
        self.center=(self.v.min(0)+self.v.max(0))*.5
        self.height=np.ptp(self.v[:,1])

    def view(self,deg,pitch=3,size=480,neutral=False):
        R=axes(deg,pitch);s=.845*size/self.height
        t=np.array([size*.5,size*.5])-(self.center@R[:2].T)*[s,-s]
        return self.project(R,s,t,size,neutral)

    def project(self,R,s,t,size,neutral,shaded=True):
        xy=(self.v@R[:2].T)*[s,-s]+t
        direct=R[2]*.59-R[0]*.49+R[1]*.64;direct/=np.linalg.norm(direct)
        if neutral:
            light=np.clip(.58+.46*(self.n@direct),.27,1.04)
            col=np.array([173,157,136],"f4")[None]*light[:,None]
        else:
            light=np.clip(.94+.09*(self.n@direct),.88,1.03) if shaded else np.ones(len(self.v),"f4")
            col=self.color*light[:,None]
        return raster(xy.astype("f4"),self.f,np.ascontiguousarray(self.v@R[2]),np.ascontiguousarray(col.astype("f4")),size)


def plate(rows,path,cell=245):
    gap=37;out=Image.new("RGB",(len(rows[0])*cell,len(rows)*(cell+gap)),(28,38,40));ink=ImageDraw.Draw(out)
    font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",15)
    for j,row in enumerate(rows):
        for i,(arr,label) in enumerate(row):
            if not isinstance(arr,Image.Image):arr=Image.fromarray(arr)
            out.paste(arr.convert("RGB").resize((cell,cell),Image.Resampling.LANCZOS),(i*cell,j*(cell+gap)))
            ink.text((i*cell+9,j*(cell+gap)+cell+7),label,font=font,fill=(237,231,213))
    out.save(path,quality=92)


def science_maps(data,pred):
    rows=[]
    for i in (0,2,3,7):
        m=data["masks"][i];z=pred["depth_registered_units"][i];q=pred["depth_conf"][i]
        imgs=[]
        for value,flip in ((z,True),(q,False)):
            lo,hi=np.quantile(value[m],[.03,.97]);a=np.clip((value-lo)/(hi-lo),0,1)
            if flip:a=1-a
            colors=cv2.applyColorMap((a*255).astype("u1"),cv2.COLORMAP_TURBO)[...,::-1].copy();colors[~m]=[31,41,43];imgs.append(colors)
        rows.append([(data["rgb"][i],str(data["names"][i])),(imgs[0],"DA3 depth, near is red"),(imgs[1],"DA3 confidence, high is red")])
    plate(rows,OUT/"depth-and-confidence.jpg",176)


def cloud_view(path,angle,pitch=7,size=300):
    obj=trimesh.load(path,process=False);points=np.array(obj.vertices,"f4");color=obj.colors[:,:3]
    R=axes(angle,pitch)
    ctr=np.array([0,-.003,-.029]);q=(points-ctr)@R.T
    xy=np.rint(q[:,:2]*[size/.4,-size/.4]+size*.5).astype(int)
    valid=(xy[:,0]>1)&(xy[:,0]<size-2)&(xy[:,1]>1)&(xy[:,1]<size-2)
    order=np.argsort(q[valid,2]);xy=xy[valid][order];c=color[valid][order]
    img=np.zeros((size,size,3),"u1");img[:]=[27,39,41]
    for dx,dy in ((-1,0),(0,-1),(1,0),(0,1),(0,0)):img[xy[:,1]+dy,xy[:,0]+dx]=c
    return img


def evaluate(data,models):
    target=np.array(Image.open(GUIDES/"clay-withheld.png").convert("RGB"));h,w=target.shape[:2];assert h==w
    target_points=np.load(CANDIDATE/"evaluation-camera.npz")["points"][:,:2]
    v,ids=triangulate(data,return_ids=True)
    uv=target_points[ids];R0=axes(-23,5)
    s0=np.ptp(uv[:,1])/np.ptp(v[:,1]);t0=uv.mean(0)-(v@R0[:2].T*[s0,-s0]).mean(0)
    def unpack(p):return Rotation.from_rotvec(p[:3]).as_matrix()@R0,np.exp(p[3]),p[4:]
    def residual(p):
        R,s,t=unpack(p);return np.r_[((v@R[:2].T)*[s,-s]+t-uv).ravel(),p[:3]*45]
    p=least_squares(residual,np.r_[np.zeros(3),np.log(s0),t0],loss="soft_l1",f_scale=3).x
    R,s,t=unpack(p);size=560;r=size/w;xy=target_points*r
    mask=np.zeros((size,size),"u1");cv2.fillConvexPoly(mask,cv2.convexHull(xy.astype("i4")),1)
    mask=cv2.erode(mask,np.ones((9,9),"u1")).astype(bool)
    target=cv2.resize(target,(size,size),interpolation=cv2.INTER_AREA)
    trifolder=ROOT/"assets/likeness/private/triposr/front"
    has_tripo=(trifolder/"source-colored-head.glb").is_file() and (trifolder/"learned-native.ply").is_file()
    tri_img,tris=tripo_heldout(load_tripo(),trifolder) if has_tripo else ([],None)
    preds={name:m.project(R,s*r,t*r,size,False,shaded=False) for name,m in models.items() if name!="hull"}
    report={"camera_rmse_original_pixels":float(np.sqrt(np.mean(residual(p)[:-3]**2))),
            "camera_features":len(v),"tripo_reference":tris,"scores":{}}
    for name,img in preds.items():
        _,ss=structural_similarity(target,img,channel_axis=2,data_range=255,full=True)
        report["scores"][name]={"face_ssim":float(ss[mask].mean()),"mean_rgb_error":float(np.abs(target[mask].astype("f4")-img[mask]).mean())}
    # Report independent head outline before the neck/collar intersection, including the entire hair silhouette.
    raw_channels=target.astype("f4");red,green,blue=raw_channels.transpose(2,0,1)
    head=(red>1.025*green)&(red>1.055*blue)&(red>36)
    components,count=ndi.label(ndi.binary_closing(head,iterations=1));pop=np.bincount(components.ravel());pop[0]=0
    head=ndi.binary_fill_holes(components==pop.argmax());cap=np.indices(head.shape)[0]<=xy[152,1]
    def silhouette_score(source):
        want=head&cap;seen=source&cap
        return float(np.sum(want&seen)/np.sum(want|seen))
    report["heldout_head_outline_iou_above_chin"]={
        name:silhouette_score(m.project(R,s*r,t*r,size,True)[:,:,0]>37) for name,m in models.items()}
    if has_tripo:
        report["heldout_head_outline_iou_above_chin"]["TripoSR"]=silhouette_score(np.any(tri_img[1]!=[27,37,38],axis=-1))
    comparison=[[(target,"Independent illustration"),(preds["raw"],"DA3 raw-depth fusion"),(preds["aligned"],"DA3 registered fusion")]]
    if has_tripo:
        comparison=[[(target,"Independent illustration"),(tri_img[1],"TripoSR learned color"),(tri_img[2],"TripoSR + view colors")],
                    [(models["aligned"].project(R,s*r,t*r,size,True),"DA3 fused geometry"),(preds["raw"],"DA3 raw-depth fusion"),(preds["aligned"],"DA3 registered fusion")]]
    plate(comparison,OUT/"heldout-design-comparison.jpg",270)
    (OUT/"heldout-evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print("heldout",report,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--size",type=int,default=336);parser.add_argument("--movie",action="store_true");args=parser.parse_args()
    data=np.load(OUT/f"inputs-{args.size}.npz");pred=np.load(OUT/f"conditioned-{args.size}.npz");science_maps(data,pred)
    models={n:Model(OUT/f"{file}-native.ply") for n,file in (("aligned","da3-aligned"),("raw","da3-raw"),("hull","silhouette-hull"))}
    tripo_file=ROOT/"assets/likeness/private/triposr/front/learned-native.ply"
    angles=((0,3),(-27,9),(62,14),(96,6),(165,8))
    rows=[]
    for key,title in (("hull","Outlines only"),("raw","DA3 raw depth"),("aligned","DA3 aligned")):
        rows.append([(models[key].view(y,e,neutral=True),f"{title}, {y}°") for y,e in angles])
    if tripo_file.is_file():
        tripo=Model(tripo_file,True)
        rows.append([(tripo.view(y,e,neutral=True),f"TripoSR, {y}°") for y,e in angles])
    plate(rows,OUT/"neutral-geometry-comparison.jpg",218)
    rows=[[(models["aligned"].view(y,e),f"DA3 mesh, {y}°") for y,e in angles]]
    plate(rows,OUT/"da3-novel-views.jpg",235)
    quarters=((0,"Front"),(45,"45 degrees"),(90,"Profile"),(180,"Rear"))
    plate([[(models["aligned"].view(yaw,3,neutral=False),label) for yaw,label in quarters],
           [(models["aligned"].view(yaw,3,neutral=True),label+", geometry") for yaw,label in quarters]],OUT/"front-45-profile-rear.jpg",265)
    Image.fromarray(models["aligned"].view(-24,6,size=620)).save(OUT/"da3-heldout-angle.png")
    point_methods=("free","conditioned") if (OUT/"free-raw-point-cloud.ply").exists() else ("conditioned",)
    plate([[(cloud_view(OUT/(choice+"-raw-point-cloud.ply"),a),f"{choice} depth, {a}°") for a in (0,-37,75)] for choice in point_methods],OUT/"raw-points-comparison.jpg",230)
    evaluate(data,models)
    if args.movie:
        size=480;pipe=imageio_ffmpeg.write_frames(str(OUT/"da3-fused-turntable.mp4"),(size,size),fps=24,codec="libx264",quality=8,macro_block_size=2,output_params=["-threads","2","-movflags","+faststart"])
        pipe.send(None)
        try:
            for index in range(144):pipe.send(models["aligned"].view(-index*360/144,pitch=7,size=size).tobytes())
        finally:pipe.close()


if __name__=="__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(2):main()

