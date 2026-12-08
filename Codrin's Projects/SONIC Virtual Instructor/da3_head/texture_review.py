"""Inspect the embedded Base texture in the actual GLB and compare input and held-out views at matched cameras."""
import argparse
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from skimage.metrics import structural_similarity
from threadpoolctl import threadpool_limits
import trimesh

from da3_head.fuse import project,triangulate
from da3_head.render import Model,axes
from da3_head.texture_bake import BASE,DEST,ROOT,EYES
from stylized.clay_surface import raster
from stylized.clay_views import CANDIDATE, GUIDES
from tripo_clay.color_refine import register as register_tripo
from tripo_clay.texture_preview import load as load_tripo,render as render_ortho,heldout as tripo_heldout,normal_camera as tripo_camera


def load_texture():
    model=trimesh.load_mesh(DEST/"da3-base-textured.glb",process=False)
    v=np.array(model.vertices,"f4");f=np.array(model.faces,"i4")
    uv=np.array(model.visual.uv,"f4");color=np.array(model.visual.material.baseColorTexture.convert("RGB"))
    n=np.array(model.vertex_normals,"f4")
    return (v,f,uv,color,n,v,f,np.empty((0,3),"f4"))


def render_source_camera(model,e,k,w,h,is_texture=True):
    v,f=model[0],model[1]
    xy,z=project(v,e,k)
    dirs=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    center=-e[:3,:3].T@e[:3,3]
    f=f[np.einsum("ij,ij->i",dirs,center-v[f[:,0]])>0]
    ix,bary,_=raster(xy.astype("f4"),f,(-z).astype("f4"),w,h)
    ok=ix>=0;tri=f[ix[ok]];weights=bary[ok]/z[tri];weights/=weights.sum(axis=1,keepdims=True)
    if is_texture:
        uv,atlas=model[2:4];q=np.einsum("nk,nkj->nj",weights,uv[tri]);u=q[:,0]*(atlas.shape[1]-1);v_=((1-q[:,1])*(atlas.shape[0]-1))
        col=[]
        for i in range(0,len(u),24000):
            col.append(cv2.remap(atlas,u[i:i+24000,None].astype("f4"),v_[i:i+24000,None].astype("f4"),cv2.INTER_LINEAR)[:,0])
        color=np.concatenate(col)
    else:color=np.einsum("nk,nkj->nj",weights,model[2][tri])
    out=np.full((h,w,3),[31,43,44],"u1");out[ok]=np.clip(color,0,255).astype("u1");return out


def display_sheet(rows,path,width=244,height=244):
    margin=33;out=Image.new("RGB",(width*len(rows[0]),(height+margin)*len(rows)),(26,36,39));ink=ImageDraw.Draw(out)
    font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",15)
    for j,row in enumerate(rows):
        for i,(img,title) in enumerate(row):
            im=Image.fromarray(img) if isinstance(img,np.ndarray) else img
            out.paste(im.resize((width,height),Image.Resampling.LANCZOS),(i*width,j*(height+margin)))
            ink.text((i*width+9,j*(height+margin)+height+6),title,font=font,fill=(239,232,215))
    out.save(path,quality=94)


def face_eye_mask(lm,size):
    face=np.zeros(size,"u1");cv2.fillConvexPoly(face,cv2.convexHull(lm.astype("i4")),1)
    face=cv2.erode(face,np.ones((9,9),"u1")).astype(bool)
    eye=np.zeros(size,"u1")
    for ring in EYES.values():cv2.fillPoly(eye,[lm[ring].astype("i4")],1)
    diameter=max(5,round(np.linalg.norm(lm[33]-lm[263])*.071))|1
    eye=cv2.dilate(eye,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(diameter,diameter))).astype(bool)
    return {"face":face,"eyes":eye}


def scores(target,img,masks):
    _,ss=structural_similarity(target,img,channel_axis=2,data_range=255,full=True)
    error=np.abs(target.astype("f4")-img.astype("f4")).mean(axis=2)
    return {name:{"ssim":float(ss[mask].mean()),"rgb_error":float(error[mask].mean()),"pixels":int(mask.sum())} for name,mask in masks.items()}


def orbital(model,yaw,pitch=5,size=560,shading=False):
    v=model[0];ctr=(v.min(0)+v.max(0))*.5;R=axes(yaw,pitch);sc=.845*size/np.ptp(v[:,1]);t=np.array([size/2,size/2])-(ctr@R[:2].T)*[sc,-sc]
    return render_ortho(model,R,sc,t,width=size,height=size,shading=shading)


def source_checks(model,prior,data,tripo,tri_base):
    rows=[];reports={};swatches=[]
    t_raw=trimesh.load_mesh(tri_base/"learned-native.ply",process=False)
    for name,view in (("Front",0),("Profile",2)):
        input_name=str(data["names"][view]);src=np.load(CANDIDATE/"views"/(input_name+".npz"))
        photo=src["rgb"];h,w=photo.shape[:2];a=np.vstack((data["pixel_from_sheet"][view],[0,0,1]));k=np.linalg.inv(a)@data["K"][view]
        canonical=render_source_camera((prior.v,prior.f,prior.color),data["E"][view],k,w,h,False)
        fixed=render_source_camera(model,data["E"][view],k,w,h,True)
        tc=register_tripo(np.array(t_raw.vertices,"f4"),np.array(t_raw.faces,"i4"),input_name,tri_base/"texture-calibration")
        tr=render_ortho(tripo,tc.R,tc.sc,tc.t,width=w,height=h,shading=False)
        images=[photo,canonical,fixed,tr];titles=[name+" guide","DA3 vertex colors","DA3 fixed UV","TripoSR fixed UV"]
        top=34 if view==0 else 43;crop=(0,top,w,top+w)
        rows.append([(Image.fromarray(im).crop(crop),title) for im,title in zip(images,titles)])
        if view==0:
            lm=src["points"][:,:2];regions=face_eye_mask(lm,(h,w));reports={title:scores(photo,img,regions) for title,img in zip(titles[1:],images[1:])}
            outer=lm[[33,263]];x0=max(0,int(outer[:,0].min())-25);x1=min(w,int(outer[:,0].max())+25);cy=int(outer[:,1].mean())
            eye_crop=(x0,cy-(x1-x0)//4,x1,cy+(x1-x0)//4)
            swatches=[(Image.fromarray(im).crop(eye_crop),title) for im,title in zip(images,titles)]
        else:
            fg=src["labels"]>0;yy,xx=np.indices(fg.shape)
            edge=np.argmax(fg,axis=1)
            band=fg&(xx>=edge[:,None]+2)&(xx<edge[:,None]+58)&(yy>h*.28)&(yy<h*.61)
            reports["left_profile_input_band"]={title:scores(photo,img,{"face_contour_band":band}) for title,img in zip(titles[1:],images[1:])}
    display_sheet(rows,DEST/"front-profile-comparison.jpg",247,247);display_sheet([swatches],DEST/"front-eye-detail.jpg",245,122)
    return reports


def heldout_checks(model,prior,data,tripo,tri_base):
    target_img=np.asarray(Image.open(GUIDES/"clay-withheld.png").convert("RGB"));h,w=target_img.shape[:2];assert h==w
    points=np.load(CANDIDATE/"evaluation-camera.npz")["points"][:,:2];v,ids=triangulate(data,return_ids=True);uv=points[ids]
    r0=axes(-23,5);s0=np.ptp(uv[:,1])/np.ptp(v[:,1]);t0=uv.mean(0)-(v@r0[:2].T*[s0,-s0]).mean(0)
    def unpack(p):return Rotation.from_rotvec(p[:3]).as_matrix()@r0,np.exp(p[3]),p[4:]
    def error(p):
        r,s,t=unpack(p);return np.r_[((v@r[:2].T)*[s,-s]+t-uv).ravel(),p[:3]*45]
    fitting=least_squares(error,np.r_[np.zeros(3),np.log(s0),t0],loss="soft_l1",f_scale=3).x
    rot,scale,t=unpack(fitting);edge=560;fac=edge/w;pts=points*fac;masks=face_eye_mask(pts,(edge,edge))
    target=cv2.resize(target_img,(edge,edge),interpolation=cv2.INTER_AREA)
    base=prior.project(rot,scale*fac,t*fac,edge,False,shaded=False)
    textured=render_ortho(model,rot,scale*fac,t*fac,width=edge,height=edge,shading=False)
    tri_images,_=tripo_heldout(tripo,tri_base);tri=tri_images[2]
    labels=["Held-out illustration","DA3 vertex colors","DA3 fixed UV","TripoSR fixed UV"];imgs=[target,base,textured,tri]
    display_sheet([[item for item in zip(imgs,labels)]],DEST/"heldout-comparison.jpg",258,258)
    outer=pts[[33,263]];x0=int(outer[:,0].min())-20;x1=int(outer[:,0].max())+20;cy=int(outer[:,1].mean());crop=(x0,cy-(x1-x0)//4,x1,cy+(x1-x0)//4)
    display_sheet([[(Image.fromarray(im).crop(crop),title) for im,title in zip(imgs,labels)]],DEST/"heldout-eye-detail.jpg",245,122)
    return {title:scores(target,img,masks) for title,img in zip(labels[1:],imgs[1:])}


def main():
    global DEST
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--movie",action="store_true")
    choice=parser.add_mutually_exclusive_group();choice.add_argument("--profile-aligned",action="store_true");choice.add_argument("--final",action="store_true");args=parser.parse_args()
    if args.profile_aligned:DEST=DEST/"profile-aligned"
    if args.final:DEST=DEST/"final"
    model=load_texture();prior=Model(BASE/"da3-aligned-native.ply");data=np.load(BASE/"inputs-448.npz")
    trifolder=ROOT/"assets/likeness/private/triposr/front";tripo=load_tripo()
    source=source_checks(model,prior,data,tripo,trifolder);heldout=heldout_checks(model,prior,data,tripo,trifolder)
    poses=((0,"Front"),(-38,"38 degrees"),(90,"Profile"),(150,"Rear three-quarter"),(180,"Rear"))
    display_sheet([[(orbital(model,a),title) for a,title in poses]],DEST/"textured-novel-views.jpg",215,215)
    comparable=((0,"Front"),(45,"45 degrees"),(90,"Profile"),(180,"Rear"))
    standard=[[(orbital(model,az,pitch=5,size=500),"DA3 "+name) for az,name in comparable],
              [(render_ortho(tripo,*tripo_camera(tripo,az,pitch=5,size=500),width=500,height=500,shading=False),"TripoSR "+name) for az,name in comparable]]
    display_sheet(standard,DEST/"matched-engine-orbits.jpg",238,238)
    if args.movie:
        size=480;pipe=imageio_ffmpeg.write_frames(str(DEST/"textured-turntable.mp4"),(size,size),fps=24,codec="libx264",quality=8,macro_block_size=2,output_params=["-threads","2","-movflags","+faststart"])
        pipe.send(None)
        try:
            for i in range(144):pipe.send(orbital(model,-i*360/144,pitch=6,size=size).tobytes())
        finally:pipe.close()
    report={"training_frontal_panel":source,"heldout_independent_illustration":heldout,
            "note":"The independent illustration was used only to fit the evaluation camera and compute metrics."}
    (DEST/"appearance-evaluation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8");print(report,flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(2):main()

