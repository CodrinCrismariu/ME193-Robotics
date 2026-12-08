"""Render the actual exported PBR mesh and evaluate a held-out view using only camera alignment."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import trimesh
import imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from skimage.metrics import structural_similarity
from stylized.clay_surface import raster
from stylized.clay_views import CANDIDATE,GUIDES
from tripo_clay.generate import OUT
from tripo_clay.probes import axes

def load():
    p=OUT/"front";g=trimesh.load_mesh(p/"source-colored-head.glb",process=False)
    native=np.asarray(g.vertices,dtype="f4")[:,[2,0,1]].copy()
    triangles=np.asarray(g.faces,dtype="i4").copy()
    uv=g.visual.uv.copy().astype("f4");atlas=np.array(g.visual.material.baseColorTexture.convert("RGB"))
    skin=trimesh.load_mesh(p/"learned-native.ply",process=False)
    raw=np.asarray(skin.vertices,"f4");rtri=np.asarray(skin.faces,"i4");pred=skin.visual.vertex_colors[:,:3].astype("f4")
    n=g.vertex_normals.copy()[:,[2,0,1]].astype("f4")
    if np.mean(np.sum(n*(native-native.mean(0)),axis=1))<0:n*=-1
    return native,triangles,uv,atlas,n,raw,rtri,pred

def render(model,R,s,shift,width=560,height=560,predicted=False,shading=True):
    v,f,uv,tex,n,raw,rtri,rcolor=model
    if predicted:v=raw;f=rtri
    normals=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    f=f[(normals@R[2])>0]
    xy=((v@R[:2].T)*[s,-s]+shift).astype("f4")
    ids,bc,_=raster(xy,f,(v@R[2]).astype("f4"),width,height);ok=ids>=0;tri=f[ids[ok]];b=bc[ok]
    if predicted:
        col=np.einsum("ij,ijk->ik",b,rcolor[tri])
    else:
        q=np.einsum("ij,ijk->ik",b,uv[tri]);u=q[:,0]*(tex.shape[1]-1);w=(1-q[:,1])*(tex.shape[0]-1)
        col=np.empty((len(q),3),"f4")
        for j in range(0,len(q),24000):
            col[j:j+24000]=cv2.remap(tex,u[j:j+24000,None],w[j:j+24000,None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0]
        if shading:
            light=.69*R[2]-.31*R[0]+.52*R[1];l=np.einsum("ij,ij->i",b,(n@light)[tri])
            col*=np.clip(.941+.088*l,.86,1.02)[:,None]
    img=np.empty((height,width,3),"u1");img[:]=[27,37,38];img[ok]=np.clip(col,0,255).astype("u1")
    return img

def normal_camera(model,angle,pitch=3,size=560):
    v=model[0];center=(v.min(0)+v.max(0))*.5;R=axes(angle,pitch)
    s=.865*size/np.ptp(v[:,2]);t=np.array([size*.5,size*.5])-(center@R[:2].T)*[s,-s]
    return R,s,t

def heldout(model,base):
    file=GUIDES/"clay-withheld.png";im=np.array(Image.open(file).convert("RGB"));H,W=im.shape[:2]
    xy=np.load(CANDIDATE/"evaluation-camera.npz")["points"][:,:2]
    anchor=np.load(base/"source-color-per-vertex.npz")["mp_landmarks_native"]
    R0=axes(-23,5)
    initial=.95*np.linalg.norm(xy[33]-xy[263])/np.linalg.norm(anchor[33]-anchor[263])
    t=xy.mean(0)-(anchor@R0[:2].T*[initial,-initial]).mean(0)
    def unpack(p):return Rotation.from_rotvec(p[:3]).as_matrix()@R0,np.exp(p[3]),p[4:]
    def residual(p):
        r,s,t=unpack(p);return np.r_[((anchor@r[:2].T)*[s,-s]+t-xy).ravel(),p[:3]*45]
    fit=least_squares(residual,np.r_[np.zeros(3),np.log(initial),t],loss="soft_l1",f_scale=3.).x
    R,s,t=unpack(fit);size=560;ratio=size/W
    target=cv2.resize(im,(size,size),interpolation=cv2.INTER_AREA)
    estimates=[render(model,R,s*ratio,t*ratio,predicted=pred,shading=False) for pred in (True,False)]
    points=xy*ratio;mask=np.zeros((size,size),"u1");cv2.fillConvexPoly(mask,cv2.convexHull(points.astype("i4")),1);mask=cv2.erode(mask,np.ones((9,9),"u1")).astype(bool)
    scores={}
    for name,img in zip(("learned_rgb","source_atlas"),estimates):
        _,ss=structural_similarity(target,img,channel_axis=2,data_range=255,full=True)
        scores[name]=dict(face_ssim=float(ss[mask].mean()),mean_rgb_error=float(np.mean(np.abs(target[mask].astype("f4")-img[mask].astype("f4")))))
    return [target,*estimates],dict(correspondence_count=len(anchor),camera_fit_rmse=float(np.sqrt(np.mean(residual(fit)[:-3]**2))),**scores)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--movie",action="store_true");a=p.parse_args();m=load();base=OUT/"front"
    font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",16)
    def board(images,labels,path,cell=256):
        result=Image.new("RGB",(len(images)*cell,cell+42),(26,35,37));draw=ImageDraw.Draw(result)
        for i,(im,label) in enumerate(zip(images,labels)):
            result.paste(Image.fromarray(im).resize((cell,cell),Image.Resampling.LANCZOS),(i*cell,0))
            draw.text((i*cell+10,cell+10),label,font=font,fill=(238,230,214))
        result.save(base/path,quality=95)
    poses=[render(m,*normal_camera(m,yaw)) for yaw in (0,-38,-83,145,180)]
    board([np.array(Image.open(base/"network-input.png")),*poses],["Frontal guide","Textured neural mesh","38-degree view","Profile","Rear three-quarter","Rear"],"source-colored-comparison.jpg")
    Image.fromarray(poses[0]).save(base/"source-colored-front.png")
    hs,score=heldout(m,base);board(hs,["Independent clay illustration","Raw TripoSR colors","Same mesh, source-color atlas"],"source-colored-unseen.jpg",360)
    (base/"heldout-color-eval.json").write_text(json.dumps(score,indent=2)+"\n")
    if a.movie:
        pipe=imageio_ffmpeg.write_frames(str(base/"source-colored-turntable.mp4"),(560,560),fps=24,codec="libx264",quality=8,macro_block_size=2,output_params=["-threads","2","-movflags","+faststart"]);pipe.send(None)
        try:
            for i in range(144):pipe.send(render(m,*normal_camera(m,-i*360/144)).tobytes())
        finally:pipe.close()
    print(score)
if __name__=="__main__":main()

