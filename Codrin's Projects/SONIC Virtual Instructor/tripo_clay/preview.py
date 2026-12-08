"""Render the extracted learned mesh itself, with a rotating camera and vertex-interpolated color."""
import argparse
import json
import numpy as np
import trimesh
import cv2
import imageio_ffmpeg
from numba import njit
from PIL import Image,ImageDraw,ImageFont
from tripo_clay.generate import OUT

@njit(cache=True)
def raster(xy,faces,z,color,side):
    depth=np.full((side,side),-1.e10,np.float32)
    img=np.empty((side,side,3),np.uint8)
    for y in range(side):
        for x in range(side):
            img[y,x,0]=26+5*(side-y)//side;img[y,x,1]=35+6*(side-y)//side;img[y,x,2]=37+7*(side-y)//side
    for ids in faces:
        a,b,c=ids;ax,ay=xy[a];bx,by=xy[b];cx,cy=xy[c]
        det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        if det>=-1e-6:continue
        for y in range(max(0,int(np.floor(min(ay,by,cy)))),min(side-1,int(np.ceil(max(ay,by,cy))))+1):
            for x in range(max(0,int(np.floor(min(ax,bx,cx)))),min(side-1,int(np.ceil(max(ax,bx,cx))))+1):
                l=((by-cy)*(x+.5-cx)+(cx-bx)*(y+.5-cy))/det
                m=((cy-ay)*(x+.5-cx)+(ax-cx)*(y+.5-cy))/det;k=1-l-m
                if l<-.0001 or m<-.0001 or k<-.0001:continue
                d=l*z[a]+m*z[b]+k*z[c]
                if d<=depth[y,x]:continue
                depth[y,x]=d
                for ch in range(3):
                    val=l*color[a,ch]+m*color[b,ch]+k*color[c,ch]
                    img[y,x,ch]=min(255,max(0,val))
    return img

def render_source(path,tone="color",size=560):
    mesh=trimesh.load_mesh(path,process=False);v=np.array(mesh.vertices,dtype="f4");f=np.array(mesh.faces,dtype="i4")
    center=(v.min(0)+v.max(0))*.5;v-=center
    n=mesh.vertex_normals.copy().astype("f4")
    if np.mean(np.sum(n*v,axis=1))<0:n*=-1
    color=mesh.visual.vertex_colors[:,:3].astype("f4")
    if tone=="plain":color=np.broadcast_to(np.array([180,158,132],"f4"),color.shape).copy()
    scale=.865*size/np.ptp(v[:,2])
    def draw(deg,pitch=3):
        yaw=np.deg2rad(deg);el=np.deg2rad(pitch)
        d=np.array([np.cos(yaw)*np.cos(el),np.sin(yaw)*np.cos(el),np.sin(el)],dtype="f4")
        right=np.array([-np.sin(yaw),np.cos(yaw),0],dtype="f4");up=np.cross(d,right)
        xyz=np.column_stack((v@right,v@-up))*scale+size*.5
        lamp=(d*.63-right*.39+up*.61);lamp/=np.linalg.norm(lamp)
        illumination=np.clip(.85+.19*(n@lamp),.72,1.055) if tone=="color" else np.clip(.65+.42*(n@lamp),.36,1.03)
        return raster(xyz.astype("f4"),f,np.ascontiguousarray(v@d),np.ascontiguousarray(color*illumination[:,None]),size)
    return draw

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--panel",choices=["front","three-quarter"],default="front");p.add_argument("--stem",default="learned");p.add_argument("--movie",action="store_true");p.add_argument("--yaw",type=float,default=0)
    a=p.parse_args();base=OUT/a.panel;mesh=base/(a.stem+"-native.ply")
    render=render_source(mesh);plain=render_source(mesh,"plain")
    def save(arr,path):Image.fromarray(arr).save(path)
    save(render(a.yaw),base/(a.stem+"-front.png"))
    strip=Image.new("RGB",(5*252,290),(26,35,37));ink=ImageDraw.Draw(strip);font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",15)
    for i,(im,label) in enumerate([(Image.open(base/"network-input.png").convert("RGB"),"Input clay illustration"),
                                   (Image.fromarray(render(a.yaw)),"Learned 3D surface"),
                                   (Image.fromarray(render(a.yaw-45)),"45-degree view"),
                                   (Image.fromarray(render(a.yaw-90)),"Profile"),(Image.fromarray(render(a.yaw+180)),"Rear")]):
        strip.paste(im.resize((252,252),Image.Resampling.LANCZOS),(i*252,0));ink.text((i*252+10,261),label,font=font,fill=(235,230,213))
    strip.save(base/(a.stem+"-comparison.jpg"),quality=94)
    board=Image.new("RGB",(4*230,230))
    for i,y in enumerate((0,-45,-90,180)):board.paste(Image.fromarray(plain(a.yaw+y)).resize((230,230)),(i*230,0))
    board.save(base/(a.stem+"-geometry.jpg"),quality=95)
    if a.movie:
        pipe=imageio_ffmpeg.write_frames(str(base/(a.stem+"-turntable.mp4")),(560,560),fps=24,codec="libx264",quality=8,macro_block_size=2,output_params=["-threads","2","-movflags","+faststart"])
        pipe.send(None)
        try:
            for i in range(144):pipe.send(render(a.yaw-i*360/144).tobytes())
        finally:pipe.close()
if __name__=="__main__":main()

