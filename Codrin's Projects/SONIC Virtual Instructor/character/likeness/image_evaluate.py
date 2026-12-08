"""Compare generated portrait guides against both heads on the same moving, physics-driven G1."""
import argparse
from pathlib import Path
import sys,json
from unittest.mock import patch
import cv2
import numpy as np
import mujoco
import imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
from fit import BASE,VIEWS
from flame_fit import calculate,Camera
from flame_surface import anatomy
from flame_build import robot
from image_registration import cameras
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from character import avatar
from character.avatar_rig import Rig
from voice.speech import mouth_envelope
from render import font
from motion.sonic import ROOT
from appearance_render import photographic_frame

RW,RH=640,640
TW,TH=310,400
CHOSEN=np.array([33,133,362,263,168,6,195,4])

def model_for(folder):
    attach=avatar.mount_likeness
    with patch.object(avatar,"FITTED",folder),patch.object(avatar,"mount_likeness",lambda r,h:attach(r,h,folder)):
        return avatar.display_model(True,style="realistic",studio=True)

def target_crop(g):
    mask=(g.labels==1)|(g.labels==3)
    yy,xx=np.where(mask)
    x0,x1=np.quantile(xx,[.002,.998]);y0,y1=np.quantile(yy,[.002,.998])
    h=(y1-y0)*1.36;w=h*TW/TH
    cx=(x0+x1)/2
    l=cx-.5*w;top=y0-.09*h
    return np.float32([[TW/w,0,-l*TW/w],[0,TH/h,-top*TH/h]])

def apply2(P,A):
    return P@A[:,:2].T+A[:,2]

def scene_project(scene,world):
    # MuJoCo averages its two renderer cameras in monoscopic mode.
    pair=scene.camera
    pos=(pair[0].pos+pair[1].pos)*.5;forward=(pair[0].forward+pair[1].forward)*.5;up=(pair[0].up+pair[1].up)*.5
    right=np.cross(forward,up);right/=np.linalg.norm(right);up=np.cross(right,forward);up/=np.linalg.norm(up)
    v=world-pos;z=np.maximum(.002,v@forward)
    f=RH*pair[0].frustum_near/(pair[0].frustum_top-pair[0].frustum_bottom)
    return np.c_[RW/2+f*(v@right)/z,RH/2-f*(v@up)/z]

def source_view(im,A):
    return cv2.warpAffine(im,A,(TW,TH),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)

def aligned(out,world,cam,pixels,lm,roi):
    xy=scene_project(cam,world[CHOSEN])
    wanted=apply2(pixels.points[CHOSEN,:2],roi)
    # Calibration is a single 2D similarity on visible eye/nose anchors, with no
    # local warping of the evaluation image.
    M,_=cv2.estimateAffinePartial2D(xy,wanted,method=cv2.LMEDS)
    return source_view(out,M)

def inspect(ref,rendered,mask):
    a=cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY).astype("f4");b=cv2.cvtColor(rendered,cv2.COLOR_RGB2GRAY).astype("f4")
    ma=cv2.GaussianBlur(a,(11,11),1.5);mb=cv2.GaussianBlur(b,(11,11),1.5)
    va=cv2.GaussianBlur(a*a,(11,11),1.5)-ma*ma;vb=cv2.GaussianBlur(b*b,(11,11),1.5)-mb*mb
    cov=cv2.GaussianBlur(a*b,(11,11),1.5)-ma*mb
    ssim=((2*ma*mb+6.5025)*(2*cov+58.5225))/((ma**2+mb**2+6.5025)*(va+vb+58.5225))
    ma=cv2.cvtColor(ref.astype("f4")/255,cv2.COLOR_RGB2LAB);mb=cv2.cvtColor(rendered.astype("f4")/255,cv2.COLOR_RGB2LAB)
    return dict(masked_luminance_ssim=float(np.mean(ssim[mask])),median_delta_e76=float(np.median(np.linalg.norm(ma-mb,axis=2)[mask])))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--output",type=Path,default=ROOT/"runs/phrasing-review/likeness/image")
    ap.add_argument("--candidate",type=Path,default=BASE/"private/image-candidate")
    ap.add_argument("--moving",action="store_true");args=ap.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    m,refs,p,_=calculate();surface=anatomy(m,refs,p);guides,lm=cameras(m,p,surface)
    channels={g.name:g for g in guides}
    selected=[channels["guide-front"],channels["guide-validation"]]
    if not selected[1].holdout:raise ValueError("The evaluation camera must be marked held out.")
    models=[model_for(BASE/"private/v2"),model_for(args.candidate)]
    poses_dir=ROOT/"runs/phrasing-review/retarget/normal-entry"
    clip=np.load(poses_dir/"trajectory.npz",allow_pickle=False);poses=clip["qpos"];fps=float(clip["fps"])
    audio=poses_dir/"voice.wav";env=mouth_envelope(audio,25)
    reference=avatar.display_model(False)
    rigs=[Rig(reference,model,poses,audio,"",detail=clip["avatar_detail"]) for model in models]
    data=[mujoco.MjData(model) for model in models];idx=[model.body("instructor_head").id for model in models]
    opt=mujoco.MjvOption();opt.geomgroup[3]=0
    def picture(i,renderer,seconds,guide,standback=False):
        k=min(round(seconds*fps),len(poses)-1);mdl,d=models[i],data[i]
        rigs[i].apply(d,k,poses[k]);amount=env[min(len(env)-1,round(seconds*25))]
        avatar.update_speech_mouth(mdl,d,amount);mujoco.mj_forward(mdl,d)
        Q=d.xmat[idx[i]].reshape(3,3);o=d.xpos[idx[i]]
        ca=mujoco.MjvCamera()
        direction=guide.cam[2][[2,0,1]];wd=Q@direction
        ca.azimuth=np.rad2deg(np.arctan2(-wd[1],-wd[0]));ca.elevation=-np.rad2deg(np.arcsin(np.clip(wd[2],-1,1)))
        ca.distance=1.0 if standback else .64
        ca.lookat[:]=o+Q@(np.array([.02,0,.045 if standback else .125]))
        renderer.update_scene(d,camera=ca,scene_option=opt)
        image=photographic_frame(renderer,mdl,enabled=i==1)
        return image,robot(lm)@Q.T+o,renderer.scene
    h=2*TH+114;board=Image.new("RGB",(TW*3+8,h),(244,244,239));draw=ImageDraw.Draw(board)
    draw.text((10,4),"Photographic appearance on the moving G1",font=font(22,True),fill=(28,40,44))
    for i,v in enumerate(("ImageGen reference","Measured-photo head / v2","Eight-view appearance")):draw.text((i*(TW+4)+8,37),v,font=font(16,True),fill=(28,40,44))
    # Use pauses for comparisons to neutral source photographs; the motion clip
    # below retains all jaw opening and closing throughout the utterance.
    results={};times=[2.52,7.08]
    with mujoco.Renderer(models[0],height=RH,width=RW) as r0,mujoco.Renderer(models[1],height=RH,width=RW) as r1:
        for row,g in enumerate(selected):
            y=64+row*(TH+24)
            draw.text((9,y), "Front  /  texture reference" if row==0 else "Three-quarter  /  independently generated, withheld from fitting and texture",font=font(15),fill=(28,40,44))
            y+=23;roi=target_crop(g);truth=source_view(g.rgb,roi);board.paste(Image.fromarray(truth),(0,y))
            rawmask=np.uint8(g.labels==3);mask=source_view(rawmask*255,roi)>245
            mask=cv2.erode(np.uint8(mask),np.ones((9,9),np.uint8))>0
            out={}
            for i,ren in enumerate((r0,r1)):
                image,world,scene=picture(i,ren,times[row],g)
                aligned_image=aligned(image,world,scene,g,lm,roi)
                board.paste(Image.fromarray(aligned_image),((i+1)*(TW+4),y))
                out[["measured_v2","eight_view"][i]]=inspect(truth,aligned_image,mask)
            results[g.name]=out
        board.save(args.output/"moving-g1-comparison.png")
        (args.output/"moving-g1-comparison.json").write_text(json.dumps(dict(source_trajectory=str(poses_dir/"trajectory.npz"),seconds=times,method="Same physics/neck, camera, jaw, studio light and rigid image alignment. The generated three-quarter was omitted from geometry and appearance. Metrics on the eroded segmented facial skin.",views=results),indent=2))
        measured=[]
        assets={x["name"]:x for x in json.loads((VIEWS/"views.json").read_text())}
        for name,label in [("interview-17.15","Original interview / measured shape input"),("winter","Tufts alumni photograph / independent identity reference")]:
            c=Camera(assets[name]);c.register(m,m.embed(m.local(p)))
            observed=c.points.copy();observed[:,1]*=-1
            measured.append((SimpleNamespace(name=name,cam=c.cam,rgb=c.rgb,labels=c.labels,points=observed),label))
        real_board=Image.new("RGB",(TW*3+8,h),(244,244,239));rd=ImageDraw.Draw(real_board)
        rd.text((10,4),"Both G1 heads beside the real professor",font=font(22,True),fill=(28,40,44))
        for i,vv in enumerate(("Real photograph","Measured-photo head / v2","Eight-view appearance")):
            rd.text((i*(TW+4)+8,37),vv,font=font(16,True),fill=(28,40,44))
        for row,(g,label) in enumerate(measured):
            y=64+row*(TH+24);rd.text((9,y),label,font=font(15),fill=(28,40,44));y+=23
            roi=target_crop(g);real_board.paste(Image.fromarray(source_view(g.rgb,roi)),(0,y))
            for j,ren in enumerate((r0,r1)):
                current_img,world,sc=picture(j,ren,times[row],g)
                real_board.paste(Image.fromarray(aligned(current_img,world,sc,g,lm,roi)),((j+1)*(TW+4),y))
        real_board.save(args.output/"moving-g1-real-identity.png")
        if args.moving:
            vid=args.output/"moving-g1-ab.mp4"
            write=imageio_ffmpeg.write_frames(str(vid),(960,552),fps=20,codec="libx264",quality=8,output_params=["-threads","2","-movflags","+faststart"])
            write.send(None)
            try:
                # Same recorded performance on each side. Framing includes arms at first,
                # followed by two closer views for facial and jaw tracking.
                for i in range(144):
                    t=.34+i/20;g=selected[0] if i<60 else selected[1]
                    frame=Image.new("RGB",(960,552),(35,43,47));dd=ImageDraw.Draw(frame)
                    for j,ren in enumerate((r0,r1)):
                        pic,_,_=picture(j,ren,t,g,standback=(i<54))
                        frame.paste(Image.fromarray(pic).resize((480,480),Image.Resampling.LANCZOS),(480*j,38))
                        dd.text((12+480*j,7),("Measured-photo head" if j==0 else "Eight-view appearance"),font=font(18,True),fill=(238,239,233))
                    dd.text((12,525),"Identical Unitree G1 trajectory, generated neck movement and speech-driven jaw on both sides.",font=font(14),fill=(215,222,218))
                    write.send(np.asarray(frame).tobytes())
            finally:write.close()
    print(json.dumps(results),flush=True)

if __name__=="__main__":main()
