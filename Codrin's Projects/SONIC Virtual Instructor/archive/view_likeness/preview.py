"""Composite the actual depth-tested appearance over the original SONIC physics trajectory."""
import argparse,json,subprocess,tempfile
from pathlib import Path
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw

from avatar import display_model,update_speech_mouth
from avatar_rig import Rig
from sonic import FPS
from speech import mouth_envelope
from render import font
from .build import PRIVATE,ROOT
from .render import Appearance,camera_setup


def replay(args):
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    appearance=Appearance(PRIVATE/"depth-layers"/args.style)
    with np.load(args.take/"trajectory.npz",allow_pickle=False) as a:
        poses=a["qpos"];detail=a["avatar_detail"]
        from stylized.facial_channels import read_performance,apply_performance
        face=read_performance(a)
    voice=args.take/"voice.wav";envelope=mouth_envelope(voice,args.fps)
    info=json.loads((args.take/"result.json").read_text(encoding="utf-8"))
    robot=display_model(False);model=display_model(True,style=args.style,studio=True)
    data=mujoco.MjData(model);rig=Rig(robot,model,poses,voice,info["motion"],detail)
    head=model.body("instructor_head").id
    wrist={model.body(side+"_wrist_yaw_link").id for side in ("left","right")}
    hand_ids=[]
    for i in range(model.nskin):
        if model.skin(i).name in ("instructor_likeness","sculpt_facial_surface","throat_and_collar"):model.skin_group[i]=5
    for g in range(model.ngeom):
        b=model.geom_bodyid[g]
        f=b
        while f>0 and f not in wrist:f=model.body_parentid[f]
        if f in wrist and model.geom_group[g]==1:hand_ids.append(g)
        while b>0 and b!=head:b=model.body_parentid[b]
        if b==head and model.geom(g).name!="avatar_mouth":model.geom_group[g]=5
    opt=mujoco.MjvOption();opt.geomgroup[3]=0;opt.geomgroup[5]=0;opt.skingroup[5]=0
    cam=mujoco.MjvCamera();cam.elevation=args.elevation
    w,h=args.width,args.height
    yy,xx=np.indices((h,w),dtype="f4")
    if args.framing=="face":model.vis.global_.fovy=14
    if args.angles:
        angles=list(args.angles);ticks=[round(args.at_time*FPS)]*len(angles)
    else:
        n=round((len(poses)-1)/FPS*args.fps)+1
        ticks=np.minimum(np.round(np.arange(n)*FPS/args.fps).astype(int),len(poses)-1)
        # Swing smoothly over both side profiles, with an intervening frontal view.
        angles=77*np.sin(np.linspace(0,2*np.pi,n)-.30)
    records=[];panels=[];most_occluded=0
    target=args.output/"orbit-noaudio.mp4"
    writer=None if args.angles else imageio_ffmpeg.write_frames(str(target),(w,h),fps=args.fps,
        codec="libx264",quality=9,macro_block_size=2,ffmpeg_log_level="error",output_params=["-threads","2"])
    with mujoco.Renderer(model,height=h,width=w) as r:
        if writer:writer.send(None)
        try:
            for frame,(tick,yaw) in enumerate(zip(ticks,angles)):
                idx=min(int(round(tick*args.fps/FPS)),len(envelope)-1)
                amount=float(envelope[idx])
                rig.apply(data,tick,poses[tick]);update_speech_mouth(model,data,amount)
                channels=None
                if face is not None:
                    moment=min((tick/FPS)*30,len(face)-1);k=int(moment)
                    channels=face[k]+(face[min(k+1,len(face)-1)]-face[k])*(moment-k)
                    if args.style=="animated":apply_performance(model,data,face,tick/FPS)
                mujoco.mj_forward(model,data)
                if args.framing=="face":
                    origin=data.xpos[head]+data.xmat[head].reshape(3,3)@np.array([.025,0,.126])
                else:
                    origin=data.xpos[head]+np.array([.027,0,.10])
                offset={"face":.0,"portrait":.008,"body":.30}[args.framing]
                cam.lookat[:]=origin-np.array([0,0,offset])
                cam.azimuth=(180+float(yaw))%360;cam.distance={"face":1.59,"portrait":.61,"body":1.74}[args.framing]
                r.disable_depth_rendering();r.update_scene(data,camera=cam,scene_option=opt)
                native=r.render().copy();params=camera_setup(r);r.enable_depth_rendering();depth=r.render().copy()
                r.disable_depth_rendering();r.enable_segmentation_rendering()
                seg=r.render().copy();r.disable_segmentation_rendering()
                fingers=np.isin(seg[:,:,0],hand_ids)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                # The image ends at its own neckline. The avatar's fitted
                # throat fills only that small boundary as shots turn toward a
                # shoulder. It cannot introduce a second face, jaw or hair.
                opt.skingroup[5]=1;opt.geomgroup[5]=1
                r.enable_depth_rendering();r.update_scene(data,camera=cam,scene_option=opt);full_depth=r.render().copy()
                r.disable_depth_rendering();full_rgb=r.render().copy()
                opt.skingroup[5]=0;opt.geomgroup[5]=0
                up=data.xmat[head].reshape(3,3)[:,2]
                vertical=(params["pos"]-data.xpos[head])@up+full_depth*(params["forward"]@up
                    +((xx+.5-w*.5)/params["f"])*(params["side"]@up)+((h*.5-yy-.5)/params["f"])*(params["up"]@up))
                throat=(vertical<.056)&(full_depth<depth-.0008)
                native[throat]=full_rgb[throat]
                result,metrics=appearance.render(model,data,params,native,depth,amount,prior=(full_rgb,full_depth),
                                                 facial=channels if args.style=="realistic" else None,hand_mask=fingers,
                                                 surface_detail=args.appearance=="detail")
                metrics["tick"]=int(tick);records.append(metrics)
                if metrics["occluding_hand_pixels"]>most_occluded:
                    most_occluded=metrics["occluding_hand_pixels"]
                    Image.fromarray(result).save(args.output/"foreground-hand.png")
                    (args.output/"foreground-hand.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
                if not args.angles and frame==round(.35*args.fps):
                    Image.fromarray(result).save(args.output/"speaking-frame.png")
                    Image.fromarray(full_rgb).save(args.output/"mesh-same-frame.png")
                    (args.output/"speaking-camera.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
                if args.angles:
                    image=Image.fromarray(result);image.save(args.output/f"camera-{frame:02d}.png")
                    panels.append(image.resize((250,round(250*h/w))))
                elif frame in (0,len(ticks)//4,len(ticks)//2,3*len(ticks)//4):
                    Image.fromarray(result).save(args.output/f"orbit-{frame:03d}.png")
                if writer:writer.send(result.tobytes())
        finally:
            if writer:writer.close()
    if panels:
        sheet=Image.new("RGB",(250*len(panels),panels[0].height+24),(35,41,45));draw=ImageDraw.Draw(sheet)
        for i,img in enumerate(panels):
            sheet.paste(img,(250*i,0));draw.text((250*i+6,img.height+2),f"{records[i]['yaw']:+.0f}°",font=font(15),fill="white")
        sheet.save(args.output/"camera-strip.jpg",quality=94)
    elif writer:
        video=args.output/"orbit.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y","-i",str(target),
                        "-i",str(voice),"-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-b:a","112k",
                        "-movflags","+faststart",str(video)],check=True)
        target.unlink()
    (args.output/"camera.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
    print(len(records), min(q["px"] for q in records),max(q["px"] for q in records),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--style",choices=("realistic","animated"),default="realistic")
    p.add_argument("--take",type=Path,default=ROOT/"runs/phrasing-review/professor-feedback")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--angles",type=float,nargs="+")
    p.add_argument("--at-time",type=float,default=1.6)
    p.add_argument("--elevation",type=float,default=-4.8)
    p.add_argument("--appearance",choices=("detail","layers"),default="detail")
    p.add_argument("--width",type=int,default=600);p.add_argument("--height",type=int,default=540)
    p.add_argument("--framing",choices=("face","portrait","body"),default="portrait")
    p.add_argument("--fps",type=int,default=18)
    replay(p.parse_args())
