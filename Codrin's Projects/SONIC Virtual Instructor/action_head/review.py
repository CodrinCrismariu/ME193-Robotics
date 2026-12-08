"""Render matched source capture and physics rollouts with their original audio."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import soundfile as sf

from action_head.captures import REVIEW, SOURCE, TAKES, capture
from head_display.record_simulation import studio_lighting
from reference_track import to_control_rate, track_reference
from render import font
from sonic import ASSETS, FPS, session
from verify_body_tracking import kinematics
from whole_body import BASIS, WholeBodyRetarget

# A fixed adult reference skeleton displays the measured rotations and root translation.
# Subject-specific surface geometry is not needed for comparing gesture timing.
PARENTS = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
OFFSETS = np.array([[0,0,0],[.092,-.065,0],[-.092,-.065,0],[0,.11,0],
    [0,-.40,0],[0,-.40,0],[0,.12,0],[0,-.40,0],[0,-.40,0],[0,.13,0],
    [0,-.045,.13],[0,-.045,.13],[0,.16,0],[.085,.095,0],[-.085,.095,0],
    [0,.14,0],[.095,0,0],[-.095,0,0],[.26,0,0],[-.26,0,0],[.245,0,0],[-.245,0,0]])
W,H = 480,430


def human_points(motion):
    local=Rotation.from_rotvec(motion["poses"][:,:22].reshape(-1,3)).as_matrix().reshape(-1,22,3,3)
    rot=local.copy()
    points=np.zeros((len(local),26,3))
    points[:,0]=motion["translation"]-motion["translation"][0]
    for i in range(1,22):
        parent=PARENTS[i]
        points[:,i]=points[:,parent]+rot[:,parent]@OFFSETS[i]
        rot[:,i]=rot[:,parent]@local[:,i]
    for j, sign in ((20,1),(21,-1)):
        i=22+2*(j-20)
        points[:,i]=points[:,j]+rot[:,j]@np.array([sign*.115,0,.035])
        points[:,i+1]=points[:,j]+rot[:,j]@np.array([sign*.115,0,-.035])
    points=points@BASIS.T
    heading=BASIS@rot[0,0]@BASIS.T
    points=points@Rotation.from_euler("z", -np.arctan2(heading[1,0],heading[0,0])).as_matrix().T
    return points


def draw_human(p, azimuth=156.):
    # Orthographic view from the same front-quarter as the robot.
    az, el = np.deg2rad([azimuth, 7.])
    u=np.array([np.sin(az),-np.cos(az),0.]); v=np.array([np.cos(az)*np.sin(el),np.sin(az)*np.sin(el),np.cos(el)])
    xy=np.stack((W/2+200*(p@u), H*.47-200*(p@v)),axis=-1)
    im=Image.new("RGB",(W,H),"#202d36");d=ImageDraw.Draw(im)
    for k in range(1,22):
        a,b=tuple(xy[PARENTS[k]]),tuple(xy[k])
        color="#82cfc6" if k in (1,4,7,10,13,16,18,20) else "#f3bd89" if k in (2,5,8,11,14,17,19,21) else "#d3dae2"
        d.line([a,b], fill=color,width=10 if k in (4,5,7,8,16,17) else 6)
        x,y=b;d.ellipse((x-4,y-4,x+4,y+4),fill=color)
    for j,a in ((20,22),(21,24)):
        d.polygon([tuple(xy[j]),tuple(xy[a]),tuple(xy[a+1])],fill="#eee2ca")
    x,y=xy[15];d.ellipse((x-12,y-18,x+12,y+10),fill="#d3dae2")
    return im


def encode_panel(output, sections, azimuth=156.):
    output=Path(output)
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    studio_lighting(model); model.vis.global_.offwidth=W;model.vis.global_.offheight=H
    data=mujoco.MjData(model);opt=mujoco.MjvOption();opt.sitegroup[:]=0
    camera=mujoco.MjvCamera();camera.azimuth=azimuth;camera.elevation=-7;camera.distance=2.3
    sr=24000; audio=[]
    with TemporaryDirectory(dir=output.parent) as temp, ExitStack() as stack:
        temp=Path(temp); ren=stack.enter_context(mujoco.Renderer(model,height=H,width=W))
        wr=imageio_ffmpeg.write_frames(str(temp/"video.mp4"),(W*2,H+92),fps=25,codec="libx264",quality=8,macro_block_size=2,ffmpeg_log_level="error")
        wr.send(None);stack.callback(wr.close)
        for section in sections:
            secs=len(section["audio"])/section["sr"]; frames=round(secs*25)
            n=round(frames*sr/25)
            audio.append(np.interp(np.arange(n)/sr,np.arange(len(section["audio"]))/section["sr"],section["audio"]))
            for f in range(frames):
                im=Image.new("RGB",(W*2,H+92),"#172329");d=ImageDraw.Draw(im)
                d.text((16,8),section["name"],font=font(21,True),fill="#f2f4ef")
                for j,(label,kind,array) in enumerate(section["panels"]):
                    d.text((j*W+16,48),label,font=font(16),fill="#c1d7cb")
                    if kind=="human":
                        pane=draw_human(array[min(len(array)-1,round(f*30/25))], azimuth)
                    else:
                        pose=array[min(len(array)-1,2*f)]
                        data.qpos[:]=pose;mujoco.mj_forward(model,data)
                        camera.lookat[:]=[pose[0],pose[1],.67]
                        ren.update_scene(data,camera=camera,scene_option=opt)
                        pane=Image.fromarray(ren.render())
                    im.paste(pane,(j*W,76))
                wr.send(np.asarray(im).tobytes())
        wr.close();sf.write(temp/"audio.wav",np.concatenate(audio),sr)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-i",str(temp/"video.mp4"),"-i",str(temp/"audio.wav"),"-c:v","copy","-c:a","aac","-movflags","+faststart","-shortest",str(output)],check=True)


def oracle():
    REVIEW.mkdir(parents=True,exist_ok=True)
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    retarget=WholeBodyRetarget(model);enc=session("model_encoder");dec=session("model_decoder")
    sections=[]; rows=[]
    for name,ident,start,secs in TAKES:
        source=capture(ident,start,secs);joints,root,detail,measures=retarget(source)
        q,rot=to_control_rate(joints,root,30)
        tokens,pose=track_reference(q,rot,model,enc,dec)
        goal=np.c_[np.zeros((len(q),3)),Rotation.from_matrix(rot).as_quat()[:,[3,0,1,2]],q]
        ra,pa=kinematics(model,pose[:-1]);rg,pg=kinematics(model,goal)
        rel=lambda a: a[:,0].transpose(0,2,1)[:,None]@a[:,1:3]
        err=rel(rg)@rel(ra).transpose(0,1,3,2)
        row=dict(clip=ident,kind=name,start=start,seconds=secs,**measures,
          reference_knee_deg=np.rad2deg(np.median(q[:,[3,9]],axis=0)).round(2).tolist(),
          simulated_knee_deg=np.rad2deg(np.median(pose[:,[10,16]],axis=0)).round(2).tolist(),
          wrist_orientation_error_deg=np.rad2deg(np.median(Rotation.from_matrix(err.reshape(-1,3,3)).magnitude())).round(2),
          pelvis_min_m=round(float(pose[:,2].min()),3))
        rows.append(row);print(row,flush=True)
        with sf.SoundFile(SOURCE/"audio"/(ident+".wav")) as file:
            sr=file.samplerate;file.seek(round(start*sr));audio=file.read(round(secs*sr))
        sections.append(dict(name=name+"  /  "+ident,audio=audio,sr=sr,panels=[
            ("Source speaker  Â·  captured motion on reference skeleton","human",human_points(source)),
            ("Unitree G1  Â·  SONIC physics","g1",pose)]))
    (REVIEW/"capture-tracking.json").write_text(json.dumps(rows,indent=2))
    encode_panel(REVIEW/"speaker-and-g1.mp4",sections)


if __name__=="__main__":
    oracle()

