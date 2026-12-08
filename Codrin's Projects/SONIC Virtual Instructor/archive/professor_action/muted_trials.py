"""Render 20 unseen instructions with the same audio conditioning and blinded trial numbers."""
import argparse
from concurrent.futures import Future
import json
from pathlib import Path
from threading import Event
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw
import soundfile as sf
from head_display.record_simulation import studio_lighting
from head_display.token_runtime import TokenPolicy
from render import font
from sonic import ROOT,ASSETS,body_metrics,rollout,session
from speech_features import Meaning

def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    trials=json.loads(args.instructions.read_text())
    order=np.random.default_rng(1937).permutation(len(trials))
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"));studio_lighting(model)
    dec=session("model_decoder");policy=TokenPolicy(args.model);meaning=Meaning(threads=1)
    folder=ROOT/"runs/mouth-speech-review/stereo"
    ref=json.loads((folder/"voice.json").read_text())["spoken_text"]
    ready=Future();ready.set_result(True);key=[]
    model.vis.global_.offwidth=620;model.vis.global_.offheight=510
    d=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.azimuth=142;cam.elevation=-7;cam.distance=2.35
    video=imageio_ffmpeg.write_frames(str(args.out/"muted-motion-tests.mp4"),(620,554),fps=25,codec="libx264",quality=7,macro_block_size=2,ffmpeg_log_level="error")
    video.send(None)
    total_frames=0
    try:
        with mujoco.Renderer(model,height=510,width=620) as renderer:
            for blinded,idx in enumerate(order,1):
                row=trials[idx];state=policy.start(np.random.default_rng(392+int(idx)))
                state.condition(row["instruction"],meaning)
                z=state.phrase(ref,meaning,folder,ready,lambda:None,Event())
                tail=state.settle()
                # Keep the floor and camera fixed so a backward step stays visible.
                q=rollout(np.vstack([z,tail]),model,dec)
                m=body_metrics(model,q);w=m["local"][:,4:6]-m["local"][:,2:4]
                initial=m["local"][0,4:6]-m["local"][0,2:4]
                peak_h=np.argmax(w[:,:,2],axis=0)
                heading=float(np.arctan2(2*q[0,3]*q[0,6]+2*q[0,4]*q[0,5],1-2*(q[0,5]**2+q[0,6]**2)))
                forward=(q[:,:2]-q[0,:2])@np.array([np.cos(heading),np.sin(heading)])
                nframes=(len(q)+1)//2
                np.savez_compressed(args.out/f"trial-{blinded:02d}.npz",qpos=q.astype("f4"),reference=np.vstack([z,tail]),fps=50)
                key.append(dict(**row,trial=blinded,source_audio=folder.name,
                    video_start_s=total_frames/25,video_end_s=(total_frames+nframes)/25,
                    hand_peak_s=(peak_h/50).round(3).tolist(),hand_lift_m=(w[:,:,2].max(0)-initial[:,2]).round(3).tolist(),
                    pelvis_forward_end_m=round(float(forward[-1]),3),
                    pelvis_forward_range_m=[round(float(forward.min()),3),round(float(forward.max()),3)],
                    reach_forward_m=w[:,:,0].max(0).round(3).tolist(),reach_above_shoulder_m=w[:,:,2].max(0).round(3).tolist(),
                    trunk_range_deg=round(float(np.rad2deg(np.ptp(m["pitch"]))),2),
                    pelvis_min_m=round(float(q[:,2].min()),3)))
                total_frames+=nframes
                (args.out/"motion-test-key.json").write_text(json.dumps(key,indent=2))
                frames=range(0,len(q),2)
                cam.lookat[:]=[q[0,0],q[0,1],.67]
                for i in frames:
                    d.qpos[:]=q[i];mujoco.mj_forward(model,d)
                    renderer.update_scene(d,camera=cam);im=Image.new("RGB",(620,554),"#18282e")
                    im.paste(Image.fromarray(renderer.render()),(0,44))
                    ImageDraw.Draw(im).text((14,8),f"Trial {blinded:02d}",font=font(21,True),fill="#eef4ee")
                    video.send(np.asarray(im).tobytes())
                print(blinded,flush=True)
    finally:video.close()
    (args.out/"motion-test-key.json").write_text(json.dumps(key,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--instructions",type=Path,default=ROOT/"data/professor-action/motion-test.json")
    run(p.parse_args())

