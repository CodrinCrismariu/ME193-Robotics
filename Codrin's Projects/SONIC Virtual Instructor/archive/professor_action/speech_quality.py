"""Compare two speaking models on the same professor audio and SONIC controller."""
from argparse import ArgumentParser
from contextlib import closing
import hashlib
import json
from math import gcd
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import resample_poly
import soundfile as sf

from sonic import ASSETS, body_metrics

FPS=25
SAMPLE_RATE=48000
PANEL=532
VIEW=466
WIDTH=2*PANEL
HEIGHT=540


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_view(model):
    model.vis.global_.offwidth=max(PANEL,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(VIEW,model.vis.global_.offheight)
    model.vis.headlight.ambient[:]=[.45,.45,.45]
    model.vis.headlight.diffuse[:]=[.60,.60,.60]
    camera=mujoco.MjvCamera()
    camera.azimuth,camera.elevation,camera.distance=138,1.5,1.96
    camera.lookat[:]=[0,0,.72]
    return camera


def read_run(folder):
    meta=json.loads((folder/"hybrid.json").read_text(encoding="utf8"))
    with np.load(folder/"session.npz",allow_pickle=False) as data:
        clock,poses,owners=(data[key] for key in ("clock","poses","owners"))
    clock=clock-meta["playback_epoch"]
    if np.any(np.diff(clock)<=0):
        raise ValueError("Expected the log at monotonic high-resolution control ticks")
    if not np.isfinite(poses).all():
        raise ValueError("Expected finite G1 poses")
    return meta,clock,poses,owners


def metrics(model,track):
    meta,time,poses,owners=track
    one=(time>=0)&(time<meta["motion_offset_s"])
    two=(time>=meta["continuation"]["start_s"])&(time<meta["elapsed_s"])
    body=body_metrics(model,poses)
    wrists=body["local"][:,4:6]
    shoulders=body["local"][:,2:4]
    hand_speed=50*np.linalg.norm(np.diff(wrists,axis=0),axis=2)
    acceleration=50*50*np.linalg.norm(np.diff(wrists,n=2,axis=0),axis=2)
    torso=[]
    data=mujoco.MjData(model)
    torso_id=model.body("torso_link").id
    for pose in poses:
        data.qpos[:]=pose
        mujoco.mj_kinematics(model,data)
        mat=data.xmat[torso_id].reshape(3,3)
        torso.append(np.arctan2(mat[1,0],mat[0,0]))
    torso=np.rad2deg(np.unwrap(torso))
    parts={}
    for name,region in (("before_bow",one),("continuation",two)):
        use=region&(owners=="speech")
        speeds=use[1:]&use[:-1]
        accels=use[:-2]&use[1:-1]&use[2:]
        if not speeds.any() or not accels.any():
            raise ValueError("Too few consecutive speaking frames to score")
        near=np.linalg.norm(wrists[use]-shoulders[use],axis=2)<.10
        parts[name]=dict(knee_median_deg=np.median(np.rad2deg(poses[use][:,[10,16]]),axis=0).tolist(),
                         torso_pitch_span_p90_deg=float(np.ptp(np.quantile(np.rad2deg(body["pitch"][use]),[.05,.95]))),
                         torso_yaw_span_p90_deg=float(np.ptp(np.quantile(torso[use],[.05,.95]))),
                         wrist_speed_p95_m_s=np.quantile(hand_speed[speeds],.95,axis=0).tolist(),
                         wrist_acceleration_p95_m_s2=np.quantile(acceleration[accels],.95,axis=0).tolist(),
                         wrist_near_shoulder_pct=(100*near.mean(axis=0)).tolist(),
                         kept_control_ticks=int(use.sum()))
    in_reply=time[(time>=0)&(time<meta["elapsed_s"])]
    return dict(speech=parts,cue_error_ms=meta["cue"]["error_ms"],checks=meta["checks"],
                effective_control_hz=float((len(in_reply)-1)/np.ptp(in_reply)),
                support_drift_before_bow_cm=meta["speech_before"]["foot_xy_max_from_window_start_cm"],
                support_drift_continuation_cm=meta["continuation"]["speech"]["foot_xy_max_from_window_start_cm"])


def audio_track(original,continuation,meta,length):
    tracks=((original,meta["wav_sha256"],0.),
            (continuation,meta["continuation"]["wav_sha256"],meta["continuation"]["start_s"]))
    sound=np.zeros(length*int(SAMPLE_RATE/FPS),"f4")
    for path,sha,start in tracks:
        if digest(path)!=sha:
            raise ValueError("Audio used for motion differs from the soundtrack")
        data,rate=sf.read(path,dtype="float32")
        d=gcd(rate,SAMPLE_RATE)
        pcm=resample_poly(data,SAMPLE_RATE//d,rate//d)
        offset=round(start*SAMPLE_RATE)
        sound[offset:offset+len(pcm)]=pcm
    return sound


def font(points):
    for name in ("segoeui.ttf","DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name,points)
        except OSError:
            pass
    return ImageFont.load_default(size=points)


def render(model,earlier,human,original,continuation,out,
           titles=("Previous co-speech","SemTalk with a captured stance")):
    meta=earlier[0]
    seconds=meta["elapsed_s"]+1.5
    frames=int(np.ceil(seconds*FPS))
    pcm=audio_track(original,continuation,meta,frames)
    camera=setup_view(model)
    scene=mujoco.MjvOption()
    scene.sitegroup.fill(0)
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    canvas=Image.new("RGB",(WIDTH,HEIGHT),"#142120")
    labels=ImageDraw.Draw(canvas)
    mid=WIDTH/2
    labels.text((mid,9),"Same audio and SONIC controller",font=font(17),fill="#b9d6cb",anchor="mt")
    for x,label in zip((PANEL/2,PANEL*1.5),titles):
        labels.text((x,31),label,font=font(21),fill="#edf6f0",anchor="mt")
    with TemporaryDirectory(prefix="co-speech-render-") as work:
        work=Path(work)
        draft=work/"pictures.mp4"
        writer=imageio_ffmpeg.write_frames(str(draft),(WIDTH,HEIGHT),fps=FPS,codec="libx264",
                        quality=None,macro_block_size=2,ffmpeg_log_level="error",
                        output_params=["-crf","21","-preset","veryfast","-threads","3"])
        data=mujoco.MjData(model)
        with closing(writer),mujoco.Renderer(model,width=PANEL,height=VIEW) as renderer:
            writer.send(None)
            for i in range(frames):
                when=i/FPS
                image=canvas.copy()
                label=ImageDraw.Draw(image)
                for panel,track in enumerate((earlier,human)):
                    _,time,poses,owners=track
                    j=np.clip(np.searchsorted(time,when,side="right")-1,0,len(time)-1)
                    data.qpos[:]=poses[j]
                    mujoco.mj_forward(model,data)
                    renderer.update_scene(data,camera=camera,scene_option=scene)
                    image.paste(Image.fromarray(renderer.render()),(panel*PANEL,56))
                    names={"kimodo":"Kimodo bow","speech":"Speaking","listening":"Listening"}
                    label.text((panel*PANEL+PANEL/2,535),names[owners[j]],font=font(13),
                               fill="#b7d3cb",anchor="mb")
                writer.send(np.asarray(image))
        sound=work/"voice.wav"
        sf.write(sound,pcm,SAMPLE_RATE,subtype="PCM_16")
        clip=work/"final.mp4"
        subprocess.run([ff,"-y","-v","error","-i",str(draft),"-i",str(sound),"-c:v","copy",
                        "-c:a","aac","-b:a","160k","-movflags","+faststart",str(clip)],check=True)
        recovered=subprocess.check_output([ff,"-v","error","-i",str(clip),"-vn","-ac","1",
                                            "-ar",str(SAMPLE_RATE),"-f","f32le","pipe:1"])
        audio=np.frombuffer(recovered,"<f4")[:len(pcm)]
        correlation=float(np.dot(audio,pcm)/(np.linalg.norm(audio)*np.linalg.norm(pcm)))
        if correlation<.995:
            raise ValueError("Comparison soundtrack is out of sync")
        import shutil
        shutil.copy2(clip,out)
    return dict(seconds=frames/FPS,frames=frames,audio_correlation=correlation,sha256=digest(out))


def main():
    parser=ArgumentParser(description=__doc__)
    for name in ("compact","human","narration","continuation","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--metrics-only",action="store_true")
    args=parser.parse_args()
    a,b=read_run(args.compact),read_run(args.human)
    for key in ("wav_sha256","selected_kimodo_sha256","seconds"):
        if a[0][key]!=b[0][key]:
            raise ValueError("Comparison does not use the same audio and stock Kimodo trajectory")
    if a[0]["continuation"]["wav_sha256"]!=b[0]["continuation"]["wav_sha256"]:
        raise ValueError("Comparison does not use the same continuation audio")
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    receipt=dict(earlier=metrics(model,a),human=metrics(model,b),
                 audio_sha256=a[0]["wav_sha256"],continuation_sha256=a[0]["continuation"]["wav_sha256"],
                 kimodo_sha256=a[0]["selected_kimodo_sha256"])
    if not args.metrics_only:
        receipt["media"]=render(model,a,b,args.narration,args.continuation,args.out)
    args.out.with_suffix(".json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
