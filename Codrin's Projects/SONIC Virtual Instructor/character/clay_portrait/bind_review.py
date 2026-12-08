"""Measure the actual skin, pupil and incisor movement on the recorded speaking G1."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation

from character.avatar import display_model,update_speech_mouth
from character.avatar_rig import Rig
from character.clay_portrait.bind import RIG,rig_info,ROOT as PORTRAIT
from character.stylized.sculpt import robot as head_coordinates
from character.clay_portrait.bind_speech import controls,lip_points
from render import font
from motion.sonic import ROOT,FPS
from voice.speech import mouth_envelope
from character.stylized.facial_channels import read_performance,apply_performance


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def sample_take(take):
    with np.load(take/"trajectory.npz") as archive:
        poses=archive["qpos"];detail=archive["avatar_detail"];channels=read_performance(archive)
    voice=take/"voice.wav";env=mouth_envelope(voice,25)
    avatar=display_model(True,style="animated");data=mujoco.MjData(avatar);c=controls(avatar)
    rig=Rig(display_model(False),avatar,poses,voice,"",detail)
    events=rig.articulated_voice.events
    ti=np.arange(0,len(poses),2)
    if ti[-1]!=len(poses)-1:ti=np.r_[ti,len(poses)-1]
    metrics=[];head=avatar.body("instructor_head").id
    features=[]
    with np.load(PORTRAIT/"face/face-registration.npz",allow_pickle=False) as rest:
        for side in ("left","right"):
            piv=rig_info()["anchors_robot"]["sculpt_eye_"+side]
            U=head_coordinates(rest["eye_upper_"+side]);L=head_coordinates(rest["eye_lower_"+side])
            # Evaluate both edges at the same horizontal cross-sections of the eye.
            span=min(np.ptp(U[:,1]),np.ptp(L[:,1]));samples=piv[1]+span*np.linspace(-.18,.18,11)
            def at(curve):
                order=np.argsort(curve[:,1])
                return np.column_stack([np.interp(samples,curve[order,1],curve[order,k]) for k in range(3)])
            pupil=next(p for p in rig_info()["parts"] if p["source_node"]=="Pupil_"+side)
            with np.load(RIG/(pupil["name"]+".npz"),allow_pickle=False) as surface:
                v=surface["vertices"];apex=v[v[:,0]>=np.quantile(v[:,0],.975)].mean(0)
            curve=[(avatar.body("sculpt_"+k+"_"+side).id,v-np.asarray(piv)) for k,v in
                   (("upper",at(U)),("lower",at(L)),("eye",apex[None]))]
            features.append(curve)
    for f,tick in enumerate(ti):
        t=tick/FPS;rig.apply(data,tick,poses[tick])
        update_speech_mouth(avatar,data,env[min(f,len(env)-1)])
        apply_performance(avatar,data,channels,t);mujoco.mj_kinematics(avatar,data)
        upper,lower=lip_points(data,c);diff=upper[11:-11]-lower[11:-11]
        center=(upper+lower)*.5;w=data.userdata[-56:]
        widths=np.ptp(center[3:-3,1])
        eye=[]
        for s in ("left","right"):
            j=avatar.body("sculpt_eye_"+s).id
            rot=data.xmat[head].reshape(3,3).T@data.xmat[j].reshape(3,3)
            eye.append(Rotation.from_matrix(rot).as_rotvec(degrees=True).tolist())
        gap_eye=[];pupil_xyz=[]
        for curve in features:
            projected=[(p@data.xmat[j].reshape(3,3).T+data.xpos[j]-data.xpos[head])@data.xmat[head].reshape(3,3)
                       for j,p in curve]
            gap_eye.append(float(np.median(projected[0][:,2]-projected[1][:,2])*1000))
            pupil_xyz.append((projected[2][0]*1000).tolist())
        metrics.append(dict(time=round(float(t),5),median_gap_mm=float(np.median(np.linalg.norm(diff,axis=1))*1000),
             median_vertical_gap_mm=float(np.median(diff[:,2])*1000),p90_gap_mm=float(np.percentile(np.linalg.norm(diff,axis=1),90)*1000),
             width_mm=float(widths*1000),jaw_degrees=float(np.degrees(data.qpos[c["jaw"]])),contact=float(w[51]),
             upper_lip_mm=float(np.mean(data.qpos[c["addresses"][:3,0]])*1000),
             median_lower_lip_to_upper_incisors_mm=float(np.median(np.linalg.norm(lower[20:45]-c["incisor"][20:45],axis=1))*1000),
             lower_lip_mm=float(np.mean(data.qpos[c["addresses"][3:,0]])*1000),gaze_degrees=eye,
             lid_gap_mm=gap_eye,pupil_position_mm=pupil_xyz,
             blink=[float(data.qpos[avatar.jnt_qposadr[avatar.joint("sculpt_blink_upper_"+side).id]]) for side in ("left","right")]))
    return metrics,events

def measure(take,out):
    out.mkdir(parents=True,exist_ok=True);m,events=sample_take(take)
    clips=[];times=np.array([q["time"] for q in m])
    for ev in events:
        if ev["phone"]=="SIL":continue
        duration=ev["end"]-ev["start"]
        ix=np.flatnonzero((times>=ev["start"]-.005)&(times<=ev["end"]+.005))
        if not len(ix):ix=np.array([int(np.argmin(abs(times-(ev["start"]+ev["end"])*.5)))])
        if ev["phone"] in ("P","B","M"):ix0=ix[np.argmax([m[i]["contact"] for i in ix])]
        else:ix0=ix[np.argmin(abs(times[ix]-(ev["start"]+duration*.52)))]
        clips.append(dict(**ev,frame=int(ix0),**{k:round(m[ix0][k],3) for k in (
              "time","median_gap_mm","p90_gap_mm","median_vertical_gap_mm","width_mm","jaw_degrees","upper_lip_mm","lower_lip_mm","median_lower_lip_to_upper_incisors_mm")}))
    selection=[]
    for name,ph in (("imagine","M"),("wheel","W"),("wheel","IY"),("if","F"),("measures","M"),("push","P")):
        entry=next((e for e in clips if e["word"]==name and e["phone"]==ph),None)
        if entry:selection.append(entry)
    if len(selection)<6:
        for group in (("M","P","B"),("W","UW","OW"),("IY","IH"),("F","V"),("AA","AE","AH"),("EY","EH")):
            e=next((c for c in clips if c["phone"] in group and c not in selection),None)
            if e is not None:selection.append(e)
            if len(selection)==6:break
    gaps=[q["median_gap_mm"] for q in m]
    g=np.array([q["gaze_degrees"] for q in m]);b=np.array([q["blink"] for q in m])
    eye_gap=np.array([q["lid_gap_mm"] for q in m]);pupils=np.array([q["pupil_position_mm"] for q in m])
    outdata=dict(take=take.name,voice_sha256=digest(take/"voice.wav"),source_sha256=rig_info()["geometry_sources"],
        mode="Artist's barycentrically measured upper/lower surfaces under the actual G1, jaw, lip, and corner bone transforms",
        evaluated_pairs=43,total_anatomical_pairs=65,samples=len(m),sample_rate_hz=25,
        median_lip_distance_range_mm=[round(float(min(gaps)),3),round(float(max(gaps)),3)],
        left_and_right_gaze_span_degrees=np.linalg.norm(np.ptp(g,axis=0),axis=1).round(3).tolist(),
        left_and_right_pupil_surface_excursion_mm=np.linalg.norm(np.ptp(pupils,axis=0),axis=1).round(3).tolist(),
        left_and_right_visible_lid_gap_range_mm=np.column_stack((eye_gap.min(0),eye_gap.max(0))).round(3).tolist(),
        upper_lid_motion_radians=np.ptp(b,axis=0).round(4).tolist(),displayed_events=selection,
        all_utterance_phone_events=clips,frames=m)
    (out/"mouth-validation.json").write_text(json.dumps(outdata,indent=2),encoding="utf8")
    print([(e["word"],e["phone"],e["time"],e["median_gap_mm"]) for e in selection],flush=True)
    return outdata


def sheet(out):
    data=json.loads((out/"mouth-validation.json").read_text(encoding="utf8"));rows=data["displayed_events"]
    w,h=414,342;page=Image.new("RGB",(3*w,2*(h+54)),(28,36,41));draw=ImageDraw.Draw(page)
    for i,ev in enumerate(rows):
        x=i%3*w;y=i//3*(h+54)
        frame=Image.open(out/"angles"/f"mouth-{i}.png").convert("RGB")
        frame=frame.resize((w,h),Image.Resampling.LANCZOS)
        page.paste(frame,(x,y))
        draw.text((x+12,y+h+5),f'“{ev["word"]}”  /{ev["phone"].lower()}/',font=font(17,True),fill=(244,241,230))
        draw.text((x+12,y+h+29),f'{ev["time"]:.2f} s   ·   median lip separation {ev["median_gap_mm"]:.1f} mm',
                  font=font(13),fill=(191,201,204))
    page.save(out/"mouth-contact-sheet.jpg",quality=95)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("mode",choices=("metrics","sheet"))
    q.add_argument("--take",type=Path,default=ROOT/"runs/phrasing-review/professor-feedback")
    q.add_argument("--out",type=Path,default=ROOT/"runs/phrasing-review/clay-portrait")
    a=q.parse_args();os.environ["INSTRUCTOR_CLAY_SOURCE"]="clay-portrait"
    measure(a.take,a.out) if a.mode=="metrics" else sheet(a.out)
