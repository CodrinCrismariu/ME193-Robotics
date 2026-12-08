"""Render both true 3-D candidates at the camera estimated from an independent clay portrait."""
import argparse
import json
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from character.stylized.clay_views import CANDIDATE,GUIDES

def prepare():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions,vision
    from character.stylized.sculpt import ROOT
    rgb=cv2.cvtColor(cv2.imread(str(GUIDES/"clay-withheld.png")),cv2.COLOR_BGR2RGB)
    h,w=rgb.shape[:2]
    with vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ROOT/"assets/likeness/models/face.task")),num_faces=1)) as detector:
        face=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)).face_landmarks[0]
    points=np.array([[p.x*w,p.y*h,-p.z*w] for p in face[:468]])
    np.savez_compressed(CANDIDATE/"evaluation-camera.npz",points=points)

def render(c,variant,size=560):
    import mujoco
    from character.avatar import display_model
    from character.stylized.sculpt import robot
    from character.stylized.character import eyes
    os.environ["INSTRUCTOR_CLAY_CANDIDATE"]="1" if variant=="reconstructed" else "0"
    model=display_model(True,style="animated",studio=True);data=mujoco.MjData(model)
    # The face is neutral for this comparison. The generated gaze and jaw are used in the movie.
    if variant=="baseline":eyes(model,data)
    mujoco.mj_forward(model,data)
    head=model.body("instructor_head").id;hr=data.xmat[head].reshape(3,3)
    axes=np.eye(3)[[2,0,1]]
    h,w=c.rgb.shape[:2]
    cx=(w*.5-c.shift[0])/c.scale;cy=(c.shift[1]-h*.5)/c.scale
    center=data.xpos[head]+hr@robot((cx*c.R[0]+cy*c.R[1])[None])[0]
    outward=hr@axes@c.R[2];up=hr@axes@c.R[1]
    cam=mujoco.MjvCamera();cam.lookat[:]=center;cam.distance=.61;cam.azimuth=180
    opt=mujoco.MjvOption();opt.geomgroup[3]=0
    model.vis.global_.offwidth=max(model.vis.global_.offwidth,size);model.vis.global_.offheight=max(model.vis.global_.offheight,size)
    with mujoco.Renderer(model,width=size,height=size) as renderer:
        renderer.update_scene(data,camera=cam,scene_option=opt)
        for gl in renderer.scene.camera:
            gl.orthographic=True
            gl.pos[:]=center+1.4*outward;gl.forward[:]=-outward;gl.up[:]=up
            gl.frustum_top=h/(2*c.scale);gl.frustum_bottom=-gl.frustum_top
            gl.frustum_center=0;gl.frustum_near=.02;gl.frustum_far=6.0
        return renderer.render().copy()

def main():
    args=argparse.ArgumentParser(description=__doc__);args.add_argument("--prepare",action="store_true")
    if args.parse_args().prepare:return prepare()
    from character.stylized.clay_fit import View,wfit,fit_cameras
    from skimage.metrics import structural_similarity
    rgb=cv2.cvtColor(cv2.imread(str(GUIDES/"clay-withheld.png")),cv2.COLOR_BGR2RGB)
    p=np.load(CANDIDATE/"evaluation-camera.npz")["points"];v,_,lm,_,views,_=fit_cameras()
    c=View("independent",rgb,np.zeros(rgb.shape[:2],"u1"),p,28)
    error=wfit(c,lm,v,None)
    size=560;target=cv2.resize(rgb,(size,size),interpolation=cv2.INTER_AREA)
    onscreen=p[:,:2]*size/rgb.shape[1];mask=np.zeros((size,size),"u1")
    cv2.fillConvexPoly(mask,cv2.convexHull(onscreen.astype("i4")),1)
    mask=cv2.erode(mask,np.ones((9,9),"u1")).astype(bool)
    sheet=Image.new("RGB",(size*3,size+62),color=(20,28,29));fonts=Path("C:/Windows/Fonts")
    font=ImageFont.truetype(str(fonts/"segoeui.ttf"),22) if fonts.exists() else ImageFont.load_default()
    draw=ImageDraw.Draw(sheet);metrics=dict(camera_landmark_rmse=error,source="clay-withheld.png",source_camera=c.R.tolist(),scale=c.scale)
    for i,(kind,label) in enumerate((("target","Independent clay portrait"),("baseline","Earlier 3D sculpt"),("reconstructed","Image-reconstructed 3D character"))):
        im=target if i==0 else render(c,kind,size)
        sheet.paste(Image.fromarray(im),(i*size,0));draw.text((i*size+16,size+13),label,font=font,fill=(243,236,217))
        if i:
            _,q=structural_similarity(target,im,channel_axis=2,data_range=255,full=True)
            metrics[kind]=dict(mean_face_ssim=float(q[mask].mean()),mean_face_rgb_error=float(np.abs(target[mask].astype("f4")-im[mask].astype("f4")).mean()))
            Image.fromarray(im).save(CANDIDATE/(kind+"-heldout.png"))
    sheet.save(CANDIDATE/"heldout-comparison.jpg",quality=95)
    (CANDIDATE/"heldout-eval.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    print(metrics)
if __name__=="__main__":main()

