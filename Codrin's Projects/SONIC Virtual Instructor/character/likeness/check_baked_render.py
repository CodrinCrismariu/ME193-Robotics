"""Check the single-pass photographic material against a head-ID reference on a real G1 pose."""
import sys
import json
from pathlib import Path
import cv2
import numpy as np
import mujoco
from PIL import Image
from image_evaluate import model_for
from appearance_render import photographic_frame,reference_frame
from fit import BASE
from character.avatar_rig import Rig
from character import avatar
from motion.sonic import ROOT

def segmentation(renderer):
    renderer.enable_segmentation_rendering()
    try:return renderer.render().copy()
    finally:renderer.disable_segmentation_rendering()

def main():
    path=ROOT/"runs/phrasing-review/retarget/normal-entry"
    seq=np.load(path/"trajectory.npz");poses=seq["qpos"]
    model=model_for(BASE/"private/image-candidate");data=mujoco.MjData(model)
    rig=Rig(avatar.display_model(False),model,poses,path/"voice.wav","",seq["avatar_detail"])
    idx=round(3.7*float(seq["fps"]));rig.apply(data,idx,poses[idx]);avatar.update_speech_mouth(model,data,.25)
    mujoco.mj_forward(model,data)
    head=model.skin("instructor_likeness").id;mouth=model.geom("avatar_mouth").id
    hid=model.body("instructor_head").id
    face=data.xpos[hid]+data.xmat[hid].reshape(3,3)@np.array([.035,0,.14])
    wrist=model.body("right_wrist_yaw_link").id
    desired=data.xpos[wrist]+data.xmat[wrist].reshape(3,3)@np.array([.07,0,0])
    direction=desired-face;direction/=np.linalg.norm(direction)
    cam=mujoco.MjvCamera();cam.distance=1.14;cam.lookat[:]=face
    cam.azimuth=np.rad2deg(np.arctan2(-direction[1],-direction[0]))
    cam.elevation=-np.rad2deg(np.arcsin(direction[2]));opt=mujoco.MjvOption();opt.geomgroup[3]=0
    def head_mask(seg):
        return ((seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_SKIN))&(seg[:,:,0]==head))|((seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))&(seg[:,:,0]==mouth))
    out=ROOT/"runs/phrasing-review/likeness/image";out.mkdir(exist_ok=True,parents=True)
    with mujoco.Renderer(model,height=512,width=512) as r:
        r.update_scene(data,camera=cam,scene_option=opt)
        plain=r.render().copy()
        emitted=photographic_frame(r,model,True).copy();ref=reference_frame(r,model,True)
        seg=segmentation(r);visible=head_mask(seg)
        names=set()
        for g in r.scene.geoms[:r.scene.ngeom]:
            if not((g.objtype==mujoco.mjtObj.mjOBJ_SKIN and g.objid==head) or (g.objtype==mujoco.mjtObj.mjOBJ_GEOM and g.objid==mouth)):
                g.type=mujoco.mjtGeom.mjGEOM_SPHERE
                g.size[:]=.00001;g.pos[:]=[80,80,80]
        isolated=head_mask(segmentation(r));blocked=isolated&~visible
        for q in np.unique(seg[blocked],axis=0):
            if q[0]<0 or q[1]<0:continue
            n=mujoco.mj_id2name(model,int(q[1]),int(q[0]))
            if n:names.add(n)
            if q[1]==int(mujoco.mjtObj.mjOBJ_GEOM):
                body=model.body(int(model.geom_bodyid[q[0]])).name
                if body:names.add(body)
        interior=cv2.erode(np.uint8(visible),np.ones((5,5),np.uint8))>0
        exterior=cv2.dilate(np.uint8(visible),np.ones((5,5),np.uint8))==0
        dif=np.abs(ref.astype(int)-emitted.astype(int))
        unchanged=np.abs(emitted.astype(int)-plain.astype(int))
        result=dict(visible_head_pixels=int(visible.sum()),occluded_head_pixels=int(blocked.sum()),
                    foreground_names=sorted(names),interior_mean_rgb_error=float(dif[interior].mean()),interior_p99_rgb_error=float(np.quantile(dif[interior],.99)),
                    exterior_mean_change=float(unchanged[exterior].mean()),occluder_interior_max_change=int(unchanged[cv2.erode(np.uint8(blocked),np.ones((3,3),np.uint8))>0].max()) if np.count_nonzero(blocked)>20 else None,occluder_max_change=int(unchanged[blocked].max()) if blocked.any() else None)
        diagnostic=emitted.copy()
        contour,_=cv2.findContours(np.uint8(blocked),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(diagnostic,contour,-1,(245,183,75),1)
        Image.fromarray(diagnostic).save(out/"hand-occlusion.png")
        (out/"hand-occlusion.json").write_text(json.dumps(result,indent=2));print(result)
        if not blocked.any() or not np.isfinite(result["interior_mean_rgb_error"]):raise ValueError("Occlusion check incomplete")
if __name__=="__main__":main()
