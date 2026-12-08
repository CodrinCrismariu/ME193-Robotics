"""Check the collar in the frontal, turned, raised and lowered head poses."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from PIL import Image
from character.avatar import display_model
from character.stylized.character import ASSET_DIR,speech

def main():
    model=display_model(True,style="animated",studio=True)
    data=mujoco.MjData(model)
    hid=model.body("instructor_head").id
    j=model.jnt_qposadr[model.joint("instructor_neck").id]
    ids=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SKIN,"throat_and_collar")
    if ids>=0:model.skin_group[ids]=5
    cam=mujoco.MjvCamera();cam.distance=.54;cam.elevation=-2;cam.azimuth=180
    opt=mujoco.MjvOption();opt.geomgroup[3]=0
    board=Image.new("RGB",(1200,480))
    with mujoco.Renderer(model,240,240) as renderer:
        for i,(yaw,pitch) in enumerate([(0,0),(-58,0),(58,0),(0,24),(0,-23)]):
            r=Rotation.from_euler("zy",[yaw,pitch],degrees=True).as_quat()
            data.qpos[j:j+4]=r[[3,0,1,2]]
            speech(model,data,.3);mujoco.mj_forward(model,data)
            cam.lookat[:]=data.xpos[hid]+np.array([.015,0,.086])
            for row,show in enumerate((True,False)):
                opt.skingroup[5]=show
                renderer.update_scene(data,camera=cam,scene_option=opt)
                board.paste(Image.fromarray(renderer.render()),(i*240,row*240))
    board.save(ASSET_DIR/"neck-check.png")
if __name__=="__main__":main()

