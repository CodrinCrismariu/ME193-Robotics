"""Render a close-up of the actual textured G1 head, including the jaw rig."""
import argparse
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from character.avatar import FITTED,mount_likeness,update_speech_mouth
from appearance_render import photographic_frame
from motion.sonic import ROOT

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--movie",action="store_true")
    ap.add_argument("--folder",type=Path,default=FITTED)
    ap.add_argument("--out",type=Path,default=ROOT/"runs/phrasing-review/likeness")
    args=ap.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    root=ET.fromstring("""<mujoco><compiler angle="radian"/><visual><global offwidth="800" offheight="800" fovy="26"/><quality shadowsize="2048"/><headlight ambient=".7 .7 .7" diffuse=".25 .25 .23" specular="0 0 0"/><map znear=".002"/></visual><asset><texture type="skybox" builtin="gradient" rgb1=".12 .17 .21" rgb2=".26 .3 .33" width="64" height="384"/></asset><worldbody><light pos="1 -.4 .9" dir="-1 .4 -.8" diffuse=".2 .2 .2" specular="0 0 0" castshadow="false"/><body name="instructor_head"><inertial pos="0 0 .1" mass=".3" diaginertia=".001 .001 .001"/></body></worldbody></mujoco>""")
    if "torso" in np.load(args.folder/"head-rig.npz"):
        from xml.etree.ElementTree import SubElement
        torso=SubElement(root.find("worldbody"),"body",name="torso_link",pos="-.007 0 -.289")
        SubElement(torso,"inertial",pos="0 0 0",mass="1",diaginertia=".01 .01 .01")
    mount_likeness(root,root.find(".//body"),folder=args.folder)
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    data=mujoco.MjData(model);cam=mujoco.MjvCamera()
    cam.lookat[:]=[0,0,.139];cam.elevation=-1;cam.distance=.655
    W,H=560,560
    poses=[-75,-42,0,38,75,145]
    with mujoco.Renderer(model,width=W,height=H) as render:
        def frame(angle,opening=0):
            cam.azimuth=180+angle
            update_speech_mouth(model,data,opening)
            mujoco.mj_forward(model,data);render.update_scene(data,camera=cam)
            return Image.fromarray(photographic_frame(render,model))
        tiles=Image.new("RGB",(W*3,H*2))
        for i,a in enumerate(poses):tiles.paste(frame(a),(i%3*W,i//3*H))
        tiles.thumbnail((1200,800));tiles.save(out/"turntable.jpg",quality=93)
        frame(0).save(out/"portrait.png")
        lips=Image.new("RGB",(800,400))
        for i,opened in enumerate([0,1]):lips.paste(frame(0,opened).resize((400,400)),(i*400,0))
        lips.save(out/"jaw.jpg",quality=94)
        if args.movie:
            writer=imageio_ffmpeg.write_frames(str(out/"head-turntable.mp4"),(W,H),fps=24,codec="libx264",quality=8,output_params=["-threads","2","-movflags","+faststart"])
            writer.send(None)
            try:
                # The full rotation exposes both measured and estimated surfaces.
                for angle in np.linspace(0,360,193,endpoint=False):
                    writer.send(np.asarray(frame(angle)).tobytes())
            finally:writer.close()
    print(out)

if __name__=="__main__":main()
