"""Render the best measured window of each frozen novel-action trial in two fixed views."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw

from head_display.record_simulation import studio_lighting,font
from sonic import ASSETS


def render(root):
    results=json.loads((root/"results.json").read_text())["trials"]
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"));studio_lighting(model)
    model.vis.global_.offwidth=400;model.vis.global_.offheight=370
    data=mujoco.MjData(model)
    cameras=[]
    for az in (174,135):
        cam=mujoco.MjvCamera();cam.azimuth=az;cam.elevation=-8;cam.distance=2.35;cameras.append(cam)
    overlay=Image.new("RGB",(800,440),"#18242a")
    writer=imageio_ffmpeg.write_frames(str(root/"unseen-actions.mp4"),overlay.size,fps=25,codec="libx264",
        quality=7,macro_block_size=2,ffmpeg_log_level="error")
    writer.send(None)
    sheet=Image.new("RGB",(800,((len(results)+1)//2)*220),"#18242a")
    try:
        with mujoco.Renderer(model,width=400,height=370) as scene:
            for n,row in enumerate(results):
                with np.load(root/row.get("capture","board/"+row["label"])/"live.npz") as recording:
                    q=recording["world_poses"]
                center=row["closest_world_frame"]
                start=max(0,min(center-100,len(q)-201))
                heading=np.array(q[center,:2])
                for cam in cameras:cam.lookat[:]=[*heading,.78]
                for j in range(100):
                    i=min(len(q)-1,start+2*j)
                    data.qpos[:]=q[i];mujoco.mj_forward(model,data)
                    panel=overlay.copy()
                    for k,cam in enumerate(cameras):
                        scene.update_scene(data,camera=cam);panel.paste(Image.fromarray(scene.render()),(400*k,70))
                    d=ImageDraw.Draw(panel);d.text((16,8),row["prompt"],font=font(19),fill="white")
                    d.text((16,39),"Closest four-second window   |   Longest qualifying hold  %.2f s"%row["longest_hold_seconds"],
                           font=font(16),fill="#c0d7d8")
                    writer.send(np.asarray(panel))
                    if j==min(99,max(0,round((center-start)/2))):
                        sheet.paste(panel.resize((400,220),Image.Resampling.LANCZOS),((n%2)*400,(n//2)*220))
    finally:writer.close()
    sheet.save(root/"unseen-actions.jpg",quality=90)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);render(p.parse_args().root)

