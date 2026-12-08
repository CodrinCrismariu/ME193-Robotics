"""Render a contact sheet (grid of frames) from saved G1 pose arrays, for eyeballing generated actions.

    python -m professor_action.contact_sheet runs/action-bench/x/point-00.npy ... --out sheet.jpg
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from head_display.record_simulation import studio_lighting
from motion.sonic import ASSETS


def frames(model, renderer, poses, count, azimuth):
    data = mujoco.MjData(model)
    view = mujoco.MjvOption()
    view.sitegroup[:] = 0
    eye = mujoco.MjvCamera()
    eye.azimuth, eye.elevation, eye.distance = azimuth, -4, 2.4
    out = []
    for i in np.linspace(0, len(poses) - 1, count).astype(int):
        data.qpos[:] = poses[i]
        mujoco.mj_forward(model, data)
        eye.lookat[:] = [data.qpos[0], data.qpos[1], .75]
        renderer.update_scene(data, camera=eye, scene_option=view)
        out.append(Image.fromarray(renderer.render()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--azimuth", type=float, default=150)
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    studio_lighting(model)
    w, h = 220, 240
    model.vis.global_.offwidth, model.vis.global_.offheight = max(w, model.vis.global_.offwidth), max(h, model.vis.global_.offheight)
    sheet = Image.new("RGB", (w * args.count, (h + 18) * len(args.poses)), "white")
    draw = ImageDraw.Draw(sheet)
    with mujoco.Renderer(model, width=w, height=h) as renderer:
        for row, path in enumerate(args.poses):
            poses = np.load(path).astype("f8")
            for col, image in enumerate(frames(model, renderer, poses, args.count, args.azimuth)):
                sheet.paste(image, (col * w, row * (h + 18) + 18))
            draw.text((4, row * (h + 18) + 2), path.stem, fill="black")
    sheet.save(args.out, quality=85)


if __name__ == "__main__":
    main()
