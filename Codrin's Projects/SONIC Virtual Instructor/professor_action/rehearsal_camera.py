"""Render measured G1 poses off the SONIC controller's Python and OpenGL threads."""
from io import BytesIO
import sys

import mujoco
import numpy as np
from PIL import Image

from head_display.record_simulation import studio_lighting
from motion.sonic import ASSETS


def main():
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    studio_lighting(model)
    model.vis.global_.offwidth = max(660, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(570, model.vis.global_.offheight)
    view = mujoco.MjvOption()
    view.sitegroup[:] = 0
    eye = mujoco.MjvCamera()
    eye.azimuth, eye.elevation, eye.distance = 180, -4, 2.25  # straight in front (the G1 faces +x)
    data = mujoco.MjData(model)
    with mujoco.Renderer(model, width=660, height=570) as renderer:
        while len(pose := sys.stdin.buffer.read(8 * model.nq)) == 8 * model.nq:
            data.qpos[:] = np.frombuffer(pose, dtype="<f8")
            mujoco.mj_forward(model, data)
            eye.lookat[:] = [data.qpos[0], data.qpos[1], .71]
            renderer.update_scene(data, camera=eye, scene_option=view)
            frame = BytesIO()
            Image.fromarray(renderer.render()).save(frame, "JPEG", quality=83)
            jpeg = frame.getvalue()
            sys.stdout.buffer.write(len(jpeg).to_bytes(4, "little"))
            sys.stdout.buffer.write(jpeg)
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
