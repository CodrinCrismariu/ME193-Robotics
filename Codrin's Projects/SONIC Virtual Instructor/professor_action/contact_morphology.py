"""Measure generic body-relative support distances directly from the G1 meshes."""
import argparse
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np


def mesh_points(model, data, geom):
    mesh = model.geom_dataid[geom]
    offset, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    matrix = data.geom_xmat[geom].reshape(3,3)
    return model.mesh_vert[offset:offset + count] @ matrix.T + data.geom_xpos[geom]


def morphology(scene):
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    data.qpos[7:] = 0.
    mujoco.mj_forward(model, data)
    mesh_geoms = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
    def geom_id(name):
        return int(next(i for i in mesh_geoms if model.geom_dataid[i] == model.mesh(name).id))
    palm = mesh_points(model, data, geom_id("left_rubber_hand"))
    widths = np.sort(np.ptp(palm,axis=0))
    pad, half_width = float(widths[0]/2), float(widths[1]/2)
    surface = {}
    elements = {"head": ("mesh","head_link"), "torso": ("body","torso_link"), "pelvis": ("body","pelvis")}
    for side, kind in itertools.product(("left","right"), ("elbow","shoulder","knee","hip")):
        body = kind + ("_pitch" if kind in ("shoulder","hip") else "")
        elements[f"{side}_{kind}"] = ("body", f"{side}_{body}_link")
    for key,(kind,name) in elements.items():
        if kind == "mesh":
            geom = geom_id(name)
            origin, points = data.geom_xpos[geom], mesh_points(model,data,geom)
        else:
            body = model.body(name).id
            origin = data.xpos[body]
            points = np.concatenate([mesh_points(model,data,g) for g in mesh_geoms if model.geom_bodyid[g] == body])
        shifted = points-origin
        faces = []
        for axis in range(3):
            tangential = np.delete(shifted, axis, 1)
            lateral = np.linalg.norm(tangential,axis=1)
            cross = shifted[lateral <= max(half_width,float(np.quantile(lateral,.10))),axis]
            faces.append(np.maximum(0.,[-cross.min(),cross.max()]).round(5).tolist())
        surface[key] = faces
    return dict(surface_support_m=surface,palm_half_width_m=half_width,palm_half_thickness_m=pad,
                method="MuJoCo forward-kinematic neutral mesh sections through each landmark and measured palm thickness")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(morphology(args.scene), indent=2) + "\n", encoding="utf-8")
