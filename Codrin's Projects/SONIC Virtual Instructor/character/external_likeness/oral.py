"""Fit a closed mouth backing and the dental insert behind a measured external lip seam."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from character.external_likeness.articulate import UPPER, LOWER
from character.stylized.clay_views import CANDIDATE


def fit(folder):
    with np.load(folder / "source-anchors.npz", allow_pickle=False) as data:
        points = data["xyz"]
    transform = np.asarray(json.loads((folder / "similarity.json").read_text()))
    points = points @ transform[:3, :3].T + transform[:3, 3]
    middle = (points[UPPER] + points[LOWER]) * .5
    if not np.isfinite(middle).all():
        raise ValueError("The external registration needs complete inner-lip landmarks.")
    middle = middle[np.argsort(middle[:, 1])]
    center = np.mean(middle[[0, -1], 1])
    half = np.ptp(middle[:, 1]) / 2
    if not .010 < half < .045:
        raise ValueError("The measured external lip width is outside the registered head region.")

    def seam(y, axis):
        return np.interp(y, middle[:, 1], middle[:, axis])

    # The opaque closed backing spans the actual lower-lip excursion on the rig.
    # Its extent past the mouth corners stays behind the closed cheek surface.
    segments, rings = 72, 30
    a, h = np.meshgrid(np.linspace(-np.pi, np.pi, segments, endpoint=False),
                       np.linspace(-np.pi / 2 + .003, np.pi / 2 - .003, rings))
    y = center + (half + .008) * np.cos(h) * np.sin(a)
    lip = seam(y, 2)
    z = lip - .006 + .020 * np.sin(h)
    lower_setback = .90 * np.maximum(lip - z - .002, 0)
    corner_setback = .004 * np.clip((np.abs(y - center) / half - .65) / .40, 0, 1)
    x = seam(y, 0) - .015 + .006 * np.cos(h) * np.cos(a) - lower_setback - corner_setback
    xyz = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    ids = np.arange(segments * (rings - 1)).reshape(rings - 1, segments)
    side = np.roll(ids, -1, axis=1)
    faces = np.concatenate([np.stack((ids, side, ids + segments), -1).reshape(-1, 3),
                            np.stack((side, side + segments, ids + segments), -1).reshape(-1, 3)])
    caps = []
    for start, direction in ((0, -1), ((rings - 1) * segments, 1)):
        cap = np.array([[start, start + j, start + j + 1] for j in range(1, segments - 1)])
        caps.append(cap[:, ::direction])
    shell = trimesh.Trimesh(xyz, np.vstack([faces, *caps]), process=False)
    if shell.volume < 0:
        shell.invert()
    shell.export(folder / "recessed-oral.obj")

    # Reuse the existing modeled teeth. Fit the arch to this source's lip width,
    # recess it behind the actual upper lip, and expose only the incisal edges.
    teeth = trimesh.load(CANDIDATE / "teeth.obj", force="mesh", process=False)
    v = np.asarray(teeth.vertices).copy()
    mid_y = np.mean(teeth.bounds[:, 1])
    y = center + (v[:, 1] - mid_y) * (1.64 * half / np.ptp(v[:, 1]))
    x = seam(y, 0) - .0055 - (v[:, 0].max() - v[:, 0]) * .45
    z = seam(y, 2) - .0023 + (v[:, 2] - v[:, 2].min()) * .58
    teeth.vertices = np.column_stack((x, y, z))
    teeth.export(folder / "recessed-teeth.obj")

    path = folder / "external.json"
    info = json.loads(path.read_text())
    info["oral_insert"] = {"interior": "recessed-oral.obj", "teeth": "recessed-teeth.obj",
                           "source_lip_width_m": 2 * half,
                           "method": "Closed recess and fitted dental arch behind the measured source lip curve"}
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    fit(parser.parse_args().candidate)
