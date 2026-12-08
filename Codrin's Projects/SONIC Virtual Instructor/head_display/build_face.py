"""Build a face-only GLB that can articulate arbitrary audio without reopening Blender."""
import argparse
import json
from pathlib import Path

import numpy as np

from character.human_base.portable import AXIS, Professor


class TabletFace(Professor):
    names = ["Jaw", "Upper lip", "Lower lip", "Width", "Protrusion",
             "Left aperture", "Right aperture", "Corners", "Chin", "Blink"]

    def segment(self, label, source, frame_data, face_ids, material):
        vertices, corners = super().segment(label, source, None, face_ids, material)
        if not label.startswith("head /"):
            return
        positions, normals = self.dp[:, vertices], self.dn[:, corners]
        if np.abs(positions).max() < 1e-7:
            return
        mesh = self.scene.doc["meshes"][-1]
        primitive = mesh["primitives"][0]
        acc = self.scene.accessor
        primitive["targets"] = [dict(POSITION=acc(p @ AXIS.T, "VEC3", target=34962, bounds=True),
                                     NORMAL=acc(n @ AXIS.T, "VEC3", target=34962))
                                for p, n in zip(positions, normals)]
        mesh["weights"] = [0.] * len(positions)
        mesh["extras"] = {"targetNames": self.names[:len(positions)]}

    def build(self):
        with np.load(self.cache / "native.npz") as native:
            self.dp, self.dn = native["dp"], native["dn"]
        super().build()
        print(self.target, self.target.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    TabletFace(args.capture, args.output, False).build()
