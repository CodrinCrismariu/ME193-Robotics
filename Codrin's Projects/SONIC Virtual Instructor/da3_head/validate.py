"""Verify the exported DA3 geometry, colors, source views and actual number of movie frames."""
import argparse
import json
import struct

import imageio_ffmpeg
import numpy as np
import trimesh

from da3_head.fetch import OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=336)
    args = parser.parse_args()
    with np.load(OUT / f"inputs-{args.size}.npz") as data:
        views = data["names"].tolist()
        assert len(views) == len(set(views)) == 9 and all("withheld" not in name for name in views)
        assert data["masks"].all(axis=(1,2)).sum() == 0 and data["masks"].any(axis=(1,2)).all()
    checks = {}
    for name in ("da3-raw", "da3-aligned"):
        file = OUT / (name + ".glb")
        actual = file.read_bytes()
        size, kind = struct.unpack_from("<II", actual, 12)
        assert kind == 0x4E4F534A
        scene = json.loads(actual[20:20 + size])
        prim = scene["meshes"][0]["primitives"][0]
        assert {"NORMAL", "COLOR_0", "POSITION"} <= prim["attributes"].keys()
        pbr = scene["materials"][prim["material"]]["pbrMetallicRoughness"]
        assert pbr["metallicFactor"] == 0 and pbr["roughnessFactor"] > 0.8
        binary = trimesh.load_mesh(file, process=False)
        native = trimesh.load_mesh(OUT / (name + "-native.ply"), process=False)
        assert binary.is_winding_consistent and binary.is_watertight and binary.volume > 0
        assert np.array_equal(binary.faces, native.faces)
        delta = float(np.abs(binary.vertices - native.vertices).max())
        assert delta < 1e-7
        checks[name] = dict(vertices=len(binary.vertices), triangles=len(binary.faces),
                            watertight=True, outward_winding=True, xyz_difference_from_preview=delta)
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(OUT / "da3-fused-turntable.mp4"))
    assert frames == 144 and abs(seconds - 6) < .06
    checks["turntable"] = dict(frames=frames, seconds=seconds)
    checks["views"] = views
    (OUT / "validation.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(checks)


if __name__ == "__main__":
    main()

