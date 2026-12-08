"""Compare the native Atlas vertex color and the fitted character texture in a reserved camera."""
import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
import trimesh

from render import font
from character.stylized.clay_fit import sample
from character.stylized.clay_surface import raster
from character.stylized.clay_views import CANDIDATE, GUIDES


def evaluate(candidate, source, output):
    camera = json.loads((source.parent / "heldout-camera.json").read_text())
    registration = json.loads((source / "fusion.json").read_text())["registration"]
    original = trimesh.load(source / "atlas-depth-display-colors.ply", process=False, force="mesh")
    with (candidate / "surface-00.skn").open("rb") as file:
        n, n_uv, n_tri, _ = struct.unpack("<4i", file.read(16))
        rig_points = np.frombuffer(file.read(n * 12), "<f4").reshape(-1, 3)
        uv = np.frombuffer(file.read(n_uv * 8), "<f4").reshape(-1, 2)
        faces = np.frombuffer(file.read(n_tri * 12), "<i4").reshape(-1, 3)
    rig_to_source = np.linalg.inv(np.array(json.loads((candidate / "similarity.json").read_text())))
    source_points = rig_points @ rig_to_source[:3, :3].T + rig_to_source[:3, 3]
    rotation = np.array(camera["rotation_rub_columns"])
    origin, first = np.array(registration["world_origin"]), np.array(registration["first_camera_to_world_rotation"])
    k = camera["intrinsics"]
    size = 560
    ratio = size / k["width"]
    target = np.array(Image.open(GUIDES / "clay-withheld.png").convert("RGB").resize((size, size), Image.Resampling.LANCZOS))
    pixels = np.load(CANDIDATE / "evaluation-camera.npz")["points"][:, :2] * ratio
    mask = np.zeros((size, size), "u1")
    cv2.fillConvexPoly(mask, cv2.convexHull(pixels.astype("i4")), 1)
    mask = cv2.erode(mask, np.ones((9, 9), "u1")).astype(bool)
    texture = np.array(Image.open(candidate / "surface-00.png").convert("RGB"))
    results, images = {}, [target]
    for name, points, triangles in (("Atlas vertex colors", original.vertices, np.asarray(original.faces, "i4")),
                                   ("Fitted UV material", source_points, faces)):
        world = points @ first.T * registration["viewfinder_units_per_display_unit"] + origin
        local = (world - np.array(camera["position_rub"])) @ rotation
        z = -local[:, 2]
        xy = (local[:, :2] / z[:, None] * [k["fx"], -k["fy"]] + [k["cx"], k["cy"]]) * ratio
        face, bary, _ = raster(xy.astype("f4"), triangles, -z.astype("f4"), size, size)
        visible = face >= 0
        corners = triangles[face[visible]]
        perspective = bary[visible] / z[corners]
        perspective /= perspective.sum(1, keepdims=True)
        if name == "Atlas vertex colors":
            color = np.einsum("ni,nij->nj", perspective, original.visual.vertex_colors[corners, :3])
        else:
            # MuJoCo stores v downward, matching the texture's line order.
            coords = np.einsum("ni,nij->nj", perspective, uv[corners])
            color = sample(texture, coords * [texture.shape[1] - 1, texture.shape[0] - 1])
        img = np.full_like(target, [31, 42, 44])
        img[visible] = np.clip(color, 0, 255).astype(np.uint8)
        images.append(img)
        _, local_score = structural_similarity(target, img, data_range=255, channel_axis=2, full=True)
        results[name] = dict(face_ssim=float(local_score[mask].mean()),
                             face_rgb_mae_8bit=float(abs(target.astype("f4")[mask] - img[mask]).mean()))
    board = Image.new("RGB", (size * 3, size + 37), (31, 42, 44))
    draw = ImageDraw.Draw(board)
    for i, (name, img) in enumerate(zip(("Reserved illustration", *results), images)):
        board.paste(Image.fromarray(img), (i * size, 0))
        draw.text((i * size + 10, size + 8), name, font=font(16), fill="white")
    output.mkdir(parents=True, exist_ok=True)
    board.save(output / "heldout-material.jpg", quality=94)
    (output / "heldout-material.json").write_text(json.dumps(dict(camera="Reserved perspective camera fitted to landmarks",
                  pixels=int(mask.sum()), scores=results), indent=2), encoding="utf-8")
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("source", type=Path, help="Original Atlas depth-fusion directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.candidate, args.source, args.output)
