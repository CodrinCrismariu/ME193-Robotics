"""Map the original clay images onto the actual Atlas depth surface with its nine recovered cameras."""
import json
from pathlib import Path

import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from da3_head.fuse import project
from character.external_likeness.align import FEATURES, donor_landmarks, matrix_fit
from character.external_likeness.atlas_rgbd import read_views
from character.external_likeness.viewfinder_inputs import REGISTRATIONS, SIZE, VIEWS
from character.stylized.clay_fit import sample
from character.stylized.clay_surface import raster


def source_image(index):
    with np.load(REGISTRATIONS / (VIEWS[index][1] + ".npz"), allow_pickle=False) as record:
        rgb, mask, marks = record["rgb"], record["labels"] > 0, record["points"]
    left, top, right, bottom = Image.fromarray(mask).getbbox()
    bounds = np.array([right - left, bottom - top])
    ratio = min(.90 * SIZE[0] / bounds[0], .86 * SIZE[1] / bounds[1])
    extent = np.rint(bounds * ratio).astype(int)
    scale = extent / bounds
    shift = (np.array(SIZE) - extent) // 2 + (.5 - np.array([left, top])) * scale - .5
    nearest = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return rgb[tuple(nearest)], scale, shift, marks


def world_to_display(points, transform):
    origin = np.asarray(transform["world_origin"])
    rotation = np.asarray(transform["first_camera_to_world_rotation"])
    return (points - origin) @ rotation / transform["viewfinder_units_per_display_unit"]


def register(part, context, folder, world_coordinates=False):
    views, _, frame = read_views(context)
    view = views[0]
    display = world_to_display(part.xyz, frame) if world_coordinates else part.xyz
    xy, z = project(display, view["e"], view["k"])
    height, width = view["mask"].shape
    faces, weights, _ = raster(xy.astype("f4"), part.faces, -z.astype("f4"), width, height)
    _, scale, shift, native_marks = source_image(0)
    source_pixels = native_marks[:, :2] * scale + shift
    cols, rows = np.rint(source_pixels).astype(int).T
    cols = np.clip(cols, 0, width - 1)
    rows = np.clip(rows, 0, height - 1)
    hit = faces[rows, cols] >= 0
    indices = part.faces[faces[rows[hit], cols[hit]]]
    # Convert image-plane barycentrics to perspective-correct vertex weights.
    bary = weights[rows[hit], cols[hit]] / z[indices]
    bary /= bary.sum(1, keepdims=True)
    points = np.full((len(native_marks), 3), np.nan)
    points[hit] = np.einsum("ni,nij->nj", bary, part.xyz[indices])
    target = donor_landmarks()
    ids = [int(i) for i in FEATURES if i in target and hit[i]]
    matrix, errors, kept = matrix_fit(points[ids], np.array([target[i] for i in ids]))
    geometry = "Studio surface" if world_coordinates else "fused surface"
    metrics = dict(method=f"Illustrated frontal landmarks lifted onto the {geometry} with its World Labs perspective camera",
                   features=len(ids), retained=int(kept.sum()), median_error_mm=float(np.median(errors) * 1000),
                   p90_error_mm=float(np.quantile(errors, .9) * 1000), measured_landmarks=int(hit.sum()),
                   source_coordinates="Studio RUB world" if world_coordinates else "Frontal-camera display frame")
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "source-anchors.npz", xyz=points)
    (folder / "similarity.json").write_text(json.dumps(matrix.tolist(), indent=2), encoding="utf-8")
    (folder / "registration.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return matrix, metrics, points


def load_cameras(context, xyz, faces, world_coordinates=False):
    views, _, frame = read_views(context)
    if world_coordinates:
        xyz = world_to_display(xyz, frame)
    cameras = []
    for i, view in enumerate(views):
        original, scale, shift, landmarks = source_image(i)
        xy, z = project(xyz, view["e"], view["k"])
        height, width = view["mask"].shape
        _, _, minus_depth = raster(xy.astype("f4"), faces, -z.astype("f4"), width, height)
        regions = np.zeros((height, width), "f4")
        if i == 0:
            px = np.rint(landmarks[:, :2] * scale + shift).astype("i4")
            for boundary in ([33, 160, 158, 133, 153, 144], [263, 387, 385, 362, 380, 373],
                             [61, 37, 0, 267, 291, 321, 17, 84]):
                cv2.fillConvexPoly(regions, cv2.convexHull(px[list(boundary)]), 1.)
            regions = cv2.GaussianBlur(cv2.dilate(regions, np.ones((17, 17), np.uint8)), (0, 0), 6)
        e = view["e"]
        eye = -e[:, :3].T @ e[:, 3]
        cameras.append((view["name"], e, view["k"], eye, -minus_depth, view["margin"],
                        original, cv2.GaussianBlur(original, (0, 0), 2.0), scale, shift, regions))
    return xyz, cameras


def paint(points, normals, cameras):
    total = np.zeros((len(points), 3), "f4")
    weight = np.zeros(len(points), "f4")
    highest, detail = weight.copy(), total.copy()
    for i, (_, e, k, eye, depth, margin, original, blur, scale, shift, regions) in enumerate(cameras):
        xy, z = project(points, e, k)
        h, w = margin.shape
        visible = np.clip(1 - np.maximum(z - sample(depth, xy, cv2.INTER_NEAREST), 0) / .023, 0, 1)
        valid = visible * np.clip((sample(margin, xy) + 1) / 5, 0, 1)
        valid *= (xy[:, 0] >= 0) & (xy[:, 0] < w - 1) & (xy[:, 1] >= 0) & (xy[:, 1] < h - 1)
        direction = eye - points
        cosine = np.maximum(0, np.einsum("ni,ni->n", direction, normals) / np.maximum(1e-8, np.linalg.norm(direction, axis=1)))
        strength = valid * (.001 + cosine**5)
        if i == 0:
            # One measured frontal iris and lip texture survives the disagreement
            # between separately drawn turnaround panels.
            strength *= 2.6 + 75 * sample(regions, xy)
        uv = (xy - shift) / scale
        low = sample(blur, uv).astype("f4")
        high = sample(original, uv, cv2.INTER_CUBIC).astype("f4") - low
        total += strength[:, None] * low
        weight += strength
        dominant = strength > highest
        highest[dominant] = strength[dominant]
        detail[dominant] = high[dominant]
    color = total / np.maximum(weight[:, None], 1e-8) + detail
    return np.clip(color, 0, 255).astype("u1"), highest
