"""Crop the nine original RGB guides and express their registered orbits as approximate pinhole cameras."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from threadpoolctl import threadpool_limits

from da3_head.fetch import OUT
from stylized.clay_fit import View, fit_cameras
from stylized.clay_views import CANDIDATE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=336)
    parser.add_argument("--refit", action="store_true", help="Re-estimate the original panel cameras using the earlier portrait registration")
    args = parser.parse_args()
    if args.size % 14:
        raise ValueError("DA3 requires a multiple of its 14-pixel patch size")
    size = args.size
    if args.refit:
        with threadpool_limits(2):
            _, _, _, _, views, fit_err = fit_cameras()
    else:
        saved = json.loads(Path(__file__).with_name("camera_calibration.json").read_text())["cameras"]
        views, fit_err = [], {}
        for name, entry in saved.items():
            panel = np.load(CANDIDATE / "views" / (name + ".npz"))
            views.append(View(name, panel["rgb"], panel["labels"], panel["points"], 0,
                              R=np.array(entry["rotation_rows_right_up_toward_camera"]),
                              scale=entry["panel_pixels_per_registered_unit"],
                              shift=np.array(entry["panel_center_translation_pixels"])))
            fit_err[name] = entry["fit_residual_original_pixels"]
    center = np.array([0.0, -0.005, -0.032])
    distance = 0.87
    scale = size / 0.34
    middle = (size - 1) / 2
    order = {"clay-reverse-0": 0, "clay-reverse-1": 1, "clay-reverse-2": 2,
             "clay-reverse-3": 3, "clay-right-3": 4, "clay-right-2": 5,
             "clay-right-1": 6, "clay-crown-0": 7, "clay-crown-1": 8}
    imgs, masks, extrinsics, intrinsics, transforms, names = [], [], [], [], [], []
    OUT.mkdir(exist_ok=True, parents=True)
    for camera in sorted(views, key=lambda c: order[c.name]):
        name = camera.name
        raw = camera.rgb
        h, w = raw.shape[:2]
        foreground = (camera.foreground & (np.indices((h, w))[0] < 0.724 * h)).astype("uint8")
        sheet_center = camera.project(center[None])[0]
        factor = scale / camera.scale
        affine = np.array([[factor, 0, middle - sheet_center[0] * factor],
                           [0, factor, middle - sheet_center[1] * factor]], dtype="f4")
        mask = cv2.warpAffine(foreground, affine, (size, size), flags=cv2.INTER_NEAREST).astype(bool)
        coverage = cv2.GaussianBlur(mask.astype("f4"), (0, 0), 0.55)[..., None]
        rgb = cv2.warpAffine(raw, affine, (size, size), flags=cv2.INTER_AREA)
        rgb = np.clip(rgb * coverage + np.array([40, 51, 52])[None, None] * (1 - coverage), 0, 255).astype("u1")
        position = center + camera.R[2] * distance
        w2c = np.eye(4)
        w2c[:3, :3] = camera.R * np.array([1, -1, -1])[:, None]
        w2c[:3, 3] = -w2c[:3, :3] @ position
        k = np.array([[scale * distance, 0, middle], [0, scale * distance, middle], [0, 0, 1]])
        imgs.append(rgb); masks.append(mask); intrinsics.append(k); extrinsics.append(w2c); names.append(name); transforms.append(affine)
    path = OUT / f"inputs-{size}.npz"
    np.savez_compressed(path, rgb=imgs, masks=masks, K=np.array(intrinsics, "f4"), E=np.array(extrinsics, "f4"),
                        names=names, target=center, pixel_from_sheet=transforms)
    plate = Image.new("RGB", (3*190, 3*208), (25, 38, 39))
    ink = ImageDraw.Draw(plate)
    for i, image in enumerate(imgs):
        x, y = i%3*190, i//3*208
        plate.paste(Image.fromarray(image).resize((190,190)), (x,y)); ink.text((x+6,y+190), names[i], fill=(236,233,220))
    plate.save(OUT / "nine-inputs.jpg", quality=92)
    (OUT / "input-registration.json").write_text(json.dumps({"type":"Approximate perspective cameras from the existing illustrated panel registration", "actual_capture":False,
        "center":center.tolist(), "assumed_camera_distance":distance,"names":names,"original_panel_camera_residual":fit_err,
        "geometry_source":"Only RGB, mask, and camera are used during depth inference and fusion"}, indent=2))
    print(path, len(imgs), imgs[0].shape, flush=True)


if __name__ == "__main__":
    main()

