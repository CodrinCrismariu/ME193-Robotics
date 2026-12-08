"""Compare original generator meshes under the same untextured orthographic cameras."""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from character.stylized.clay_surface import raster

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "assets/likeness/private"
ANGLES = (("Front", 0), ("Three-quarter", -45), ("Profile", -90), ("Rear", 180))
AXES = {sign + name: vector * multiplier for name, vector in zip("xyz", np.eye(3))
        for sign, multiplier in (("+", 1), ("-", -1))}
BACKGROUND = (32, 39, 42)
INK = (232, 234, 227)
TONE = np.array([207., 207., 207.])
FIT_FEATURES = [33, 133, 263, 362, 4, 98, 327, 61, 291, 13, 14, 152, 70, 300, 168]
CHECK_FEATURES = [159, 145, 386, 374, 1, 17, 105, 334, 6, 2]


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-10)


def axis_basis(front, up):
    forward, vertical = AXES[front], AXES[up]
    if abs(forward @ vertical) > .01:
        raise ValueError("Front and up must be perpendicular.")
    return np.stack((np.cross(vertical, forward), vertical, forward))


def camera(yaw, pitch=0):
    yaw, pitch = np.deg2rad([yaw, pitch])
    right = np.array([np.cos(yaw), 0., -np.sin(yaw)])
    outward = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
    return np.stack((right, np.cross(outward, right), outward))


def font(size):
    for path in ("C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


@dataclass
class Surface:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    metadata: dict

    @classmethod
    def load(cls, path):
        path = Path(path)
        mesh = trimesh.load_scene(path, process=False, skip_materials=True).to_mesh()
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        if not len(faces) or not np.isfinite(vertices).all():
            raise ValueError(f"No finite triangular surface in {path.name}.")
        a, b, c = vertices[faces].transpose(1, 0, 2)
        triangle_normals = np.cross(b - a, c - a)
        centered = a - vertices.mean(0)
        if np.einsum("ij,ij->", centered, triangle_normals) < 0:
            triangle_normals *= -1
        # Coordinate duplicates at UV seams share a shading normal. The original triangles are unchanged.
        _, ids = np.unique(vertices, axis=0, return_inverse=True)
        sums = np.zeros((int(ids.max()) + 1, 3), dtype=np.float64)
        for column in faces.T:
            np.add.at(sums, ids[column], triangle_normals)
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        metadata = {"file": path.name, "sha256": digest, "vertices": len(vertices), "triangles": len(faces)}
        return cls(vertices, faces, unit(sums)[ids].astype("f4"), metadata)

    def normalized(self, basis, for_head):
        vertices = self.vertices @ basis.T
        lo, hi = vertices.min(0), vertices.max(0)
        span = hi - lo
        size = span[0] if for_head else max(span)
        if size <= 0:
            raise ValueError("Collapsed mesh bounds.")
        center = (lo + hi) * .5
        if for_head:
            # Register at the crown using breadth. The generators trim the base of the neck differently.
            center[1] = hi[1] - .68 * size
        metadata = self.metadata | {"raw_to_canonical_rotation": basis.tolist(),
                                    "oriented_bounds": [lo.tolist(), hi.tolist()],
                                    "origin_in_oriented_coordinates": center.tolist(),
                                    "original_units_per_display_unit": float(size)}
        return Surface(((vertices - center) / size).astype("f4"), self.faces,
                       (self.normals @ basis.T).astype("f4"), metadata)


def render(surface, rotation, pixels_per_unit, center, shape):
    width, height = shape
    camera_coordinates = (surface.vertices @ rotation.T).astype("f4")
    xy = camera_coordinates[:, :2] * [pixels_per_unit, -pixels_per_unit] + center
    ids, weights, _ = raster(xy.astype("f4"), surface.faces, camera_coordinates[:, 2], width, height)
    mask = ids >= 0
    tri = surface.faces[ids[mask]]
    normals = np.einsum("ni,nij->nj", weights[mask], surface.normals[tri])
    normals = unit(normals) @ rotation.T
    # A two-sided neutral material also shows open surfaces at the base of the neck.
    normals[normals[:, 2] < 0] *= -1
    key = unit(np.array([-.48, .64, .60]))
    fill = unit(np.array([.76, .08, .64]))
    luminance = .25 + .62 * np.maximum(0, normals @ key) + .13 * np.maximum(0, normals @ fill)
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = BACKGROUND
    image[mask] = np.rint(luminance[:, None] * TONE).astype(np.uint8)
    return image, mask, ids, weights


def shared_framing(surfaces):
    projected = np.concatenate([surface.vertices @ camera(yaw, 3)[:2].T
                                for surface in surfaces for _, yaw in ANGLES])
    halfway = (projected.max(0) + projected.min(0)) / 2
    field_width = np.ptp(projected, axis=0).max() * 1.13
    return halfway, float(field_width)


def centered_render(surface, rotation, side, midpoint, field_width):
    zoom = side / field_width
    shift = np.array([side, side]) * .5 - midpoint * [zoom, -zoom]
    return render(surface, rotation, zoom, shift, (side, side))


def inspection(path, output, side=340):
    raw = Surface.load(path)
    axes = [("+z", "+y"), ("-z", "+y"), ("+x", "+y"),
            ("-x", "+y"), ("+y", "-z"), ("-y", "+z")]
    sheet = Image.new("RGB", (3 * side, 2 * (side + 38)), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for index, (front, up) in enumerate(axes):
        surface = raw.normalized(axis_basis(front, up), for_head=False)
        image = centered_render(surface, np.eye(3), side, np.zeros(2), 1.15)[0]
        x, y = index % 3 * side, index // 3 * (side + 38)
        sheet.paste(Image.fromarray(image), (x, y))
        draw.text((x + 12, y + side + 4), f"Camera {front.upper()}   Up {up.upper()}", font=font(18), fill=INK)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def face_pixels(image, detector):
    import mediapipe as mp
    found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))
    if not found.face_landmarks:
        raise ValueError("The landmark detector could not locate a face in the neutral geometry render.")
    height, width = image.shape[:2]
    return np.asarray([[p.x * width, p.y * height] for p in found.face_landmarks[0][:468]])


def reference_mask(reference, chin_y):
    red, green, blue = reference.astype("f4").transpose(2, 0, 1)
    flesh = (red > green * 1.025) & (red > blue * 1.06) & (red > 43)
    labels, count = ndimage.label(ndimage.binary_closing(flesh, iterations=2))
    if not count:
        raise ValueError("No foreground component in the held-out image.")
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    mask = ndimage.binary_fill_holes(labels == areas.argmax())
    return mask & (np.arange(len(mask))[:, None] <= chin_y)


def fit_silhouette(surface, reference, target, detector):
    side = 600
    front = centered_render(surface, camera(0), side, np.zeros(2), 2.25)
    landmarks = face_pixels(front[0], detector)
    ids, weights = front[2:]
    xy = np.rint(landmarks).astype(int).clip(0, side - 1)
    tri = ids[xy[:, 1], xy[:, 0]]
    visible = tri >= 0
    anchor = np.einsum("ni,nij->nj", weights[xy[:, 1], xy[:, 0]],
                       surface.vertices[surface.faces[np.maximum(tri, 0)]])
    fit_ids = [i for i in FIT_FEATURES if visible[i]]
    check_ids = [i for i in CHECK_FEATURES if visible[i]]
    if len(fit_ids) < 13 or len(check_ids) < 8 or not all(visible[[33, 263, 152]]):
        raise ValueError("Too few projected landmarks to register this generator's surface.")
    initial = camera(-25, 7)
    interocular = np.linalg.norm(target[33] - target[263])
    projected_eye = (anchor[33] - anchor[263]) @ initial[:2].T
    scale = interocular / np.linalg.norm(projected_eye)
    shift = target[fit_ids].mean(0) - (anchor[fit_ids] @ initial[:2].T).mean(0) * [scale, -scale]

    def parameters(values):
        return Rotation.from_rotvec(values[:3]).as_matrix() @ initial, np.exp(values[3]), values[4:]

    def residual(values, indices):
        rotation, zoom, center = parameters(values)
        return ((anchor[indices] @ rotation[:2].T) * [zoom, -zoom] + center - target[indices]).ravel()

    fit = least_squares(residual, np.r_[np.zeros(3), np.log(scale), shift], args=(fit_ids,),
                        loss="soft_l1", f_scale=3)
    rotation, zoom, center = parameters(fit.x)
    check_rms = np.sqrt(np.mean(residual(fit.x, check_ids).reshape(-1, 2) ** 2) * 2)
    relative_error = float(check_rms / interocular)
    yaw = float(np.rad2deg(np.arctan2(rotation[2, 0], rotation[2, 2])))
    pitch = float(np.rad2deg(np.arcsin(np.clip(rotation[2, 1], -1, 1))))
    if relative_error > .085 or abs(yaw + 25) > 15 or abs(pitch - 7) > 15:
        raise ValueError(f"Camera validation failed (error {relative_error:.1%} of eye span, yaw {yaw:.1f}, pitch {pitch:.1f}).")
    height, width = reference.shape[:2]
    small = min(1., 640 / max(width, height))
    output_shape = (round(width * small), round(height * small))
    img = np.asarray(Image.fromarray(reference).resize(output_shape, Image.Resampling.LANCZOS))
    guide = reference_mask(img, target[152, 1] * small)
    pred = render(surface, rotation, zoom * small, center * small, output_shape)[1]
    zone = np.arange(len(guide))[:, None] <= target[152, 1] * small
    pred &= zone
    iou = np.count_nonzero(pred & guide) / np.count_nonzero(pred | guide)
    overlay = (img * .65).astype("u1")
    visible_edge = np.arange(len(guide))[:, None] < target[152, 1] * small - 2
    for mask, color in [(guide, [110, 243, 153]), (pred, [255, 141, 98])]:
        edge = ndimage.binary_dilation(mask, iterations=1) ^ ndimage.binary_erosion(mask, iterations=1)
        overlay[edge & visible_edge] = color
    return overlay, {"upper_head_silhouette_iou": round(float(iou), 4),
                     "validation_error_pixels": round(float(check_rms), 2),
                     "validation_error_fraction_of_eye_span": round(relative_error, 4),
                     "fit_landmarks": len(fit_ids), "validation_landmarks": len(check_ids),
                     "camera_yaw_deg": round(yaw, 2), "camera_pitch_deg": round(pitch, 2)}


def compare(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    tripo = Surface.load(args.tripo).normalized(axis_basis("+z", "+y"), True)
    hunyuan = Surface.load(args.hunyuan).normalized(axis_basis(args.hunyuan_front, args.hunyuan_up), True)
    surfaces = {"TripoSR": tripo, "Hunyuan3D-2mv": hunyuan}
    if args.additional:
        for item in json.loads(args.additional.read_text(encoding="utf-8")):
            path = (args.additional.parent / item["mesh"]).resolve()
            if item["name"] in surfaces:
                raise ValueError(f"Duplicate generator name: {item['name']}")
            basis = axis_basis(item["front"], item["up"])
            surfaces[item["name"]] = Surface.load(path).normalized(basis, True)
    midpoint, field = shared_framing(surfaces.values())
    side = args.tile
    render_side = side * 2
    label_h = 37
    top = 44
    sheet = Image.new("RGB", (side * 4, top + len(surfaces) * (side + label_h)), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for i, (name, _) in enumerate(ANGLES):
        draw.text((i * side + 12, 9), name, font=font(20), fill=INK)
    for row, (label, surface) in enumerate(surfaces.items()):
        y = top + row * (side + label_h)
        draw.text((12, y + 4), label, font=font(19), fill=INK)
        for col, (_, angle) in enumerate(ANGLES):
            img = centered_render(surface, camera(angle, 3), render_side, midpoint, field)[0]
            tile = Image.fromarray(img).resize((side, side), Image.Resampling.LANCZOS)
            sheet.paste(tile, (col * side, y + label_h))
    sheet.save(out / "matched-geometry.jpg", quality=95, subsampling=0)
    report = {"surface_files": {name: surface.metadata for name, surface in surfaces.items()},
              "camera_yaws_deg": [v for _, v in ANGLES], "pitch_deg": 3,
              "projection": "Orthographic. Same zoom and target for every camera and every subject.",
              "registration": "Uniform scale by maximum width, same crown height and centered depth bounds.",
              "material": "Neutral diffuse gray, area-weighted normals, camera-relative key and fill, all source materials ignored.",
              "common_camera_width": field, "common_image_center": midpoint.tolist()}
    if args.heldout:
        from character.external_likeness.align import detector
        image = np.asarray(Image.open(args.heldout).convert("RGB"))
        overlays = []
        results = {}
        with detector() as detect:
            reference = face_pixels(image, detect)
            for name, surface in surfaces.items():
                try:
                    overlay, metrics = fit_silhouette(surface, image, reference, detect)
                    results[name] = metrics
                    overlays.append((name, overlay))
                except ValueError as error:
                    results[name] = {"unavailable": str(error)}
        if overlays:
            tile = 360
            board = Image.new("RGB", (len(overlays) * tile, tile + 74), BACKGROUND)
            drawer = ImageDraw.Draw(board)
            for i, (name, img) in enumerate(overlays):
                picture = Image.fromarray(img)
                picture.thumbnail((tile, tile), Image.Resampling.LANCZOS)
                board.paste(picture, (tile * i + (tile - picture.width) // 2, 0))
                drawer.text((tile * i + 10, tile + 6), name, font=font(18), fill=INK)
            drawer.text((10, tile + 40), "Green  reference contour     Coral  mesh contour", font=font(15), fill=INK)
            board.save(out / "heldout-contours.jpg", quality=94)
        report["heldout"] = {"file": args.heldout.name, "measure": "Mask IoU above the reference chin with rigid camera and uniform scale fitted only to facial landmarks.", "results": results}
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    look = modes.add_parser("inspect", help="Render the six signed raw coordinate axes.")
    look.add_argument("mesh", type=Path)
    look.add_argument("--output", type=Path, required=True)
    compare_parser = modes.add_parser("compare", help="Compare the original GLBs after inspecting their axes.")
    compare_parser.add_argument("--tripo", type=Path, default=PRIVATE / "triposr/front/learned-head.glb")
    compare_parser.add_argument("--hunyuan", type=Path, default=PRIVATE / "world-study/clay-guides/hunyuan-shape.glb")
    compare_parser.add_argument("--hunyuan-front", required=True, choices=AXES)
    compare_parser.add_argument("--hunyuan-up", required=True, choices=AXES)
    compare_parser.add_argument("--heldout", type=Path)
    compare_parser.add_argument("--additional", type=Path,
        help="JSON list of additional meshes with name, mesh path relative to the JSON, front axis and up axis")
    compare_parser.add_argument("--output", type=Path, default=ROOT / "runs/phrasing-review/geometry-generators")
    compare_parser.add_argument("--tile", type=int, default=350)
    args = parser.parse_args()
    if args.mode == "inspect":
        inspection(args.mesh, args.output)
    else:
        compare(args)


if __name__ == "__main__":
    main()

