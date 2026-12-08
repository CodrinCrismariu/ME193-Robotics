"""Isolate the original subject Gaussians with the aligned surface from the nine Atlas depths."""
import argparse
import gzip
import json
import os
from pathlib import Path
import struct

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
import trimesh


def guided_selection(points, rgba, archive, depth_margin, color_error):
    """Look for photographic support at visible depths in the nine input drawings."""
    import cv2
    from character.external_likeness.atlas_rgbd import read_views
    from da3_head.fuse import project

    views, _, _ = read_views(archive)
    supported = np.zeros(len(points), bool)
    outside = np.zeros(len(points), "u1")
    for view in views:
        xy, z = project(points, view["e"], view["k"])
        x, y = np.rint(xy).astype("i4").T
        h, w = view["mask"].shape
        valid = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x = x.clip(0,w-1)
        y = y.clip(0,h-1)
        margin = view["margin"][y,x]
        outside += valid & (margin < -6.)
        good = valid & (margin > 1.) & (view["conf"][y,x] >= .45) & (np.abs(z-view["depth"][y,x]) <= depth_margin)
        if not good.any():
            continue
        # Use a local envelope to tolerate small outline, expression, and lighting differences.
        rgb = view["rgb"]
        window = np.ones((13,13), "u1")
        low = cv2.erode(rgb, window)[y[good],x[good]].astype("f4")
        high = cv2.dilate(rgb, window)[y[good],x[good]].astype("f4")
        sample = rgba[good]
        residual = np.maximum(np.maximum(low-sample, sample-high), 0)
        supported[good] |= np.sqrt((residual*residual).mean(axis=1)) <= color_error
    return supported & (outside <= 2)


def packed_subset(source, target, keep):
    """Subset packed v2 streams in their existing order without dequantizing any attributes."""
    with gzip.open(source, "rb") as stream:
        raw = stream.read()
    header = struct.Struct("<4sIIBBBB")
    magic, version, count, degree, bits, flags, reserved = header.unpack_from(raw)
    if magic != b"NGSP" or version != 2 or count != len(keep) or flags & 2 or degree > 3:
        raise ValueError("Expected the original extension-free Atlas version-2 SPZ and matching decoded PLY.")
    channels = (9, 1, 3, 3, 3, 3*((degree+1)**2-1))
    if len(raw) != header.size + count*sum(channels):
        raise ValueError("Packed Gaussian fields have an unexpected size.")
    offset = header.size
    with gzip.GzipFile(filename=str(target), mode="wb", compresslevel=4, mtime=0) as stream:
        stream.write(header.pack(magic, version, int(keep.sum()), degree, bits, flags, reserved))
        for stride in channels:
            if stride:
                block = np.frombuffer(raw, "u1", count=count*stride, offset=offset).reshape(count, stride)
                stream.write(block[keep].tobytes())
                offset += stride*count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spz", type=Path)
    parser.add_argument("ply", type=Path, help="Official Niantic conversion of the same SPZ to RDF PLY.")
    parser.add_argument("fused", type=Path, help="Directory containing fusion.json and atlas-depth-head.glb.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--surface-margin", type=float, default=.075, help="Distance from a depth vertex in display head units.")
    parser.add_argument("--max-axis", type=float, default=.020, help="Largest Gaussian sigma allowed in display head units.")
    parser.add_argument("--posed", type=Path, help="Keep only Gaussians supported by a source depth and its visible colors.")
    parser.add_argument("--depth-margin", type=float, default=.050, help="Maximum axial error at an observed depth in display units.")
    parser.add_argument("--color-error", type=float, default=27, help="Allowed RMS color distance outside the local source envelope in sRGB counts.")
    args = parser.parse_args()
    if args.surface_margin <= 0 or args.max_axis <= 0:
        parser.error("Surface margin and maximum axis must be positive.")
    surface = trimesh.load(args.fused / "atlas-depth-head.glb", force="mesh", process=False)
    registration = json.loads((args.fused / "fusion.json").read_text())["registration"]
    verts = PlyData.read(str(args.ply))["vertex"].data
    rdf = np.stack([verts[name] for name in "xyz"], axis=1)
    rotation = np.asarray(registration["first_camera_to_world_rotation"], dtype="f4")
    origin = np.asarray(registration["world_origin"], dtype="f4")
    units = registration["viewfinder_units_per_display_unit"]
    local = ((rdf * np.array([1,-1,-1], dtype="f4") - origin) @ rotation) / units
    margin = args.surface_margin
    box = ((local > surface.bounds[0]-margin) & (local < surface.bounds[1]+margin)).all(axis=1)
    for component in range(3):
        box &= verts[f"scale_{component}"] <= np.log(args.max_axis*units)
    idx = np.flatnonzero(box)
    distance = cKDTree(surface.vertices).query(local[idx], k=1, distance_upper_bound=margin, workers=2)[0]
    keep = np.zeros(len(verts), bool)
    keep[idx[np.isfinite(distance)]] = True
    if args.posed:
        idx = np.flatnonzero(keep)
        rgba = (0.5 + .28209479177387814*np.stack([verts[f"f_dc_{i}"][idx] for i in range(3)],axis=1))*255
        keep[idx] = guided_selection(local[idx], rgba, args.posed, args.depth_margin, args.color_error)
    if not keep.any():
        raise ValueError("No Gaussians overlapped the calibrated surface.")
    args.output.mkdir(parents=True, exist_ok=True)
    packed_subset(args.spz, args.output / "atlas-head.spz", keep)
    PlyData([PlyElement.describe(verts[keep], "vertex")], text=False, byte_order="<").write(str(args.output / "atlas-head.ply"))
    info = dict(original_gaussians=len(verts), kept_gaussians=int(keep.sum()),
                surface_margin=margin, max_axis=args.max_axis, source=args.spz.name,
                method="Spatial selection near the locally fused nine Atlas depths. Retained quantized positions, opacity, size, orientation and color bytes are exact in the cropped SPZ.")
    if args.posed:
        info.update(source_depth_distance=args.depth_margin, source_color_rms_tolerance=args.color_error,
                    max_disagreeing_silhouettes=2)
    (args.output / "crop.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
