"""Extract a diagnostic opacity isosurface from a Gaussian PLY decoded with Niantic SPZ."""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy import ndimage
from skimage.measure import marching_cubes
import trimesh

from world_splat_preview import scene


@njit
def accumulate(centers, precision, radii, alpha, rgb, shape):
    """Sample oriented 3-sigma ellipsoids on an isotropic voxel grid."""
    depth = np.zeros(shape, np.float32)
    pigment = np.zeros(shape + (3,), np.float32)
    for n in range(len(centers)):
        c, q = centers[n], precision[n]
        first = np.maximum(np.ceil(c - radii[n]).astype(np.int64), 0)
        last = np.minimum(np.floor(c + radii[n]).astype(np.int64), np.array(shape) - 1)
        for x in range(first[0], last[0] + 1):
            dx = x - c[0]
            for y in range(first[1], last[1] + 1):
                dy = y - c[1]
                cross = 2 * (q[0, 2] * dx + q[1, 2] * dy)
                partial = q[0, 0] * dx * dx + q[1, 1] * dy * dy + 2 * q[0, 1] * dx * dy
                for z in range(first[2], last[2] + 1):
                    dz = z - c[2]
                    energy = partial + dz * (cross + q[2, 2] * dz)
                    if energy > 9:
                        continue
                    opacity = min(.99999, alpha[n] * np.exp(-.5 * max(energy, 0.)))
                    amount = -np.log1p(-opacity)
                    depth[x, y, z] += amount
                    for channel in range(3):
                        pigment[x, y, z, channel] += amount * rgb[n, channel]
    return depth, pigment


def extract(ply, output, resolution, threshold, clip, front="-z", up="-y"):
    record = output.with_suffix(".json")
    if output.suffix.lower() != ".glb" or output.exists() or record.exists():
        raise ValueError("Supply a new .glb filename so the source and existing candidates are preserved.")
    if not 32 <= resolution <= 256 or not 0 < threshold < 1:
        raise ValueError("Choose a grid resolution from 32 through 256 and opacity threshold between 0 and 1.")
    xyz, rgb, alpha, covariance = scene(ply)
    if not len(xyz) or not all(np.isfinite(a).all() for a in (xyz, rgb, alpha, covariance)):
        raise ValueError("The input needs finite Gaussian positions, color, scales, quaternions and opacities.")
    if clip is None:
        low, high = np.percentile(xyz, [.1, 99.9], axis=0)
        pad = (high - low) * .05
        low, high = low - pad, high + pad
    else:
        low, high = np.asarray(clip).reshape(2, 3)
    if not np.isfinite([low, high]).all() or (high <= low).any():
        raise ValueError("The three upper crop coordinates must exceed their corresponding lower bounds.")
    spacing = max(high - low) / (resolution - 1)
    shape = tuple(int(n) for n in np.ceil((high - low) / spacing).astype(int) + 1)
    # A box filter's variance captures very thin, oriented splats at finite voxel resolution.
    cov = covariance.astype(np.float64) / spacing**2 + np.eye(3) / 12
    radii = 3 * np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    centers = (xyz - low) / spacing
    overlap = ((centers + radii >= 0) & (centers - radii < np.array(shape))).all(axis=1)
    if not overlap.any():
        raise ValueError("The crop contains no splats.")
    depth, pigment = accumulate(centers[overlap], np.linalg.inv(cov[overlap]), radii[overlap],
                                alpha[overlap], rgb[overlap], shape)
    opacity = -np.expm1(-depth)
    labels, count = ndimage.label(opacity >= threshold)
    if not count:
        raise ValueError(f"No surface at {threshold:g}. Maximum sampled opacity {opacity.max():.4g}.")
    sizes = np.bincount(labels.ravel())[1:]
    main = labels == (1 + sizes.argmax())
    # Keep the values around the main component for continuous subvoxel interpolation.
    field = np.where(ndimage.binary_dilation(main, iterations=1), opacity, 0)
    field[(labels != 0) & ~main] = 0
    vertices, faces, _, _ = marching_cubes(field, level=threshold, allow_degenerate=False)
    sample = vertices.T
    weights = ndimage.map_coordinates(depth, sample, order=1)
    colors = np.stack([ndimage.map_coordinates(pigment[..., i], sample, order=1) for i in range(3)], axis=1)
    colors = np.uint8(np.clip(colors / np.maximum(weights[:, None], 1e-8), 0, 1) * 255 + .5)
    # The default is RDF PLY to glTF. Some exporters use other anatomical axes.
    axes = {sign + axis: multiplier * vector for axis, vector in zip("xyz", np.eye(3))
            for sign, multiplier in (("+", 1), ("-", -1))}
    forward, vertical = axes[front], axes[up]
    if np.dot(forward, vertical):
        raise ValueError("Choose perpendicular front and up directions.")
    basis = np.stack((np.cross(vertical, forward), vertical, forward))
    positions = (vertices * spacing + low) @ basis.T
    mesh = trimesh.Trimesh(positions, faces, vertex_colors=colors, process=False)
    if mesh.volume < 0:
        mesh.invert()
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output)
    touches = [bool(main.take(i, axis=k).any()) for k in range(3) for i in (0, -1)]
    levels = sorted(set(np.clip([.75 * threshold, threshold, 1.25 * threshold], .001, .999).tolist()))
    metrics = dict(source=str(ply), representation="Experimental sampled Gaussian opacity isosurface",
                   ply_front=front, ply_up=up, gltf_basis_from_ply=basis.tolist(),
                   crop_rdf=[low.tolist(), high.tolist()], samples_per_axis=shape, voxel=spacing,
                   input_gaussians=len(xyz), overlapping_gaussians=int(overlap.sum()),
                   opacity_threshold=threshold, components=int(count),
                   largest_component_share=float(sizes.max() / sizes.sum()),
                   crop_contact_xmin_xmax_ymin_ymax_zmin_zmax=touches,
                   occupied_voxels_by_opacity={f"{level:.4g}": int((opacity >= level).sum()) for level in levels},
                   triangles=len(mesh.faces), watertight=bool(mesh.is_watertight),
                   color="Opacity-weighted DC only; full angular harmonics remain in the source splat.")
    record.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=.40)
    parser.add_argument("--bounds", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                        help="Optional min and max in decoded PLY coordinates, for isolating an object")
    axes = tuple(sign + axis for sign in ("+", "-") for axis in "xyz")
    parser.add_argument("--front", choices=axes, default="-z", help="Face-facing direction in the decoded PLY")
    parser.add_argument("--up", choices=axes, default="-y", help="Crown/up direction in the decoded PLY")
    args = parser.parse_args()
    extract(args.ply, args.output, args.resolution, args.threshold, args.bounds, args.front, args.up)
