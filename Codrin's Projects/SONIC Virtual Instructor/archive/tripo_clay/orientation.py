"""Verify and upgrade the triangle winding of an existing set of locally generated TripoSR assets."""
import argparse
import io
import json
from pathlib import Path
import struct

import numpy as np
import trimesh


def outward_faces(vertices, triangles):
    """Use the signed volume of this closed shape, keeping its vertex order fixed."""
    signed_volume = float(trimesh.triangles.mass_properties(vertices[triangles]).volume)
    if signed_volume == 0:
        raise ValueError("The learned surface has no signed volume")
    if signed_volume < 0:
        return triangles[:, [0, 2, 1]].copy()
    return triangles


def atomic_write(path, contents):
    temp = path.with_suffix(path.suffix + ".orienting")
    temp.write_bytes(contents)
    temp.replace(path)


def save_npz(path, data):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **data)
    atomic_write(path, buffer.getvalue())


def read_npz(path):
    with np.load(path) as archive:
        return {name: archive[name] for name in archive.files}


def fix_gltf(path):
    """Edit only packed triangle indices; preserve the existing PBR atlas, UVs and valid outward normals."""
    blob = bytearray(path.read_bytes())
    json_length = struct.unpack_from("<I", blob, 12)[0]
    metadata = json.loads(blob[20:20 + json_length])
    bin_start = 20 + json_length + 8
    primitive = metadata["meshes"][0]["primitives"][0]

    def accessor(index):
        item = metadata["accessors"][index]
        view = metadata["bufferViews"][item["bufferView"]]
        components = {"VEC3": 3, "SCALAR": 1}[item["type"]]
        dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[item["componentType"]]
        if "byteStride" in view:
            raise ValueError("Unsupported interleaved buffer in this exporter")
        offset = bin_start + view.get("byteOffset", 0) + item.get("byteOffset", 0)
        return np.frombuffer(blob, dtype=dtype, offset=offset, count=components * item["count"]).reshape(-1, components)

    vertices = accessor(primitive["attributes"]["POSITION"])
    triangles = accessor(primitive["indices"]).reshape(-1, 3)
    triangles[:] = outward_faces(vertices, triangles)
    if "NORMAL" in primitive["attributes"]:
        normals = accessor(primitive["attributes"]["NORMAL"])
        if np.mean(np.sum(normals * (vertices - vertices.mean(axis=0)), axis=1)) < 0:
            normals *= -1
    atomic_write(path, blob)


def upgrade(folder):
    raw_ply = folder / "learned-native.ply"
    raw = trimesh.load_mesh(raw_ply, process=False)
    vertices = np.asarray(raw.vertices)
    faces = outward_faces(vertices, np.asarray(raw.faces))
    uv_in = folder / "surface-for-uv.npz"
    if uv_in.exists():
        old_order = read_npz(uv_in)["f"]
    else:
        old_order = raw.faces
    uv_path = folder / "learned-uv.npz"
    if uv_path.exists():
        data = read_npz(uv_path)
        prior = data.get("faces", old_order)
        if not np.array_equal(prior, faces):
            assert np.array_equal(prior[:, [0, 2, 1]], faces)
            data["uv"] = data["uv"][:, [0, 2, 1], :]
        data["faces"] = faces.astype("i4")
        save_npz(uv_path, data)
    save_npz(uv_in, {"v": vertices.astype("f4"), "f": faces.astype("i4")})
    for archive_name in ("source-color-per-vertex.npz", "source-color-uv.npz"):
        path = folder / archive_name
        if path.exists():
            data = read_npz(path)
            if not np.array_equal(data["faces"], faces):
                assert np.array_equal(data["faces"][:, [0, 2, 1]], faces)
                data["faces"] = faces.astype("i4")
                for key in ("face_uv", "seam_faces"):
                    if key in data:
                        data[key] = data[key][:, [0, 2, 1]]
                save_npz(path, data)
    for name in ("learned-native.ply", "source-colored-native.ply"):
        path = folder / name
        if path.exists():
            mesh = trimesh.load_mesh(path, process=False)
            if mesh.volume < 0:
                corrected = trimesh.Trimesh(vertices=mesh.vertices, faces=faces,
                                            vertex_colors=mesh.visual.vertex_colors, process=False)
                atomic_write(path, corrected.export(file_type="ply"))
    for name in ("learned-head.glb", "source-colored-head.glb"):
        path = folder / name
        if path.exists():
            fix_gltf(path)
    raw_2 = trimesh.load_mesh(raw_ply, process=False)
    assert np.array_equal(vertices, raw_2.vertices) and np.array_equal(faces, raw_2.faces)
    assert raw_2.is_watertight and raw_2.is_winding_consistent and raw_2.volume > 0
    print(f"{len(vertices):,} original vertices unchanged, signed volume {raw_2.volume:.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    upgrade(parser.parse_args().folder)

