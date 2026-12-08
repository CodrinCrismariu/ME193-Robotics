"""Add smooth vertex normals and a matte material to a display copy of the original learned GLB."""
import hashlib
import io
import json
from pathlib import Path
import struct

import numpy as np
import trimesh

from tripo_clay.orientation import atomic_write


FOLDER = Path(__file__).resolve().parents[1] / "assets/likeness/private/triposr/front"
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942


def read_glb(blob):
    magic, version, glb_length = struct.unpack_from("<4sII", blob)
    if (magic, version, glb_length) != (b"glTF", 2, len(blob)):
        raise ValueError("Expected a complete glTF 2.0 binary")
    json_length, json_type = struct.unpack_from("<II", blob, 12)
    binary_header = 20 + json_length
    binary_length, binary_type = struct.unpack_from("<II", blob, binary_header)
    if json_type != JSON_CHUNK or binary_type != BIN_CHUNK:
        raise ValueError("Expected a scene chunk and a single binary buffer")
    scene = json.loads(blob[20:binary_header])
    binary = blob[binary_header + 8:]
    if len(binary) != binary_length or len(scene["buffers"]) != 1:
        raise ValueError("Invalid buffer length or unsupported external buffer")
    return scene, binary


def write_glb(scene, binary):
    scene_txt = json.dumps(scene, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    scene_txt += b" " * (-len(scene_txt) % 4)
    bin_data = binary + b"\x00" * (-len(binary) % 4)
    length = 12 + 8 + len(scene_txt) + 8 + len(bin_data)
    return b"".join((struct.pack("<4sII", b"glTF", 2, length),
                     struct.pack("<II", len(scene_txt), JSON_CHUNK), scene_txt,
                     struct.pack("<II", len(bin_data), BIN_CHUNK), bin_data))


def mesh_from_bytes(blob):
    return trimesh.load_mesh(io.BytesIO(blob), file_type="glb", process=False)


def main():
    raw_path = FOLDER / "learned-head.glb"
    result_path = FOLDER / "learned-smooth-head.glb"
    raw = raw_path.read_bytes()
    spec, stored = read_glb(raw)
    mesh = mesh_from_bytes(raw)
    if not (mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0):
        raise ValueError("Normalize the canonical triangle winding first")

    # Trimesh computes the angle-weighted sum of neighboring outward face normals.
    # Computing on the original indexed mesh shares one shading normal across each vertex's faces.
    normals = np.ascontiguousarray(mesh.vertex_normals, dtype="<f4")
    if np.max(np.abs(np.linalg.norm(normals, axis=1) - 1.0)) > 1e-5:
        raise ValueError("The reconstructed surface has invalid vertex normals")
    projected = np.einsum("ij,ij->i", mesh.face_normals, normals[mesh.faces].mean(axis=1))
    live = mesh.area_faces > 1e-10
    alignment = float(np.average(projected[live], weights=mesh.area_faces[live]))
    if alignment < 0.90:
        raise ValueError("The new normals disagree with the canonical outward winding")

    primitive = spec["meshes"][0]["primitives"][0]
    attributes = primitive["attributes"]
    if "COLOR_0" not in attributes or "NORMAL" in attributes:
        raise ValueError("The input must be the original vertex-colored TripoSR export")
    offset = len(stored)
    payload = normals.tobytes()
    view_id = len(spec["bufferViews"])
    spec["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": len(payload), "target": 34962})
    attributes["NORMAL"] = len(spec["accessors"])
    spec["accessors"].append({"bufferView": view_id, "componentType": 5126, "count": len(normals), "type": "VEC3"})
    spec["buffers"][0]["byteLength"] = offset + len(payload)

    materials = spec.setdefault("materials", [])
    primitive["material"] = len(materials)
    materials.append({"name": "Matte clay with TripoSR vertex colors", "doubleSided": False,
                      "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1],
                                               "metallicFactor": 0.0, "roughnessFactor": 0.95}})
    result = write_glb(spec, stored + payload)
    scene_after, buffer_after = read_glb(result)
    round_trip = mesh_from_bytes(result)
    src_scene, src_buffer = read_glb(raw_path.read_bytes())
    attrs_before = src_scene["meshes"][0]["primitives"][0]["attributes"]
    attrs_after = scene_after["meshes"][0]["primitives"][0]["attributes"]
    assert raw_path.read_bytes() == raw
    assert buffer_after[:len(src_buffer)] == src_buffer
    assert all(attrs_after[name] == ref for name, ref in attrs_before.items())
    assert np.array_equal(mesh.vertices, round_trip.vertices)
    assert np.array_equal(mesh.faces, round_trip.faces)
    source_color = src_scene["accessors"][attrs_before["COLOR_0"]]
    color_accessor = scene_after["accessors"][attrs_after["COLOR_0"]]
    assert color_accessor == source_color
    view = src_scene["bufferViews"][source_color["bufferView"]]
    color_offset = view.get("byteOffset", 0) + source_color.get("byteOffset", 0)
    decoded_color = np.frombuffer(buffer_after, dtype="u1", offset=color_offset, count=4 * len(normals)).reshape(-1, 4)
    assert np.array_equal(mesh.visual.vertex_colors, decoded_color)
    assert np.array_equal(normals, np.frombuffer(buffer_after, dtype="<f4", offset=offset).reshape(-1, 3))

    report = {"raw_sha256": hashlib.sha256(raw).hexdigest(),
              "display_sha256": hashlib.sha256(result).hexdigest(),
              "byte_identical_original_buffer_length": len(src_buffer),
              "vertices_and_vertex_colors": len(mesh.vertices), "triangles": len(mesh.faces),
              "outward_signed_volume": float(mesh.volume),
              "normal_count": len(normals), "area_weighted_normal_face_cosine": alignment,
              "maximum_unit_normal_error": float(np.max(np.abs(np.linalg.norm(normals, axis=1) - 1))),
              "metallic_factor": 0.0, "roughness_factor": 0.95}
    atomic_write(result_path, result)
    (FOLDER / "learned-smooth-validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(result_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

