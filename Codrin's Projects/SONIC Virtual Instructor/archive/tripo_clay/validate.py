"""Check that both GLBs retain the published inference geometry, outward faces and the same UV corners."""
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import trimesh


def main():
    folder = Path(__file__).resolve().parents[1] / "assets/likeness/private/triposr/front"
    raw_ply = trimesh.load_mesh(folder / "learned-native.ply", process=False)
    raw_glb = trimesh.load_mesh(folder / "learned-head.glb", process=False)
    colored_glb = trimesh.load_mesh(folder / "source-colored-head.glb", process=False)
    indexed = np.load(folder / "source-color-per-vertex.npz")
    seams = np.load(folder / "source-color-uv.npz")
    expected = raw_ply.vertices[:, [1, 2, 0]]
    assert np.array_equal(raw_ply.faces, indexed["faces"])
    assert np.array_equal(expected, indexed["vertices_gltf"]) and np.array_equal(expected, raw_glb.vertices)
    assert np.array_equal(raw_ply.faces, raw_glb.faces)
    assert np.array_equal(raw_glb.visual.vertex_colors, raw_ply.visual.vertex_colors)
    assert np.array_equal(expected[seams["original_vertex"]], colored_glb.vertices)
    assert np.array_equal(seams["faces"], raw_glb.faces)
    assert np.array_equal(seams["original_vertex"][colored_glb.faces], raw_glb.faces)
    assert np.allclose(colored_glb.visual.uv[colored_glb.faces], seams["face_uv"], atol=2e-7, rtol=0)
    assert raw_glb.is_watertight and raw_glb.is_winding_consistent
    assert raw_glb.volume > 0 and abs(colored_glb.volume - raw_glb.volume) < 1e-7
    geometric_delta = float(np.abs(colored_glb.vertices[colored_glb.faces] - expected[raw_glb.faces]).max())
    assert geometric_delta == 0.0
    assert len(indexed["mp_landmarks_native"]) == 468
    assert not np.any((indexed["left_eye"] > 0.5) & (indexed["right_eye"] > 0.5))
    clips = {}
    for name in ("learned-turntable.mp4", "source-colored-turntable.mp4"):
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(folder / name))
        assert frames == 144 and abs(seconds - 6.0) < 0.05
        clips[name] = {"frames": frames, "seconds": seconds}
    report = {
        "learned_vertices": len(raw_glb.vertices),
        "uv_seam_vertices": len(colored_glb.vertices),
        "triangles": len(raw_glb.faces),
        "signed_volume": float(raw_glb.volume),
        "watertight_after_shared_vertex_weld": bool(raw_glb.is_watertight),
        "winding_consistent": bool(raw_glb.is_winding_consistent),
        "max_triangle_position_delta": geometric_delta,
        "max_triangle_uv_delta": float(np.max(np.abs(colored_glb.visual.uv[colored_glb.faces] - seams["face_uv"]))),
        "turntables": clips,
    }
    (folder / "portable-validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

