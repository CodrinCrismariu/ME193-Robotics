"""Run in Blender on the neutral professor. Sample native facial deformation once."""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from character.human_base.portable_capture import array, coords, topology
from character.human_base.vincent_lips import VincentLips


def geometry(obj, graph, with_topology=False):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    try:
        positions = coords(mesh, evaluated.matrix_world)
        if with_topology:
            return positions, topology(mesh, evaluated.matrix_world)
        normals = array(mesh.corner_normals, "vector", 3, "f4")
        normals = normals @ np.linalg.inv(np.asarray(evaluated.matrix_world)[:3, :3])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        return positions, normals.astype("f4")
    finally:
        evaluated.to_mesh_clear()


def main():
    out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / "runs/phrasing-review/human-base/portable/neutral-cache"
    manifest = json.loads((source / "capture.json").read_text())
    names = ("head", "hair", "eyeball_L", "eyeball_R")
    objects = {name: bpy.data.objects["GEO-vincent_" + name] for name in names}
    rig = bpy.data.objects["RIG-Vincent"]
    native = VincentLips(rig)
    native.restore()
    for obj in objects.values():
        if obj.animation_data:
            for driver in obj.animation_data.drivers:
                if "modifiers[" in driver.data_path and driver.data_path.endswith(".levels"):
                    driver.mute = True
        for modifier in obj.modifiers:
            if modifier.show_render:
                modifier.show_viewport = True
            if modifier.type == "SUBSURF":
                modifier.levels = 1
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    for name, obj in objects.items():
        pos, topo = geometry(obj, graph, True)
        np.savez_compressed(out / (name + ".npz"), base=pos, **topo)
    head = objects["head"]
    rest, normals = geometry(head, graph)
    scales = np.array([.13, .006, .006, .006, .006, .006, .006, .006, .006])
    dp, dn = [], []
    for i, step in enumerate(scales):
        delta = np.zeros(9)
        delta[i] = step
        native.move(delta)
        bpy.context.view_layer.update()
        plus, upper = geometry(head, graph)
        native.move(-delta)
        if i:
            native.move(-delta)
            bpy.context.view_layer.update()
            minus, lower = geometry(head, graph)
            native.move(delta)
            dp.append((plus - minus) / 2)
            dn.append((upper - lower) / 2)
        else:
            dp.append(plus - rest)
            dn.append(upper - normals)
        bpy.context.view_layer.update()
    # Sample the donor rig's eyelid controls in the neutral face.
    for side in ("L", "R"):
        for lid, distance in (("up", -.029), ("low", .0055)):
            control = rig.pose.bones[f"eyelid_{lid}_ctrl_{side}"]
            control.location += control.bone.matrix_local.to_3x3().inverted() @ Vector((0, 0, distance))
    bpy.context.view_layer.update()
    closed, closed_normals = geometry(head, graph)
    # The exported portrait's upper and lower lids meet at this blend.
    dp.append(.72 * (closed - rest))
    dn.append(.72 * (closed_normals - normals))
    np.savez_compressed(out / "native.npz", dp=dp, dn=dn)
    np.savez(out / "calibration.npz", rest=native.rest, response=native.response,
             scales=scales, gap_per_chin=native.gap_per_chin, chin_limit=native.chin_limit)
    manifest["materials_folder"] = str(source / "maps")
    manifest["sources"] = {name: manifest["sources"][name] for name in names}
    (out / "capture.json").write_text(json.dumps(manifest), encoding="utf8")


if __name__ == "__main__":
    main()
