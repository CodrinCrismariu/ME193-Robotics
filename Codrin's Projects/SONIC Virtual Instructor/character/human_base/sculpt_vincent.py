"""Fit the original Vincent control meshes to the instructor's illustrated facial proportions."""
import bpy
import numpy as np


VERSION = "instructor_vincent_rest_sculpt_1"
HEADS = ("GEO-vincent_head", "PROXY-vincent_head", "PROXY-vincent_head.001")
HAIR = ("GEO-vincent_hair", "PROXY-vincent_hair")


def smoothstep(low, high, values):
    t = np.clip((values - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bell(points, center, spread):
    distance = (points - center) / spread
    return np.exp(-0.5 * np.einsum("ij,ij->i", distance, distance))


def weights(obj, prefixes):
    """The artist's anatomical weighting keeps thin touching features independent."""
    indexes = {g.index for g in obj.vertex_groups if g.name.startswith(prefixes)}
    return np.asarray([min(1.0, sum(g.weight for g in v.groups if g.group in indexes))
                       for v in obj.data.vertices], dtype=float)


def skin_and_brows(obj):
    keep = np.zeros(len(obj.data.vertices), bool)
    for poly in obj.data.polygons:
        material = obj.material_slots[poly.material_index].material
        if material and material.name in {"vincent_skin", "vincent_hair"}:
            keep[list(poly.vertices)] = True
    return keep


def face_offsets(obj, world):
    """The original model faces -Y with +Z up. Distances below are in metres."""
    x, y, z = world.T
    side = np.tanh(x / .010)
    mirrored = np.column_stack((np.abs(x), y, z))
    delta = np.zeros_like(world)
    # In the clay guide the tip is slimmer, higher and less bulbous in profile.
    bulb = bell(mirrored, (.005, -.182, 1.480), (.025, .025, .020))
    bridge = bell(mirrored, (0., -.160, 1.523), (.019, .017, .023))
    wing = bell(mirrored, (.025, -.156, 1.473), (.012, .017, .014))
    delta[:, 0] -= x * (.14 * bulb + .065 * bridge + .065 * wing)
    delta[:, 1] += .0090 * bulb - .0038 * bridge
    delta[:, 2] += .0063 * bulb - .0003 * wing

    # Lift the zygoma and take volume out directly below it while keeping the lips still.
    cheekbone = bell(mirrored, (.064, -.100, 1.503), (.018, .026, .016))
    cheek = bell(mirrored, (.070, -.091, 1.454), (.023, .037, .033))
    delta[:, 0] += side * (.0020 * cheekbone - .0050 * cheek)
    delta[:, 1] += -.0028 * cheekbone + .0027 * cheek
    delta[:, 2] += .0021 * cheekbone - .0014 * cheek

    # A shallow transition from alar wing to mouth corner separates the muzzle
    # from the outer cheek without cutting a painted line into the donor.
    fold_height = smoothstep(1.430, 1.452, z) * (1.0 - smoothstep(1.478, 1.493, z))
    fold_x = np.clip(.027 + (1.477-z)*.52, .024, .050)
    fold = np.exp(-.5*((np.abs(x)-fold_x)/.0055)**2)
    cheek_pad = np.exp(-.5*((np.abs(x)-fold_x-.010)/.009)**2)
    delta[:, 1] += fold_height * smoothstep(.108, .139, -y) * (.0023*fold - .0014*cheek_pad)

    # The reference has a shorter, broader menton than Vincent's pointed chin.
    chin = bell(mirrored, (0., -.115, 1.347), (.048, .040, .028))
    chin_front = bell(mirrored, (0., -.137, 1.360), (.034, .024, .020))
    delta[:, 0] += .12 * x * chin
    delta[:, 1] -= .0038 * chin_front
    delta[:, 2] += .0115 * chin

    # The original eyelid groups conform to the globes. Carry the lids slightly
    # forward as they close toward the equator so they continue to cover the eyeballs.
    upper = weights(obj, ("eyelid_up_",))
    lower = weights(obj, ("eyelid_low_",))
    center_lid = np.exp(-.5 * ((np.abs(x) - .041) / .022)**2)
    lateral = smoothstep(.033, .065, np.abs(x))
    delta[:, 2] += center_lid * (-.0071 * upper + .0015 * lower)
    delta[:, 2] -= .0015 * lateral * np.minimum(1., upper + lower)
    delta[:, 1] -= center_lid * (.0029 * upper + .0009 * lower)
    upper_fold = bell(mirrored,(.041,-.124,1.563),(.023,.027,.009))
    lower_pad = bell(mirrored,(.042,-.124,1.518),(.022,.022,.007))
    delta[:, 1] -= .0017 * upper_fold + .0014 * lower_pad
    brow = bell(mirrored, (.042, -.141, 1.586), (.034, .026, .012))
    delta[:, 2] -= .0094 * brow
    delta[:, 1] += .0013 * brow

    # Extend the lobe around the existing helix, preserving the artist's ear fold.
    ear = weights(obj, ("ear_L", "ear_R", "ear_up_", "ear_low_"))
    lobe = ear * (1.0 - smoothstep(1.478, 1.512, z))
    delta[:, 0] -= side * .0024 * ear * smoothstep(.069, .104, np.abs(x))
    delta[:, 1] -= .0020 * lobe
    delta[:, 2] -= .0040 * lobe
    return delta * skin_and_brows(obj)[:, None]


def hair_offsets(obj, world):
    """Compress the height and projection of the existing swept forelock around its roots."""
    x, y, z = world.T
    delta = np.zeros_like(world)
    crown = smoothstep(1.621, 1.723, z)
    free_end = smoothstep(.075, .214, -y) * smoothstep(1.589, 1.647, z)
    sweep = weights(obj, ("hair_mid_", "hair_side_"))
    free_end *= .60 + .40 * sweep
    delta[:, 1] += .031 * free_end
    delta[:, 2] -= .014 * crown + .0045 * free_end
    delta[:, 0] -= .005 * np.tanh(x/.055) * free_end
    return delta


def coordinates(vertices):
    raw = np.empty(len(vertices) * 3, "f4")
    vertices.foreach_get("co", raw)
    return raw.reshape(-1, 3)


def fit(obj, sculpt):
    mesh = obj.data
    if VERSION in mesh:
        return float(mesh[VERSION])
    keys = mesh.shape_keys
    neutral = coordinates(keys.reference_key.data if keys else mesh.vertices)
    matrix = np.asarray(obj.matrix_world, dtype=float)
    world = neutral @ matrix[:3, :3].T + matrix[:3, 3]
    delta = sculpt(obj, world)
    local = (delta @ np.linalg.inv(matrix[:3, :3]).T).astype("f4")
    # Add the same neutral displacement to every original corrective. This preserves
    # each expression relative to its parent key and preserves existing driver targets.
    if keys:
        for key in keys.key_blocks:
            edited = coordinates(key.data) + local
            key.data.foreach_set("co", np.ascontiguousarray(edited).ravel())
    mesh.vertices.foreach_set("co", np.ascontiguousarray(neutral + local).ravel())
    mesh.update()
    mesh[VERSION] = float(np.linalg.norm(delta, axis=1).max())
    return float(mesh[VERSION])


def apply():
    """Sculpt a loaded Vincent v1 scene in place. Return each object's maximum edit in metres."""
    objects = bpy.data.objects
    if "GEO-vincent_head" not in objects or "GEO-vincent_hair" not in objects or "RIG-Vincent" not in objects:
        raise ValueError("Open the native Blender Studio Vincent v1 scene before applying its sculpt")
    result = {name: fit(objects[name], face_offsets) for name in HEADS if name in objects}
    result.update({name: fit(objects[name], hair_offsets) for name in HAIR if name in objects})
    bpy.context.view_layer.update()
    return result
