"""Fit Vincent's jaw and lip controls to measured, head-relative speech trajectories."""
import bpy
import numpy as np
from mathutils import Vector


class VincentLips:
    """Identify the native facial rig's local response once, then fit individual frames."""

    def __init__(self, rig):
        self.rig = rig
        self.bones = rig.pose.bones
        self.head = bpy.data.objects["GEO-vincent_head"]
        self.subdivision = [(mod, mod.show_viewport) for mod in self.head.modifiers if mod.type == 'SUBSURF']
        for mod, _ in self.subdivision:
            mod.show_viewport = False
        rest = np.array([self.head.matrix_world @ v.co for v in self.head.data.vertices])
        # Central inner vermilion, the two commissures, front chin and the half-width
        # inner lip pairs on the original Vincent cage. Mirroring uses the donor mesh.
        half = np.array([2834, 3217])
        mirror = rest[half].copy()
        mirror[:, 0] *= -1
        other = np.linalg.norm(rest[:, None] - mirror[None], axis=2).argmin(axis=0)
        # Use paired central incisal edges. These lie on the original upper and
        # mandibular tooth islands in the same skinned mesh as the face.
        self.vertices = [3657, 4042, 2849, 3641, 3812, *half, *other,
                         703, 1356, 700, 1359, 332, 331, 987, 374]
        self.drives = [
            [('lip_up_ctrl', (0, 0, 1))],
            [('lip_low_ctrl', (0, 0, 1))],
            [('mouth_corner_L', (1, 0, 0)), ('mouth_corner_R', (-1, 0, 0))],
            [('lip_up_ctrl', (0, -1, 0)), ('lip_low_ctrl', (0, -1, 0))],
            [('lip_up_ctrl_2_L', (0, 0, .5)), ('lip_low_ctrl_2_L', (0, 0, -.5))],
            [('lip_up_ctrl_2_R', (0, 0, .5)), ('lip_low_ctrl_2_R', (0, 0, -.5))],
            [('mouth_corner_L', (0, 0, 1)), ('mouth_corner_R', (0, 0, 1))],
            [('chin_ctrl', (0, 0, 1))],
        ]
        self.drives = [[(self.bones[name], self.bones[name].bone.matrix_local.to_3x3().inverted() @ Vector(axis))
                        for name, axis in drive] for drive in self.drives]
        bpy.context.view_layer.update()
        self.rest = self.measure()
        # Bound soft-tissue travel by the donor's actual lip-to-chin distance.
        self.chin_limit = .25 * (rest[4042, 2] - rest[3812, 2])
        columns = []
        for control, step in enumerate((.025, *([.001] * len(self.drives)))):
            delta = np.zeros(1 + len(self.drives))
            delta[control] = step
            self.move(delta)
            bpy.context.view_layer.update()
            geometry = self.measure()
            columns.append((geometry - self.rest) / step)
            if control == 0:
                self.gap_per_chin = (geometry[4] - self.rest[4]) / (geometry[8] - self.rest[8])
            self.move(-delta)
            bpy.context.view_layer.update()
        self.response = np.column_stack(columns)
        if np.linalg.matrix_rank(self.response) != len(columns):
            raise ValueError("Vincent's native mouth controls do not span the measured lip and chin landmarks.")
        self.inverse = np.linalg.inv(self.response)
        self.errors = []

    def measure(self):
        skull = self.bones['head_fk']
        skull_transform = self.rig.matrix_world @ skull.matrix @ skull.bone.matrix_local.inverted()
        skin = self.head.evaluated_get(bpy.context.evaluated_depsgraph_get())
        to_head = skull_transform.inverted() @ skin.matrix_world
        points = np.array(
            [to_head @ skin.data.vertices[i].co for i in self.vertices])
        u, l, left, right, chin, ul, ll, ur, lr = points[:9]
        upper_edge = points[9:13, 2].mean()
        lower_edge = points[13:, 2].mean()
        middle = (u + l) / 2
        corners = (left + right) / 2
        geometry = np.array([u[2]-l[2], left[0]-right[0], corners[2]-middle[2],
                         corners[1]-middle[1], upper_edge-lower_edge,
                             ul[2]-ll[2], ur[2]-lr[2], u[2]-upper_edge, -chin[2]])
        return geometry

    def move(self, delta, frame=None):
        jaw = self.bones['maxi']
        jaw.rotation_euler.x -= float(delta[0])
        if frame is not None:
            jaw.keyframe_insert(data_path="rotation_euler", frame=frame, group=jaw.name)
        changed = {}
        for value, drive in zip(delta[1:], self.drives):
            for bone, axis in drive:
                bone.location += float(value) * axis
                changed[bone.name] = bone
        if frame is not None:
            for bone in changed.values():
                bone.keyframe_insert(data_path="location", frame=frame, group=bone.name)

    def fit(self, targets, frame):
        # The first seven predictions are continuous source landmarks. The final
        # four are lip contact, upper/lower dental display and minimum dental gap.
        seal, upper_display, _, clearance = targets[7:]
        scale = self.rest[1]
        desired = self.rest.copy()
        desired[[0, 1, 5, 6]] = scale * targets[[0, 1, 5, 6]]
        desired[[2, 3]] += scale * targets[[2, 3]]
        # Incisors can remain apart behind a pair of closed lips. The measured
        # lip aperture and the speaker's observed dental display bound the
        # amount of space the lower teeth must leave inside the opening.
        desired[4] = max(self.rest[4] + scale * targets[4] * self.gap_per_chin,
                         scale * clearance)
        upper_exposed = scale * targets[0] * upper_display
        desired[7] = upper_exposed + self.rest[7] * seal
        desired[8] += scale * targets[4]
        # Skin surfaces meet at the three cross-sections. A sub-pixel separation
        # avoids pushing the upper rim through the lower when a consonant seals.
        desired[[0, 5, 6]] = np.maximum(desired[[0, 5, 6]], .00016)
        for _ in range(2):
            residual = desired - self.measure()
            delta = self.inverse @ residual
            current_jaw = -self.bones['maxi'].rotation_euler.x
            feasible = np.clip(current_jaw + delta[0], 0, .28) - current_jaw
            if abs(feasible - delta[0]) > 1e-6:
                delta[1:] = np.linalg.lstsq(self.response[:, 1:],
                                            residual - feasible * self.response[:, 0], rcond=None)[0]
                delta[0] = feasible
            chin, chin_axis = self.drives[-1][0]
            displacement = chin.location.dot(chin_axis) / chin_axis.length_squared
            delta[-1] = np.clip(displacement + delta[-1], -self.chin_limit, self.chin_limit) - displacement
            self.move(delta, frame)
            bpy.context.view_layer.update()
            if max(abs(desired - self.measure())) < .00045:
                break
        self.errors.append(self.measure() - desired)

    def restore(self):
        for modifier, visible in self.subdivision:
            modifier.show_viewport = visible

