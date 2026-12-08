"""Transfer one SMPL-X performance to the G1 using its actual link geometry and joint limits."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from motion.retarget_speech import Arm, apply, unit
from motion.sonic import REST

# SMPL-X uses +X to the performer's left, +Y up, +Z forward. G1 is forward/left/up.
BASIS = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


def transpose(r):
    return np.swapaxes(r, -1, -2)


def orientation_error(target, current):
    return Rotation.from_matrix(target @ transpose(current)).as_rotvec()


class Chain:
    """Small batched geometric Jacobians in the common frame of a limb's parent."""
    def __init__(self, model, side, names, offset):
        bodies = [model.body(f"{side}_{n}_link") for n in names]
        joints = [model.joint(f"{side}_{n}_joint") for n in names]
        self.offsets = np.array([body.pos.copy() for body in bodies])
        self.mounts = Rotation.from_quat([body.quat[[1, 2, 3, 0]] for body in bodies]).as_matrix()
        self.axes = np.array([joint.axis.copy() for joint in joints])
        self.bounds = np.array([joint.range.copy() for joint in joints])
        self.rest = REST[offset:offset+len(names)]

    def forward(self, q):
        pos = np.zeros((len(q), 3))
        rot = np.broadcast_to(np.eye(3), (len(q), 3, 3))
        origins, axes = [], []
        for j, axis in enumerate(self.axes):
            pos = pos + apply(rot, self.offsets[j])
            rot = rot @ self.mounts[j]
            origins.append(pos)
            axes.append(apply(rot, axis))
            rot = rot @ Rotation.from_rotvec(q[:, j, None] * axis).as_matrix()
        return np.stack(origins, axis=1), np.stack(axes, axis=1), rot

    @staticmethod
    def position_jacobian(positions, axes, link):
        delta = positions[:, link:link+1] - positions
        jac = np.cross(axes, delta)
        jac[:, link:] = 0.
        return jac.transpose(0, 2, 1)

    @staticmethod
    def direction(positions, axes, start, end):
        v = positions[:, end] - positions[:, start]
        direction = unit(v)
        jac = Chain.position_jacobian(positions, axes, end) - Chain.position_jacobian(positions, axes, start)
        tangent = jac - direction[:, :, None] * np.einsum("ti,tij->tj", direction, jac)[:, None, :]
        return direction, tangent / np.linalg.norm(v, axis=1)[:, None, None]

    def optimize(self, initial, objective, iterations=18, prior=None, prior_weight=.001):
        q = initial.copy()
        eye = np.eye(len(self.axes))
        if prior is None:
            prior = self.rest
        for _ in range(iterations):
            error, jac = objective(*self.forward(q))
            jt = transpose(jac)
            # The pose prior resolves redundant axes. Coupling neighboring frames
            # near singularities avoids choosing different Euler branches on a hold.
            smooth_q = gaussian_filter1d(q, 1.0, axis=0, mode="nearest")
            smoothing = .06
            rhs = apply(jt, error) + prior_weight*(prior-q) + smoothing*(smooth_q-q)
            lhs = jt @ jac + (.02 + prior_weight + smoothing)*eye
            step = np.linalg.solve(lhs, rhs[..., None])[..., 0]
            q = np.clip(q + np.clip(step, -.4, .4), self.bounds[:, 0]+.007, self.bounds[:, 1]-.007)
        return q


def anchored_foot(world, contact):
    """Pin a stance interval at its median contact point, with continuous transitions."""
    stance = np.clip(contact, 0, 1)
    active = stance > .5
    boundaries = np.flatnonzero(np.diff(np.r_[False, active, False]))
    correction = np.zeros_like(world)
    for a, b in boundaries.reshape(-1, 2):
        correction[a:b] = np.median(world[a:b], axis=0) - world[a:b]
    # A short transition local to liftoff and touchdown avoids an IK discontinuity.
    correction = gaussian_filter1d(correction * stance[:, None], 1.2, axis=0, mode="nearest")
    return world + correction


def hand_frame(sign):
    return np.array([[0., 0., 1.], [sign, 0., 0.], [0., sign, 0.]])


def neutral_gaze_pitch(context_path):
    """Sagittal face-axis tilt in the released performer's mean training posture."""
    with np.load(context_path, allow_pickle=False) as data:
        rows = data["context"][:330].reshape(55, 2, 3)
    rest = np.stack((rows[:, 0], rows[:, 1], np.cross(rows[:, 0], rows[:, 1])), axis=1)
    gaze = BASIS @ (rest[0] @ rest[3] @ rest[6] @ rest[9] @ rest[12] @ rest[15]) @ BASIS.T
    return np.arcsin(np.clip(-gaze[2, 0], -1., 1.))


def avatar_articulation(r):
    """Project the 55-joint pose onto the avatar's ball neck and articulated fingers."""
    neck = BASIS @ (r[:, 12] @ r[:, 15]) @ BASIS.T
    channels = [Rotation.from_matrix(neck).as_rotvec()]
    along = np.array([1., 0., 0.])
    for sign, start in ((1, 25), (-1, 40)):
        frame = hand_frame(sign)
        for digit in range(5):
            # The display thumb is mounted in opposition to the palm, while the
            # other four digits point along the hand's local +X at zero flexion.
            bind = Rotation.from_euler("zy", [-sign*.50, -.62]).as_matrix() if digit==4 else np.eye(3)
            source_to_digit = bind.T @ frame.T @ BASIS
            first = start + 3*digit
            local = source_to_digit @ r[:, first:first+3] @ source_to_digit.T
            proximal = local[:, 0]
            middle = proximal @ local[:, 1]
            distal = middle @ local[:, 2]
            u = apply(proximal, along)
            spread = np.clip(np.arctan2(-u[:, 2], u[:, 0]), -.60, .60)
            curl = np.clip(np.arctan2(-sign*u[:, 1], np.hypot(u[:, 0], u[:, 2])), -.18, 1.57)
            proximal_rig = Rotation.from_euler("YZ", np.c_[spread, -sign*curl]).as_matrix()
            # One display joint represents the middle and terminal human bones.
            tip = apply(transpose(proximal_rig), apply(middle, along) + apply(distal, along))
            bend = np.clip(np.arctan2(-sign*tip[:, 1], tip[:, 0]), -.12, 1.57)
            channels.append(np.c_[spread, curl, bend])
    return np.concatenate(channels, axis=1).astype(np.float32)


class WholeBodyRetarget:
    def __init__(self, model):
        self.model = model
        self.arm_seeds = [Arm(model, s) for s in ("left", "right")]
        self.arms = [Chain(model, s, ARM, offset) for s, offset in (("left", 15), ("right", 22))]
        self.legs = [Chain(model, s, LEG, offset) for s, offset in (("left", 0), ("right", 6))]

    def _arm(self, side, r):
        chain = self.arms[side]
        sign = 1 if side == 0 else -1
        shoulder = r[:, 13+side] @ r[:, 16+side]
        forearm = shoulder @ r[:, 18+side]
        hand = forearm @ r[:, 20+side]
        human_outward = np.array([sign, 0., 0.])
        upper = apply(shoulder, human_outward) @ BASIS.T
        lower = apply(forearm, human_outward) @ BASIS.T
        # In the human T-pose the fingers extend sideways, palms face the floor
        # and thumbs face forward. The G1 rubber hand's finger axis is local +X.
        frame = hand_frame(sign)
        desired = BASIS @ hand @ BASIS.T @ frame
        q = np.tile(chain.rest, (len(r), 1))
        q[:, :4], _ = self.arm_seeds[side].solve(np.c_[upper, lower])

        def objective(pos, axes, orientation):
            u, ju = chain.direction(pos, axes, 0, 3)
            # The first wrist anchor is the anatomical end of the forearm. Using
            # the fingertip here makes the elbow compensate for wrist flexion.
            v, jv = chain.direction(pos, axes, 3, 4)
            ea = orientation_error(desired, orientation)
            return (np.c_[upper-u, lower-v, .65*ea],
                    np.concatenate([ju, jv, .65*transpose(axes)], axis=1))

        q = chain.optimize(q, objective, iterations=26)
        pos, axes, orientation = chain.forward(q)
        u, _ = chain.direction(pos, axes, 0, 3)
        v, _ = chain.direction(pos, axes, 3, 4)
        bone_angles = np.arccos(np.clip(np.r_[np.sum(u*upper, axis=1), np.sum(v*lower, axis=1)], -1, 1))
        palm_angles = np.linalg.norm(orientation_error(desired, orientation), axis=1)
        return q, np.rad2deg(bone_angles), np.rad2deg(palm_angles)

    def _leg(self, side, r, source_root, robot_root, pelvis, contact):
        chain = self.legs[side]
        # A mocap rotation is relative to a straight bind skeleton. The bent
        # policy setpoint is the decoder action origin, not a mocap bind pose.
        neutral = np.zeros_like(chain.rest)
        nominal, _, nominal_sole = chain.forward(neutral[None])
        hip, knee, ankle = nominal[0, [0, 3, 5]]
        thigh = BASIS @ r[:, 1+side] @ BASIS.T
        calf = thigh @ (BASIS @ r[:, 4+side] @ BASIS.T)
        sole = calf @ (BASIS @ r[:, 7+side] @ BASIS.T) @ nominal_sole
        knee_goal = hip + apply(thigh, knee-hip)
        ankle_goal = knee_goal + apply(calf, ankle-knee)
        world = pelvis + apply(source_root, ankle_goal)
        knee_goal = apply(transpose(robot_root) @ source_root, knee_goal)
        # BEAT2 contact order is left ankle, right ankle, left toes, right toes.
        if contact is None:
            # Real BEAT poses used in validation lack saved foot labels. The
            # released BEAT contact preprocessor uses 1 cm/frame at 30 Hz.
            travel = np.linalg.norm(np.diff(world, axis=0, prepend=world[:1]), axis=1)
            stance = (travel < .01).astype(float)
        else:
            stance = np.clip((contact[:, side] + contact[:, 2+side]) / 2., 0., 1.)
        stance = gaussian_filter1d(stance, .7, mode="nearest")
        planted = anchored_foot(world, stance)
        # Contact pins each interval at its own measured height. Setting this
        # to the neutral ankle height would straighten a deliberate deep bend.
        ankle_goal = apply(transpose(robot_root), planted - pelvis)
        world_sole = source_root @ sole
        heading = np.arctan2(world_sole[:, 1, 0], world_sole[:, 0, 0])
        horizontal = Rotation.from_euler("z", heading).as_matrix()
        tilt = orientation_error(world_sole, horizontal)
        sole = transpose(robot_root) @ Rotation.from_rotvec((1-stance[:, None])*tilt).as_matrix() @ horizontal
        # Convert residuals in metres to values on the scale of the orientation
        # loss. The end effector keeps priority when the knee and ankle disagree.
        length = np.linalg.norm(knee-hip) + np.linalg.norm(ankle-knee)
        def objective(pos, axes, orientation):
            return (np.c_[(ankle_goal-pos[:, 5])*(3/length), (knee_goal-pos[:, 3])*(.35/length),
                          .65*orientation_error(sole, orientation)],
                    np.concatenate([chain.position_jacobian(pos, axes, 5)*(3/length),
                                    chain.position_jacobian(pos, axes, 3)*(.35/length),
                                    .65*transpose(axes)], axis=1))
        # Axial shin twist and abduction have no corresponding G1 knee hinge.
        # Project the source shin onto its sagittal plane before solving foot IK.
        shin = apply(r[:, 4+side], np.array([0., -1., 0.]))
        prior = np.tile(neutral, (len(r), 1))
        prior[:, 3] = np.arctan2(-shin[:, 2], -shin[:, 1])
        weights = np.full(len(neutral), .001)
        weights[3] = .5
        q = chain.optimize(prior, objective, prior=prior, prior_weight=weights)
        fk, _, _ = chain.forward(q)
        return q, np.linalg.norm(fk[:, 5]-ankle_goal, axis=1)

    def __call__(self, motion):
        p = np.asarray(motion["poses"], dtype=float)
        trans = np.asarray(motion["translation"], dtype=float)
        contact = motion.get("contact")
        if p.ndim != 3 or p.shape[1:] != (55, 3) or len(p) < 2 or trans.shape != (len(p), 3):
            raise ValueError("Expected matching 30 Hz SMPL-X pose and translation arrays.")
        if contact is not None:
            contact = np.asarray(contact, dtype=float)
            if contact.shape != (len(p), 4):
                raise ValueError("Expected four synchronized foot-contact channels.")
        if not np.isfinite(p).all() or not np.isfinite(trans).all() or (contact is not None and not np.isfinite(contact).all()):
            raise ValueError("Nonfinite body performance.")
        r = Rotation.from_rotvec(p.reshape(-1, 3)).as_matrix().reshape(len(p), 55, 3, 3)
        root = BASIS @ r[:, 0] @ BASIS.T
        # Human pelvis translation is in metres. The G1 has a shorter leg chain
        # than the adult SMPL-X template, so map displacement with one body scale.
        pelvis = .75*((trans-trans[0]) @ BASIS.T)
        q = np.tile(REST, (len(p), 1))
        torso = BASIS @ (r[:, 3] @ r[:, 6] @ r[:, 9]) @ BASIS.T
        q[:, 12:15] = Rotation.from_matrix(torso).as_euler("ZXY")
        # A human has lumbar curvature even at rest. SONIC represents the G1's
        # sagittal trunk attitude largely through its floating pelvis. Change
        # the pelvis frame and undo the same rotation at the hips and waist so
        # the source chest, knees and feet keep their world-space targets.
        q[:, 14] -= np.median(q[:, 14])
        q[:, 12:15] = np.clip(q[:, 12:15], self.model.jnt_range[13:16, 0]+.007,
                              self.model.jnt_range[13:16, 1]-.007)
        robot_root = root @ torso @ transpose(Rotation.from_euler("ZXY", q[:, 12:15]).as_matrix())
        bone_errors, palm_errors, feet_errors = [], [], []
        for side in range(2):
            a = 15+7*side
            q[:, a:a+7], bone, palm = self._arm(side, r)
            q[:, 6*side:6*side+6], foot = self._leg(side, r, root, robot_root, pelvis, contact)
            bone_errors.append(bone)
            palm_errors.append(palm)
            feet_errors.append(foot)
        # Head and fingers are taken from the very same decoded source frames.
        # This preserves rate, laterality, the handshape and the torso-to-head lag.
        detail = avatar_articulation(r)
        metrics = dict(retarget_arm_median_deg=round(float(np.median(bone_errors)), 2),
                       retarget_palm_median_deg=round(float(np.median(palm_errors)), 2),
                       retarget_planned_ankle_median_mm=round(float(1000*np.median(feet_errors)), 2))
        return q, Rotation.from_matrix(robot_root).as_quat()[:, [3, 0, 1, 2]], detail, metrics


def control_detail(detail, count, control_hz=50):
    """Sample the same neck and fingers at each visible physics frame, including its endpoint."""
    t = np.arange(count) / control_hz
    source = np.arange(len(detail))/30.
    return np.stack([np.interp(t, source, c) for c in detail.T], axis=1).astype(np.float32)
