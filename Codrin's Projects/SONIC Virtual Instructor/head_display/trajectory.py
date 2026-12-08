"""Generate continuous G1 references and send them through the native SONIC encoder."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from motion.sonic_reference import reference_inputs

FRAMES, BLOCK, FEATURES = 56, 4, 394
BLOCKS = FRAMES // BLOCK
CONTROL_HZ = 50
REPLAN = 5


def feed(body, features, instruction, active, ending, cue, support, progress=None):
    speech = np.asarray(features, dtype="f4").reshape(BLOCKS, FEATURES)
    status = [float(ending), *([.5,.5] if support is None else support)]
    if progress is not None:
        status.append(float(np.clip(progress,-2,8)))
    return dict(body=np.asarray(body, dtype="f4").reshape(1, 64),
                speech=speech[None],
                instruction=np.asarray(instruction, dtype="f4").reshape(1, 384),
                voiced=np.asarray(speech[:,392] if active is None else active, dtype="f4").reshape(1,BLOCKS),
                cue=np.asarray(cue, dtype="f4").reshape(1,BLOCKS),
                status=np.array([status], dtype="f4"))


class TrajectoryPolicy:
    def __init__(self, bundle):
        import onnxruntime as ort
        bundle = Path(bundle)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(bundle/"trajectory.onnx"), options, providers=["CPUExecutionProvider"])
        self.uses_progress = next(x.shape[-1] for x in self.net.get_inputs() if x.name=="status")==4
        with np.load(bundle/"trajectory.npz", allow_pickle=False) as config:
            self.limits = config["limits"]
            self.rest = config["rest"]
        if self.limits.shape != (29,2) or self.rest.shape != (29,):
            raise ValueError("Expected G1 joint limits and standing pose")

    def trajectory(self, body, features, instruction, active, ending, cue, support=None, *, progress=0.):
        args = feed(body, features, instruction, active, ending, cue, support,progress if self.uses_progress else None)
        output = self.net.run(["trajectory"], args)[0][0]
        if output.shape != (FRAMES,34) or not np.isfinite(output).all():
            raise ValueError("Invalid whole-body trajectory")
        output[:,:29] = np.clip(output[:,:29], *self.limits.T)
        return output

    def start(self, encoder):
        return TrajectorySession(self, encoder)


class TrajectorySession:
    def __init__(self, policy, encoder):
        self.policy = policy
        self.encoder = encoder
        self.pending = None
        self.rows = None
        self.offset = REPLAN
        self.last_status = None
        # Preserve the immediate continuation while transferring the longer
        # look-ahead to the new plan on each update.
        weight = np.clip((np.arange(FRAMES)-1)/12,0,1)
        self.mix = (weight**2*(3-2*weight))[:,None].astype("f4")

    def step(self, body, features, instruction, active, ending, cue, support=None, *, progress=0.):
        status = bool(ending)
        if self.offset >= REPLAN or self.last_status != status:
            fresh = self.policy.trajectory(body,features,instruction,active,ending,cue,support,progress=progress)
            if self.pending is not None:
                older = self.pending[self.offset:]
                n = len(older)
                fresh[:n,:29] = (1-self.mix[:n])*older[:,:29]+self.mix[:n]*fresh[:n,:29]
                origin = Rotation.from_rotvec(older[0,29:32])
                old_rotation = (origin.inv()*Rotation.from_rotvec(older[:,29:32])).as_rotvec()
                fresh[:n,29:32] = (1-self.mix[:n])*old_rotation+self.mix[:n]*fresh[:n,29:32]
            self.pending = fresh
            rotations = Rotation.from_rotvec(fresh[:,29:32]).as_matrix()
            self.rows = reference_inputs(fresh[:,:29],rotations,np.arange(REPLAN))
            self.offset = 0
            self.last_status = status
        row = self.rows[self.offset:self.offset+1]
        token = self.encoder.run(["encoded_tokens"], {"obs_dict":row})[0][0]
        self.offset += 1
        return token
