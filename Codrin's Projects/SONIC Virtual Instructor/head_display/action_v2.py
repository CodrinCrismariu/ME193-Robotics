"""Laptop runtime for action diffusion v2 (ONNX, CPU): caption -> N candidate 4 s SONIC token sequences."""
from pathlib import Path

import numpy as np
import onnxruntime as ort

from head_display.action_text import CaptionEncoder


def noise_level(t):
    angle = np.clip((t + .008) / 1.008 * (np.pi / 2), 0, np.pi / 2)
    return np.float32(np.cos(angle)), np.float32(np.sin(angle))


class ActionV2:
    def __init__(self, folder, threads=4, guidance=2.0, iterations=18):
        folder = Path(folder)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.cond = ort.InferenceSession(str(folder / "action2-cond.onnx"), opts, providers=["CPUExecutionProvider"])
        self.denoise = ort.InferenceSession(str(folder / "action2-denoise.onnx"), opts, providers=["CPUExecutionProvider"])
        with np.load(folder / "action2.npz") as z:
            self.mean, self.scale, self.null, self.steps = z["mean"], z["scale"], z["null"].astype("f4"), int(z["steps"])
            self.channels = int(z["channels"]) if "channels" in z.files else 64
            self.target = str(z["target"]) if "target" in z.files else "tokens"
        self.text = CaptionEncoder(threads=1)
        self.guidance, self.iterations = guidance, iterations

    def sample(self, caption, rng, n=1, embedding=None):
        """[n, steps, channels]: native SONIC tokens at 12.5 Hz (target "tokens") or 25 Hz motion frames."""
        embedding = (self.text(caption) if embedding is None else np.asarray(embedding, "f4"))[None]
        cond = self.cond.run(None, {"embedding": embedding})[0].astype("f4")
        condition = np.concatenate([np.repeat(cond, n, 0), np.repeat(self.null[None], n, 0)])
        x = rng.standard_normal((n, self.steps, self.channels), dtype=np.float32)
        schedule = np.linspace(.998, .006, self.iterations + 1, dtype=np.float32)
        for current, following in zip(schedule[:-1], schedule[1:]):
            both = self.denoise.run(None, {"x": np.concatenate([x, x]), "t": np.full(2 * n, current, "f4"),
                                           "condition": condition})[0]
            clean = both[n:] + self.guidance * (both[:n] - both[n:])
            c, s = noise_level(current)
            cn, sn = noise_level(following)
            x = cn * clean + sn * (x - c * clean) / max(s, np.float32(.001))
        out = clean * self.scale + self.mean
        return np.clip(out, -1, 15 / 16) if self.target == "tokens" else out

    def candidates(self, caption, rng, n, embedding=None):
        """Motion target only: n reference trajectories [(qpos [100, 36], 25 Hz)] from one batched sample."""
        from head_display.motion_features import RATE, to_qpos
        return [(to_qpos(f.astype(np.float64)), RATE) for f in self.sample(caption, rng, n=n, embedding=embedding)]

    def qpos(self, caption, rng):
        """Motion target only: one reference trajectory (qpos [100, 36]) at 25 Hz for the tracker."""
        from head_display.motion_features import RATE, to_qpos
        return to_qpos(self.sample(caption, rng, n=1)[0].astype(np.float64)), RATE
