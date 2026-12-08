"""Predict continuous whole-body transitions with a learned, endpoint-constrained spline."""
from pathlib import Path
from math import comb

import numpy as np


def basis(times):
    t = np.asarray(times, dtype=np.float32)[..., None]
    k = np.arange(8)
    return (np.array([comb(7, i) for i in k]) * t**k * (1 - t)**(7-k)).astype("f4")


class ReachCurve:
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as source:
            self.params = dict(source)

    def duration(self, start, goal):
        p=self.params
        travel=np.linalg.norm((goal-start)/p["scale"])
        value=np.exp(p["duration_beta"] @ [1,np.log1p(travel)])
        return float(np.clip(value,*p["duration_range"]))

    def __call__(self, start, goal, duration, start_velocity=None, end_velocity=None, hz=50):
        if duration <= 0 or hz <= 0:
            raise ValueError("Duration and sample frequency must be positive")
        p = self.params
        q0, q1 = (np.asarray(q, dtype="f4") for q in (start, goal))
        if q0.shape != (29,) or q1.shape != q0.shape or not np.isfinite([q0, q1]).all():
            raise ValueError("Expected two finite G1 postures")
        v0, v1 = (np.zeros_like(q0) if v is None else np.asarray(v, dtype="f4")
                  for v in (start_velocity, end_velocity))
        a, b = (q0-p["center"])/p["scale"], (q1-p["center"])/p["scale"]
        da, db = v0*duration/p["scale"], v1*duration/p["scale"]
        x = np.r_[a, b, np.clip(da, -12, 12), np.clip(db, -12, 12), np.log(duration)].astype("f4")
        for layer in range(3):
            x = x @ p[f"w{layer}"].T + p[f"b{layer}"]
            if layer < 2:
                x = x / (1 + np.exp(-np.clip(x, -60, 60)))
        controls = a + np.linspace(0, 1, 8, dtype="f4")[:, None]*(b-a)
        controls[1], controls[6] = a + da/7, b - db/7
        controls[2:6] += x.reshape(4, 29)
        clock = np.linspace(0, 1, max(2, round(duration*hz)+1), dtype="f4")
        values = (basis(clock) @ controls)*p["scale"]+p["center"]
        values[0], values[-1] = q0, q1
        return values
