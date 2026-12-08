"""Select a state-aware stop or a speaking reference on the 50 Hz playback clock."""
import json
from pathlib import Path

import numpy as np


def listening_bundle(bundle):
    folder = Path(bundle)
    selected = folder/"listening"
    return selected if (selected/"listening-stop.onnx").is_file() else folder


def standing_reference(bundle):
    path = listening_bundle(bundle) / "listening-rest.npy"
    if not path.exists():
        path = Path(__file__).with_name("standing-reference.npy")
    rest = np.load(path, allow_pickle=False).astype("f4").reshape(64)
    if not np.isfinite(rest).all() or not np.array_equal(rest*16, np.rint(rest*16)):
        raise ValueError("Expected a finite native SONIC standing reference")
    return rest


class ListeningControl:
    def __init__(self, bundle):
        folder = listening_bundle(bundle)
        self.rest = standing_reference(folder)
        self.proposal = np.tile(self.rest, (1, 4, 1))
        timing = folder/"listening-transition.json"
        settings = json.loads(timing.read_text()) if timing.is_file() else {}
        self.coast_ticks = int(settings.get("quiet_confirmation_ticks", 0))
        self.reentry_ticks = int(settings.get("voiced_reentry_ticks", 0))
        self.fixed_handoff = settings.get("fixed_handoff_seconds")
        if not 0 <= self.coast_ticks <= 10 or not 0 <= self.reentry_ticks <= 25:
            raise ValueError("Invalid transition duration for the 50 Hz controller")
        self.model = None
        self.anchor_model = None
        self.handoff_model = None
        self.uses_handoff = False
        weights = folder / "listening-stop.onnx"
        if weights.exists():
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.model = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
            anchor = folder / "listening-anchor.onnx"
            if anchor.is_file():
                self.anchor_model = ort.InferenceSession(str(anchor), options, providers=["CPUExecutionProvider"])
            self.uses_handoff = "handoff" in {source.name for source in self.model.get_inputs()}
            if self.uses_handoff and self.fixed_handoff is None:
                self.handoff_model = ort.InferenceSession(str(folder/"listening-handoff.onnx"), options,
                                                          providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.target = self.rest
        self.proposal[:] = self.rest
        self.previous = self.rest.copy()
        self.velocity = np.zeros_like(self.rest)
        self.available = False
        self.quiet_ticks = 0
        self.cached = None
        self.index = 0
        self.restart_from = None
        self.restart_tick = 0
        self.handoff = None

    def _quiet(self, body):
        if self.quiet_ticks == 0:
            self.target = self.rest
            self.handoff = None
            if self.available and body is not None and self.anchor_model is not None and not np.array_equal(self.previous, self.rest):
                measurement = np.asarray(body,"f4").reshape(1,64)
                anchor = self.anchor_model.run(["anchor"], {"body": measurement})[0][0]
                self.target = (np.clip(np.rint(anchor*16),-16,15)/16).astype("f4")
                if self.handoff_model is not None:
                    self.handoff = self.handoff_model.run(["handoff"], dict(body=measurement,
                        previous=self.previous[None], velocity=self.velocity[None]))[0]
            self.proposal[:] = self.target
        if not self.available or (np.array_equal(self.target, self.rest) and np.array_equal(self.previous, self.rest)):
            self.cached = None
            return self.target
        if self.quiet_ticks < self.coast_ticks:
            return self.previous
        if body is None or self.model is None or (self.uses_handoff and self.handoff is None and self.fixed_handoff is None):
            self.cached = None
            # Without fresh body measurements, converge to the known standing
            # reference rather than repeatedly commanding a stale dynamic pose.
            return self.previous + np.clip(self.rest-self.previous, -3/16, 3/16)
        if self.cached is None or self.index == len(self.cached):
            inputs = dict(body=np.asarray(body, "f4").reshape(1, 64),
                          previous=self.previous[None], velocity=self.velocity[None],
                          proposal=self.proposal, quiet_age=np.array([[self.quiet_ticks/50]], "f4"),
                          available=np.ones((1, 1), "f4"))
            if self.uses_handoff:
                inputs["handoff"] = (np.array([[self.fixed_handoff]], "f4")
                                     if self.fixed_handoff is not None else self.handoff)
            frames = self.model.run(["frames"], inputs)[0][0]
            self.cached = (np.clip(np.rint(frames * 16), -16, 15)/16).astype("f4")
            self.index = 0
        ref = self.cached[self.index]
        self.index += 1
        return ref

    def apply(self, candidate, speaking, body=None):
        if speaking:
            if self.quiet_ticks:
                self.restart_from = self.previous.copy() if self.reentry_ticks else None
                self.restart_tick = 0
            self.quiet_ticks = 0
            self.cached = None
            ref = np.asarray(candidate, dtype="f4")
            if self.restart_from is not None:
                self.restart_tick += 1
                fraction = self.restart_tick / self.reentry_ticks
                if fraction >= 1:
                    self.restart_from = None
                else:
                    weight = fraction**2 * (3 - 2*fraction)
                    ref = np.rint(16*((1-weight)*self.restart_from + weight*ref))/16
        else:
            ref = self._quiet(body)
            self.quiet_ticks += 1
        self.velocity = ref-self.previous if self.available else np.zeros_like(self.rest)
        self.previous = ref.copy()
        self.available = True
        return ref
