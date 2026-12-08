"""Body-relative contact overlay. Nominal co-speech references continue until a spoken cue."""
from time import perf_counter

import numpy as np

from motion.sonic_reference import ReferenceStream


class SpatialAction:
    def __init__(self, model, encoder, goals, trigger):
        self.model,self.encoder=model,encoder
        self.goals,self.trigger=goals,trigger
        self.eligible=bool(goals and goals.get("mode")=="reach" and trigger is not None)
        self.ready=None;self.future=None;self.stream=None;self.index=0;self.withdrawn=False
        self.target=None;self.listening=None;self.heading=None;self.cost=[]
        self.contacts = None
        self.approach_ticks = 0
        self.reference_joints = None
        self.bias = np.zeros(29)
        self.tracking_errors = []
        self.report=dict(trigger_s=trigger,selected=False,planning_s=None,approach_residual_m=None)

    def _prepare(self, observed):
        at=perf_counter()
        goal,residual=self.model.body.solve(observed,self.goals["contacts"])
        return goal,residual,perf_counter()-at

    def prepare(self, observed, executor=None):
        """May run as soon as language is committed, independently of audio playback."""
        if not self.eligible or self.future is not None or self.ready is not None:return
        if executor is not None:
            self.future=executor.submit(self._prepare,np.array(observed,copy=True))
        else:
            try:
                self.ready = self._prepare(observed)
            except (ValueError, KeyError) as exc:
                self.report["rejected"] = str(exc)
                self.eligible = False

    def _start(self, measured, velocity, R):
        goal,residual,elapsed=self.ready
        self.report.update(planning_s=elapsed,approach_residual_m=float(residual))
        if residual>.075:
            self.report["rejected"]="unreachable language target"
            return
        at=perf_counter()
        self.listening=measured.copy()
        seconds=self.model.curve.duration(measured,goal)
        path=self.model.curve(measured,goal,seconds,start_velocity=velocity)
        path=np.clip(path,*self.model.body.data["limits"].T)
        yaw=np.arctan2(R[1,0],R[0,0]);c,s=np.cos(yaw),np.sin(yaw)
        self.heading=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        # The hold also supplies the native encoder's look-ahead at the goal.
        self.reference_joints = np.concatenate([path, np.repeat(path[-1:], 50, axis=0)])
        self.stream=ReferenceStream(self.reference_joints,self.heading,self.encoder)
        self.target=goal
        self.approach_ticks = len(path) - 1
        self.contacts = self.model.body.constraints(self.goals["contacts"])
        self.report.update(selected=True,approach_s=(len(path)-1)/50,curve_init_s=perf_counter()-at)

    def step(self, when, nominal, measured, velocity, orientation):
        if self.eligible and when>=self.trigger:
            if self.future is not None and not self.future.done():
                return nominal
            self.eligible=False
            try:
                if self.future is not None:self.ready=self.future.result()
                if self.ready is None:self.ready=self._prepare(measured)
                self._start(measured,velocity,orientation)
                if self.report["selected"]:self.report["actual_start_s"]=float(when)
            except (ValueError,KeyError) as exc:
                self.report["rejected"]=str(exc)
        if self.stream is not None and self.index>=len(self.stream.rows):
            if not self.withdrawn:
                back=self.model.withdraw(measured,velocity,self.listening)
                self.stream=ReferenceStream(back,self.heading,self.encoder);self.index=0;self.withdrawn=True
            else:self.stream=None
        if self.stream is None:return nominal
        at=perf_counter()
        bias = None
        in_hold = self.index >= self.approach_ticks
        if self.model.contact_gain and not self.withdrawn and (in_hold or self.model.track_approach):
            contacts = self.contacts
            if not in_hold:
                hands, anchors, _ = contacts
                points, _ = self.model.body.forward(self.reference_joints[self.index])
                contacts = hands, anchors, points[hands] - points[anchors]
            change, error = self.model.body.correction(measured, contacts)
            if in_hold:
                self.tracking_errors.append(error)
            rate = np.clip(self.model.contact_gain * change, -.9, .9)
            future = self.reference_joints[self.index : self.index+46 : 5]
            joint_limits = self.model.body.data["limits"]
            low = joint_limits[:, 0] - future.min(axis=0)
            high = joint_limits[:, 1] - future.max(axis=0)
            self.bias = np.clip(self.bias + rate / 50, np.maximum(low, -.5), np.minimum(high, .5))
            bias = self.bias
        token=self.stream.token(self.index,orientation,bias);self.index+=1
        self.cost.append((perf_counter()-at)*1000)
        return token

    def metrics(self):
        return dict(self.report,encoder_p95_ms=float(np.quantile(self.cost,.95)) if self.cost else None,
                    contact_gain=self.model.contact_gain, track_approach=self.model.track_approach,
                    hold_error_m=float(np.mean(self.tracking_errors[-25:])) if self.tracking_errors else None)

    def silence(self, when, ended=False):
        """Release a spoken gesture at a sustained pause and discard an expired cue."""
        if self.stream is not None:
            self.report["stopped_for_silence_s"] = float(when)
            self.stream = None
        if ended:
            self.eligible = False
