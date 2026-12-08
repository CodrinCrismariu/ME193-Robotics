"""Local SONIC v4 reference transport using actual G1 joint and IMU feedback."""
from types import SimpleNamespace
import time

import msgpack
import numpy as np
from scipy.spatial.transform import Rotation
import zmq

from head_display.motion import v4_packet
from motion.sonic import REST

TOPIC=b"g1_debug"
FRESH_SECONDS=.20


def measured_state(raw):
    if not raw.startswith(TOPIC):
        raise ValueError("Unexpected telemetry topic")
    values=msgpack.unpackb(raw[len(TOPIC):],raw=False)
    joints=np.asarray(values["body_q"],dtype="f8")
    velocity=np.asarray(values["body_dq"],dtype="f8")
    quat=np.asarray(values["base_quat"],dtype="f8")
    if (joints.shape!=(29,) or velocity.shape!=(29,) or quat.shape!=(4,) or
            not np.isfinite(np.r_[joints,velocity,quat]).all() or
            np.max(np.abs(joints))>4 or not .95<=np.linalg.norm(quat)<=1.05):
        raise ValueError("Invalid G1 joint or IMU feedback")
    return joints,velocity,quat/np.linalg.norm(quat)


class JetsonMotionLink:
    """The C++ controller publishes feedback and owns the robot actuator interface."""
    def __init__(self,input_port=5557,output_port=5556):
        self.input_port,self.output_port=input_port,output_port
        self.data=SimpleNamespace(qpos=np.r_[[0,0,.789,1,0,0,0],REST],qvel=np.zeros(35))
        self.stamp=-float("inf")
        self.frame=0

    def open(self):
        self.context=zmq.Context()
        self.input=self.context.socket(zmq.SUB)
        self.input.setsockopt(zmq.SUBSCRIBE,TOPIC)
        self.input.setsockopt(zmq.CONFLATE,1)
        self.input.connect(f"tcp://127.0.0.1:{self.input_port}")
        self.output=self.context.socket(zmq.PUB)
        self.output.setsockopt(zmq.SNDHWM,1)
        self.output.bind(f"tcp://127.0.0.1:{self.output_port}")

    def fresh(self,now=None):
        return (time.monotonic() if now is None else now)-self.stamp<FRESH_SECONDS

    def poll(self,now):
        try:
            raw=self.input.recv(flags=zmq.DONTWAIT)
        except zmq.Again:
            return self.fresh(now)
        try:
            joints,vel,quat=measured_state(raw)
        except (TypeError,KeyError,ValueError):
            return self.fresh(now)
        self.data.qpos[3:7]=quat
        self.data.qpos[7:]=joints
        self.data.qvel[6:]=vel
        self.stamp=now
        return True

    def orientation(self):
        return Rotation.from_quat(self.data.qpos[[4,5,6,3]]).as_matrix()

    def step(self,token):
        if self.fresh():
            self.output.send(v4_packet(token,self.frame),flags=zmq.DONTWAIT)
            self.frame=(self.frame+1)%(2**31-1)

    def close(self):
        self.input.close(0)
        self.output.close(0)
        self.context.term()
