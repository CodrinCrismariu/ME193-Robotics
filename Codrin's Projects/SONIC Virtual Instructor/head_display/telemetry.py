"""Read a fresh IMU sample from the Jetson SONIC g1_debug publisher."""
import math
import re
import time


def asks_for_yaw(prompt):
    return bool(re.search(
        r"\b(?:read|measure|report|give me|tell me|show me)\s+(?:(?:the|current|your|my|robot.s)\s+){0,3}yaw\b"
        r"|\b(?:what.s|what is)\s+(?:(?:the|robot.s)\s+)?(?:(?:current|your|my)\s+){1,2}yaw\b",prompt,re.I)
        or prompt.strip().lower().rstrip(" ?.!")=="yaw")


def measured_yaw(endpoint, timeout=2):
    if callable(endpoint):
        return endpoint()
    if not endpoint:
        raise RuntimeError("Live yaw is unavailable until the G1 telemetry source is connected.")
    import msgpack
    import zmq
    topic=b"g1_debug"
    with zmq.Context.instance().socket(zmq.SUB) as sub:
        sub.setsockopt(zmq.LINGER,0)
        sub.setsockopt(zmq.CONFLATE,1)
        sub.setsockopt(zmq.SUBSCRIBE,topic)
        sub.connect(endpoint)
        deadline=time.monotonic()+timeout
        while (remaining:=deadline-time.monotonic())>0:
            if not sub.poll(max(1,int(1000*remaining))):break
            frame=sub.recv()
            try:
                data=msgpack.unpackb(frame[len(topic):], raw=False)
                q=data.get("base_quat_measured",data.get("base_quat",()))
                if len(q)!=4:continue
                norm=math.sqrt(sum(v*v for v in q))
                if not math.isfinite(norm) or norm<.001:continue
                w,x,y,z=(v/norm for v in q)
                return math.degrees(math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))
            except (ArithmeticError,ValueError,TypeError,AttributeError):continue
    raise RuntimeError("No fresh base-IMU reading arrived from the G1.")
