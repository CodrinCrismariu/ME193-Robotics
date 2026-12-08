"""Exercise both services through a temporary loopback WebSocket MQTT broker."""
import argparse
import json
import os
from queue import Queue,Empty
from uuid import uuid4
import socket
import subprocess
import sys
import threading
import time
import paho.mqtt.client as mqtt
from mqtt_service import InstructorMQTT, ROOT

BROKER="""
import asyncio,sys
from amqtt.broker import Broker
async def serve():
    config={"listeners":{"default":{"type":"ws","bind":"127.0.0.1:"+sys.argv[1]}},
            "plugins":{"amqtt.plugins.authentication.AnonymousAuthPlugin":{"allow_anonymous":True}}}
    broker=Broker(config)
    await broker.start()
    await asyncio.Event().wait()
asyncio.run(serve())
"""


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--broker-python",default=sys.executable)
    args=ap.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    url=f"ws://127.0.0.1:{port}/mqtt"
    base="ME193/q/local-test"
    messages=Queue()
    events=[]
    processes=[]
    observed=[]
    logs=[]
    def launch(argv):
        env={**os.environ,"OPENBLAS_NUM_THREADS":"2","PYTHONUNBUFFERED":"1"}
        proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        processes.append(proc)
        lines=[]
        def drain():
            for line in proc.stdout:
                lines.append(line.strip())
        threading.Thread(target=drain,daemon=True).start()
        return lines
    subscriptions=threading.Event()
    client=InstructorMQTT(mqtt.CallbackAPIVersion.VERSION2,client_id="instructor-test-"+uuid4().hex[:12],transport="websockets")
    client.on_subscribe=lambda *args:subscriptions.set()
    def subscribe(client,userdata,flags,reason,properties):
        if not reason.is_failure:
            client.subscribe([(base+"/"+s,1) for s in ("reply","status","phase","execution")] + [("test-reply",1)])
    client.on_connect=subscribe
    def receive(client,userdata,msg):
        payload=msg.payload.decode()
        messages.put((msg.topic,payload))
        observed.append((msg.topic,payload[:100]))
        if msg.topic.rsplit("/",1)[-1] in ("phase","execution","reply"):
            print(msg.topic,len(msg.payload),payload[:90],flush=True)
    client.on_message=receive
    deferred=[]
    def wait_for(topic,predicate,seconds=75):
        for i,(t,p) in enumerate(deferred):
            if t==topic and predicate(p):
                deferred.pop(i)
                return p
        until=time.monotonic()+seconds
        while time.monotonic()<until:
            try:
                t,p=messages.get(timeout=min(1,max(.01,until-time.monotonic())))
            except Empty:
                continue
            if t==topic and predicate(p):
                return p
            deferred.append((t,p))
        raise RuntimeError(f"No matching response on {topic}. Events: {observed[-12:]}; processes: {[x[-4:] for x in logs]}")
    try:
        broker_log=launch([args.broker_python,"-c",BROKER,str(port)])
        for i in range(60):
            try:
                client.connect("127.0.0.1",port)
                break
            except OSError:
                if i==59:
                    raise RuntimeError(str(broker_log[-5:]))
                time.sleep(.10)
        client.loop_start()
        if not subscriptions.wait(8):
            raise RuntimeError("The test broker did not confirm the observer subscriptions.")
        logs=[launch([sys.executable,"mqtt_service.py",role,"--broker",url,"--name","local-test",
               "--no-video","--matrix","preview"]) for role in ("planner","worker")]
        deadline=time.monotonic()+35
        while not all(any(" connected" in line for line in log) for log in logs):
            if time.monotonic()>deadline:
                raise RuntimeError(str([l[-4:] for l in logs]))
            time.sleep(.10)
        client.publish(base+"/status","?")
        events.append(json.loads(wait_for(base+"/status",lambda p:'"idle"' in p)))
        client.publish(base+"/cmd",json.dumps({"prompt":"Explain yaw and wave with your left hand.",
                       "reply_to":"test-reply","done_message":"I am done"}),qos=1)
        first=json.loads(wait_for(base+"/reply",lambda p:True,seconds=int(os.environ.get("INSTRUCTOR_WORKER_TIMEOUT","600"))+30))
        assert first["motion"]=="wave the left hand" and first["metrics"]["max_left_wrist_above_shoulder_m"]>.1,first
        events.append(first)
        assert wait_for("test-reply",lambda p:p=="I am done")=="I am done"
        events.append("I am done")
        client.publish(base+"/cmd","Report the current yaw.",qos=1)
        yaw=json.loads(wait_for(base+"/reply",lambda p:True))
        assert yaw["yaw_deg"]==first["metrics"]["heading_change_deg"],yaw
        events.append(yaw)
        client.publish(base+"/cmd",'Type "Hi" on the LED matrix and then send back on MQTT on topic test-reply message "I am done"',qos=1)
        display=json.loads(wait_for(base+"/reply",lambda p:True))
        assert display["text"]=="Hi" and display["display"]=="13 by 8 matrix preview",display
        assert wait_for("test-reply",lambda p:p=="I am done")=="I am done"
        events.append(display)
        (ROOT/"runs/mqtt-smoke.json").write_text(json.dumps({"broker":"loopback WebSocket","events":events},indent=2))
        print("WebSocket MQTT passed status, language plan, SONIC rollout, returned yaw, matrix preview and acknowledgements.")
    finally:
        client.disconnect()
        client.loop_stop()
        for proc in reversed(processes):
            proc.terminate()
            proc.wait(timeout=8)


if __name__=="__main__":
    main()

