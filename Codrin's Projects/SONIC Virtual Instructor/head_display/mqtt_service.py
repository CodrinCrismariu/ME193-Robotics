"""MQTT planner on UNO Q Linux and simulation worker on the workstation."""
import argparse
import json
import os
from pathlib import Path
from queue import Full, Queue
import re
from threading import Event
from urllib.parse import urlparse
from uuid import uuid4
import paho.mqtt.client as mqtt

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_BROKER="ws://test.mosquitto.org:8080/mqtt"


def legacy_path():
    """The workstation `worker` role uses the first-generation renderer, now kept under archive/ (see archive/README.md).

    That code imports the shared modules by their old top-level names (`import sonic`), so their folders go on the path too.
    """
    import sys
    for folder in ("archive","motion","voice","language","training","setup","character","head_display"):
        path=str(ROOT/folder)
        if (ROOT/folder).is_dir() and path not in sys.path:
            sys.path.append(path)


def envelope(payload,name):
    data=json.loads(payload) if payload.lstrip().startswith("{") else {"prompt":payload}
    if not isinstance(data,dict) or not isinstance(data.get("prompt"),str):
        raise ValueError("Expected a prompt string.")
    prompt=data["prompt"].strip()
    if not prompt or len(prompt)>640:
        raise ValueError("Use an instruction between 1 and 640 characters.")
    topic=re.search(r"\b(?:on|to)\s+(?:the\s+)?(?:MQTT\s+)?topic\s+[\x22']?([\w/.-]+)",prompt,re.I)
    msg=re.search(r'\bmessage\s+[\x22\u201c]([^\x22\u201d]+)[\x22\u201d]',prompt,re.I)
    default_ack="I am done" if re.search(r"\b(done|finished)\b",prompt,re.I) else None
    reply_to=data.get("reply_to",topic.group(1).rstrip(".") if topic else name)  # "on topic codrin." ends a sentence
    if not isinstance(reply_to,str) or not re.fullmatch(r"[\w/.-]{1,120}",reply_to):
        raise ValueError("Invalid MQTT reply topic.")
    ack=data.get("done_message",msg.group(1) if msg else default_ack)
    if ack is not None and (not isinstance(ack,str) or len(ack)>200):
        raise ValueError("Invalid acknowledgement.")
    return prompt,reply_to,ack


def matrix_text(prompt):
    if not re.search(r"\b(?:LED\s+)?matrix\b",prompt,re.I):
        return None
    match=re.search(r'\b(?:type|write|display|show|print)\s+[\x22\u201c]([^\x22\u201d]{1,48})[\x22\u201d]',prompt,re.I)
    if not match:
        match=re.search(r"\b(?:type|write|display|show|print)\s+([\w!?-]{1,16})\s+on\b",prompt,re.I)
    return match.group(1) if match else None


def display(text,mode):
    if mode=="bridge":
        from arduino.app_utils import Bridge
        if not Bridge.call("instructor_matrix",text,timeout=max(10,2+.4*len(text))):
            raise RuntimeError("The matrix sketch did not confirm the display operation.")
        return "UNO Q LED matrix"
    if mode=="preview":
        from PIL import Image,ImageDraw,ImageFont
        try:
            font=ImageFont.truetype("DejaVuSans.ttf",8)
        except OSError:
            font=ImageFont.load_default()
        panel=Image.new("1",(13,8))
        pen=ImageDraw.Draw(panel)
        box=pen.textbbox((0,0),text,font=font)
        pen.text((0,-box[1]),text,font=font,fill=1)
        target=ROOT/"runs/matrix-preview.png"
        target.parent.mkdir(exist_ok=True)
        panel.resize((260,160),Image.Resampling.NEAREST).save(target)
        return "13 by 8 matrix preview"
    raise RuntimeError("The selected planner has no matrix driver. Use --matrix bridge on UNO Q.")


class InstructorMQTT(mqtt.Client):
    def _create_socket(self):
        connection = super()._create_socket()
        if self.transport == "websockets":
            # Paho 2.1.0 sets the client mask on MQTT data, but clears it on
            # WebSocket control replies. Strict brokers then close long lessons.
            encode = connection._create_frame
            def masked_frame(opcode, data, do_masking=1):
                return encode(opcode, bytearray(data), do_masking=1)
            connection._create_frame = masked_frame
        return connection


class Service:
    def __init__(self,role,name,broker,video,matrix):
        self.role,self.name,self.video,self.matrix=role,name,video,matrix
        if not re.fullmatch(r"[\w-]+",name):
            raise ValueError("Choose a first name without MQTT separators.")
        self.base="ME193/q/"+name
        self.queue=Queue(maxsize=8)
        self.ready=Event()
        self.answer=Event()
        self.current=None
        self.status={"state":"starting","role":role}
        self.result=None
        self.last_yaw=None
        self.seen={}
        endpoint=urlparse(broker)
        if endpoint.scheme not in ("ws","wss","mqtt"):
            raise ValueError("Use ws, wss, or mqtt.")
        ws=endpoint.scheme in ("ws","wss")
        self.client=InstructorMQTT(mqtt.CallbackAPIVersion.VERSION2,client_id=name+"-"+role+"-"+uuid4().hex[:9],
                               transport="websockets" if ws else "tcp")
        if ws:
            self.client.ws_set_options(path=endpoint.path or "/mqtt")
        if endpoint.scheme=="wss":
            self.client.tls_set()
        self.client.on_connect=self.on_connect
        self.client.on_message=self.on_message
        self.client.on_subscribe=self.on_subscribe
        self.endpoint=(endpoint.hostname,endpoint.port or (443 if endpoint.scheme=="wss" else 80 if ws else 1883))

    def send(self,suffix,data):
        self.client.publish(self.base+"/"+suffix,json.dumps(data),qos=1)

    def on_connect(self,client,userdata,flags,reason,properties):
        if reason.is_failure:
            return
        suffixes=("cmd","status","execution","phase") if self.role=="planner" else ("plan",)
        client.subscribe([(self.base+"/"+s,1) for s in suffixes])

    def on_subscribe(self, client, userdata, mid, reasons, properties):
        if all(not reason.is_failure for reason in reasons):
            self.ready.set()

    def on_message(self,client,userdata,msg):
        suffix=msg.topic.removeprefix(self.base+"/")
        limit = 65536 if suffix == "execution" else 4096
        if msg.retain or len(msg.payload) > limit:
            return
        try:
            text=msg.payload.decode("utf-8").strip()
            if suffix=="status":
                if text.lower() in ("","?","status","/status"):
                    self.send("status",self.status)
            elif suffix=="cmd" and text.lower()=="/status":
                self.send("status",self.status)
            elif suffix in ("phase","execution"):
                data=json.loads(text)
                if self.current and data.get("id")==self.current:
                    if suffix=="phase":
                        self.status={**self.status,"state":str(data.get("state","working"))}
                    else:
                        self.result=data
                        self.answer.set()
            else:
                self.queue.put_nowait(text)
        except Full:
            self.send("reply",{"state":"busy","error":"Command queue is full."})
        except (ValueError,AttributeError):
            self.send("reply",{"state":"error","error":"Malformed MQTT message."})

    def plan(self,payload,model):
        prompt,topic,ack=envelope(payload,self.name)
        if topic in {self.base+"/"+s for s in ("cmd","plan","status","phase","execution")}:
            raise ValueError("Choose a reply topic outside the service control channels.")
        self.current=uuid4().hex
        self.status={"id":self.current,"state":"answering","prompt":prompt}
        self.send("status",self.status)
        plan=model.answer(prompt)
        literal=matrix_text(prompt)
        query_yaw=bool(re.search(r"\b(current|measured|report|read|return|send|your|my|robot.s)\b.{0,25}\byaw\b",prompt,re.I))
        if literal is not None:
            surface=display(literal,self.matrix)
            response={"id":self.current,"state":"done","text":literal,"display":surface}
        elif query_yaw and plan["motion"] in ("stand quietly","gesture along with the spoken explanation") and self.last_yaw is not None:
            response={"id":self.current,"state":"done","yaw_deg":self.last_yaw,"source":"last simulated G1 rollout"}
        elif query_yaw and plan["motion"] in ("stand quietly","gesture along with the spoken explanation"):
            raise ValueError("No simulated yaw measurement is available yet. Run a movement first.")
        else:
            self.answer.clear()
            self.result=None
            self.status["state"]="waiting for simulation"
            self.send("plan",dict(id=self.current,**plan))
            timeout = max(1, int(os.environ.get("INSTRUCTOR_WORKER_TIMEOUT", "600")))
            if not self.answer.wait(timeout):
                raise TimeoutError(f"The simulation worker did not return a result in {timeout} seconds.")
            response=self.result
            if response.get("state")!="done":
                raise RuntimeError(response.get("error","Simulation failed."))
            self.last_yaw=response["metrics"]["heading_change_deg"]
            if query_yaw:
                response["yaw_deg"]=self.last_yaw
        self.send("reply",response)
        self.client.publish(topic,ack if ack is not None else json.dumps(response),qos=1)
        self.status={"state":"idle","last_id":self.current,"last_result":"done"}
        self.send("status",self.status)
        self.current=None

    def simulate(self,text,actor):
        legacy_path()
        from demo import run
        plan=json.loads(text)
        rid=plan["id"]
        if not isinstance(rid,str) or not re.fullmatch(r"[a-f0-9]{32}",rid):
            raise ValueError("Invalid request ID.")
        if rid in self.seen:
            self.send("execution",self.seen[rid])
            return
        try:
            if any(not isinstance(plan.get(k),str) or len(plan[k])>640 for k in ("prompt","reply","motion")):
                raise ValueError("Malformed motion plan.")
            def progress(stage):
                self.send("phase",{"id":rid,"state":stage})
            folder,result=run(actor,plan["prompt"],video=self.video,plan=plan,progress=progress)
            response={k:result[k] for k in ("prompt","reply","motion","metrics","seed")}
            response.update(id=rid,state="done",run=folder.name,source="MuJoCo G1")
        except Exception as exc:
            response={"id":rid,"state":"error","error":str(exc)}
        self.seen[rid]=response
        if len(self.seen)>32:
            del self.seen[next(iter(self.seen))]
        self.send("execution",response)

    def serve(self):
        if self.role=="planner":
            from language.edge_language import EdgeLanguage
            model=EdgeLanguage()
        else:
            legacy_path()
            from engine import MotionSimulator
            model=MotionSimulator()
        self.client.connect(*self.endpoint)
        self.client.loop_start()
        try:
            if not self.ready.wait(12):
                raise ConnectionError("MQTT broker did not confirm the connection.")
            self.status={"state":"idle","role":self.role}
            print(self.role+" connected",flush=True)
            while True:
                payload=self.queue.get()
                try:
                    if self.role=="planner":
                        self.plan(payload,model)
                    else:
                        self.simulate(payload,model)
                except Exception as exc:
                    self.status={"state":"error","id":self.current,"error":str(exc)}
                    self.send("reply",self.status)
                    self.send("status",self.status)
                    self.current=None
        finally:
            self.client.disconnect()
            self.client.loop_stop()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role",choices=["planner","worker"])
    ap.add_argument("--name",default="codrin")
    ap.add_argument("--broker",default=DEFAULT_BROKER)
    ap.add_argument("--no-video",action="store_true")
    ap.add_argument("--matrix",choices=["off","bridge","preview"],default="off")
    args=ap.parse_args()
    Service(args.role,args.name,args.broker,not args.no_video,args.matrix).serve()

