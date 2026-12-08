"""Train and export a state-conditioned continuous whole-body G1 generator."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from head_display.proprioception import state
from head_display.trajectory import BLOCKS, FRAMES, BLOCK, FEATURES


class Model(nn.Module):
    def __init__(self, rest, phase=False):
        super().__init__()
        self.register_buffer("rest", torch.as_tensor(rest, dtype=torch.float32).view(1,1,29))
        self.register_buffer("seconds", (torch.arange(FRAMES)+1).float().view(1,FRAMES,1)/50)
        self.position = nn.Parameter(torch.zeros(1,BLOCKS,96))
        self.acoustic = nn.Linear(FEATURES+2,96)
        self.phase = phase
        self.condition = nn.Sequential(nn.Linear(64+384+3+int(phase),160),nn.SiLU(),nn.Linear(160,96))
        self.temporal = nn.Sequential(nn.Conv1d(96,128,5,padding=2),nn.SiLU(),
                                      nn.Conv1d(128,128,5,padding=2),nn.SiLU())
        self.out = nn.Linear(128,34)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, body, speech, instruction, voiced, cue, status):
        q = body[:,:29].unsqueeze(1)
        dq = body[:,29:58].unsqueeze(1)
        observed = torch.cat((body[:,:29],body[:,29:58].clamp(-12,12)*.15,body[:,58:]),dim=-1)
        context = self.condition(torch.cat((observed,instruction*8,status),-1))
        attention = self.acoustic(torch.cat((speech,voiced[...,None],cue[...,None]),-1))
        features = (attention+context[:,None]+self.position).transpose(1,2)
        knots = self.out(self.temporal(features).transpose(1,2))
        frames = F.interpolate(knots.transpose(1,2), size=FRAMES, mode="linear", align_corners=False).transpose(1,2)
        progress = (self.seconds/.24).clamp_max(1)
        ease = progress.square()*(3-2*progress)
        baseline = q + dq.clamp(-5,5)*self.seconds*torch.exp(-7*self.seconds)
        joints = baseline+(self.rest + frames[:,:,:29]-baseline)*ease
        return torch.cat((joints, .6*torch.tanh(frames[:,:,29:32])*ease,
                          torch.sigmoid(frames[:,:,32:34])),dim=-1)


def load(root):
    groups = {"train":[], "development":[], "test":[]}
    for path in sorted(root.glob("*.npz")):
        with np.load(path,allow_pickle=False) as source:
            if "joints" not in source:
                continue
            clip = {name:source[name] for name in source.files}
        joints = np.asarray(clip["joints"],"f4")
        count = len(joints)
        if count < FRAMES+3:
            continue
        rotation = np.asarray(clip["root_wxyz"],"f4")
        features = np.asarray(clip["features"],"f4")
        if joints.shape!=(count,29) or rotation.shape!=(count,4) or features.shape!=(count,FEATURES):
            raise ValueError(f"Invalid trajectory dimensions in {path.name}")
        rot = Rotation.from_quat(rotation[:,[1,2,3,0]])
        dq = np.diff(joints,axis=0,prepend=joints[:1])*50
        angular = np.vstack((np.zeros((1,3)),(rot[:-1].inv()*rot[1:]).as_rotvec()*50))
        training = state(joints,dq,rotation,angular)
        support = np.asarray(clip.get("support",np.full((count,2),.5)),"f4").reshape(count,2)
        active = np.asarray(clip.get("active",(features[:,392]>.5)|(features[:,384]>.02)),"f4").reshape(count)
        cue = np.asarray(clip.get("event",np.zeros(count)),"f4").reshape(count)
        description = np.asarray(clip.get("prompt",np.zeros(384)),"f4").reshape(384)
        onset = min(count-2,max(0,int(clip.get("command_start",0))))
        begin = max(0,onset-FRAMES)
        end = min(count,int(clip.get("command_stop",count)))
        ending = np.asarray(clip.get("ending",np.zeros(count,bool))).reshape(count)
        arrays = (joints,training,features,support,active,cue,description,ending)
        if not all(np.isfinite(item).all() for item in arrays):
            raise ValueError(f"Nonfinite trajectory in {path.name}")
        split = str(clip["split"])
        if split == "val":
            split = "development"
        groups[split].append((path.stem,arrays,rot,begin,end,onset))
    if not groups["train"]:
        raise ValueError("No training trajectories")
    return groups


def batch(clips, count, rng, device, perturb, phase=False):
    inputs, targets, masks = [], [], []
    sources = [[],[]]
    for clip in clips:
        sources[int(bool(clip[1][6].any()))].append(clip)
    for _ in range(count):
        pool = sources[int(rng.random()<.45)]
        if not pool:
            pool = clips
        _, (joints,body,speech,support,active,cue,description,ending), rot, begin,end,onset = pool[rng.integers(len(pool))]
        boundary = np.flatnonzero(np.diff(active.astype(bool)))+1
        described = bool(description.any())
        silent = phase and described and perturb and rng.random()<.40
        if phase and described and rng.random()<.68:
            start = int(np.clip(onset+rng.integers(-36,max(1,end-onset)),1,len(joints)-2))
        elif len(boundary) and rng.random()<.35:
            start = int(np.clip(rng.choice(boundary)-rng.integers(0,35),1,len(joints)-2))
        else:
            start = int(rng.integers(1,len(joints)-1))
        horizon = start+np.arange(1,FRAMES+1)
        target_frames = np.minimum(horizon,len(joints)-1)
        current = start+np.arange(BLOCKS)*BLOCK
        blocks = np.minimum(current[:,None]+np.arange(BLOCK),len(joints)-1)
        features = speech[blocks[:,0]].copy()
        voiced = active[blocks].max(axis=1)
        event = cue[blocks].max(axis=1)
        if phase and described:
            epoch = onset
            if not silent:
                path = joints[onset:end,:]-joints[max(0,onset-1),:]
                if len(path):
                    epoch += int(np.argmax(np.linalg.norm(path[:,12:],axis=1)))
            event = ((current<=epoch)&(epoch<current+BLOCK)).astype("f4")
            if silent:
                features.fill(0)
                voiced.fill(0)
        features[current>=len(joints)] = 0
        voiced[current>=len(joints)] = 0
        event[current>=len(joints)] = 0
        # Randomly end the committed look-ahead to match streaming playback.
        if perturb and rng.random()<.40:
            limit = rng.integers(2,BLOCKS+1)
            features[limit:] = 0
            voiced[limit:] = 0
            event[limit:] = 0
        measured = body[start].copy()
        if perturb:
            measured[:29] += rng.normal(0,.012,29)
            measured[29:58] += rng.normal(0,.10,29)
        prompt = description if begin <= start < end and not ending[start] else np.zeros(384,"f4")
        observed_support = support[start] if not perturb or rng.random()<.5 else [.5,.5]
        status = np.r_[float(ending[start]),observed_support].astype("f4")
        if phase:
            progress = float(np.clip((start-epoch)/50,-2,8)) if prompt.any() else 0.
            status = np.r_[status,np.float32(progress)]
        rotation = (rot[start].inv()*rot[target_frames]).as_rotvec()
        expected = np.column_stack((joints[target_frames],rotation,support[target_frames]))
        inputs.append((measured,features,prompt,voiced,event,status))
        targets.append(expected)
        masks.append(horizon<len(joints))
    def tensor(rows):
        return torch.as_tensor(np.array(rows), dtype=torch.float32,device=device)
    return [tensor(x) for x in zip(*inputs)],tensor(targets),tensor(masks)


def loss(net, values):
    inputs,target,mask = values
    predicted = net(*inputs)
    valid = mask[...,None]
    pose_error = F.smooth_l1_loss(predicted[:,:,:32],target[:,:,:32],beta=.08,reduction="none")
    if net.phase:
        command = inputs[2].abs().sum(1)>0
        travel = (target[:,:,:29]-inputs[0][:,None,:29]).abs()
        weights = (1+2*travel.clamp(0,1)*command[:,None,None])
        pose_error = pose_error*torch.cat((weights,torch.ones_like(pose_error[:,:,29:])),dim=2)
    distance = (pose_error*valid).sum()/(valid.sum().clamp_min(1)*32)
    velocity = predicted[:,:,:29].diff(dim=1)-target[:,:,:29].diff(dim=1)
    speed = (velocity.abs()*valid[:,1:]).sum()/(valid[:,1:].sum().clamp_min(1)*29)
    feet = F.binary_cross_entropy(predicted[:,:,32:], target[:,:,32:].clamp(0,1), reduction="none")
    contact = (feet*valid).sum()/(valid.sum().clamp_min(1)*2)
    return distance + 1.8*speed + .012*contact


def run(a):
    import mujoco
    from sonic import ASSETS, REST
    torch.set_num_threads(a.threads)
    torch.manual_seed(193)
    rng = np.random.default_rng(193)
    clips = load(a.data)
    model = Model(REST,phase=a.phase).to(a.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0015)
    for i in range(a.steps):
        value = loss(model,batch(clips["train"],a.batch,rng,a.device,True,a.phase))
        opt.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
        opt.step()
        if i%200==0 or i+1==a.steps:
            print(i+1,round(value.item(),5),flush=True)
    model.eval()
    evaluation = {}
    for key,pool in clips.items():
        if not pool:
            continue
        with torch.no_grad():
            evaluation[key] = {
                "clips":len(pool),
                "loss":float(np.mean([loss(model,batch(pool,a.batch,rng,a.device,False,a.phase)).item() for _ in range(12)]))}
    robot = mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    a.out.mkdir(parents=True,exist_ok=True)
    np.savez(a.out/"trajectory.npz",rest=REST.astype("f4"),limits=robot.jnt_range[1:].astype("f4"))
    example,_,_ = batch(clips["train"],1,rng,"cpu",False,a.phase)
    model.cpu()
    torch.save(model.state_dict(),a.out/"trajectory.pt")
    options = {"dynamo":False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(model,tuple(example),str(a.out/"trajectory.onnx"),opset_version=17,**options,
                      input_names=["body","speech","instruction","voiced","cue","status"],
                      output_names=["trajectory"])
    from head_display.trajectory import TrajectoryPolicy
    runtime = TrajectoryPolicy(a.out)
    observed = runtime.net.run(None,{key:value.numpy() for key,value in zip(
        ["body","speech","instruction","voiced","cue","status"],example)})[0]
    with torch.no_grad():
        np.testing.assert_allclose(observed,model(*example).numpy(),rtol=2e-5,atol=5e-6)
    report=dict(parameters=sum(p.numel() for p in model.parameters()),steps=a.steps,phase=a.phase,
                conditioned_action_training=any(row[1][6].any() for row in clips["train"]),
                model_sha256=hashlib.sha256((a.out/"trajectory.onnx").read_bytes()).hexdigest(),
                samples=evaluation,split={group:[x[0] for x in pool] for group,pool in clips.items()})
    (a.out/"training.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--steps",type=int,default=2400)
    parser.add_argument("--batch",type=int,default=48)
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--phase",action="store_true",help="Train with elapsed cue timing and silent command examples")
    run(parser.parse_args())
