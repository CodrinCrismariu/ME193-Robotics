"""Fit state-conditioned quiet hold/settle and export a folded static G1 anchor."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx.numpy_helper import to_array
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from professor_action.quiet_brake_rollouts import NAMES, features
from sonic import ASSETS, REST
from sonic_reference import JOINT_ORDER


def ort_session(path):
    options=ort.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    return ort.InferenceSession(str(path),options,providers=["CPUExecutionProvider"])


class StaticAnchor(nn.Module):
    def __init__(self,encoder_file,support,joint_limits):
        super().__init__()
        graph=onnx.load(encoder_file).graph
        layers=[]
        weights={v.name:to_array(v) for v in graph.initializer}
        for i in (0,2,4,6,8):
            stem=f"module.encoders.g1.module.{i}"
            weight=weights[stem+".weight"]
            if i==0:
                # The native pack reshapes all angles then all velocities into ten
                # chunks of 58. Rotation columns are interleaved after that reshape.
                chunks=weight.reshape(weight.shape[0],10,64)
                motion=chunks[:,:,:58].reshape(weight.shape[0],580)
                angle_weights=motion[:,:290].reshape(weight.shape[0],10,29).sum(1)
                rotation_weights=chunks[:,:,58:].sum(1)
                weight=np.concatenate((angle_weights,rotation_weights),axis=1)
            layer=nn.Linear(weight.shape[1],weight.shape[0])
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(weight.copy()))
                layer.bias.copy_(torch.from_numpy(weights[stem+".bias"].copy()))
            layers.append(layer)
            if i!=8:
                layers.append(nn.SiLU())
        self.net=nn.Sequential(*layers)
        self.register_buffer("rest",torch.as_tensor(REST,dtype=torch.float32))
        self.register_buffer("body_order",torch.as_tensor(JOINT_ORDER))
        self.register_buffer("lo",torch.as_tensor(joint_limits[:,0].copy()))
        self.register_buffer("hi",torch.as_tensor(joint_limits[:,1].copy()))
        self.register_buffer("support",torch.tensor([support]*12+[1.]*17))
        self.register_buffer("forward_axis",torch.tensor([[1.,0,0]]))
        parts={nod.name:float(to_array(nod.attribute[0].t).reshape(-1)[0])
               for nod in graph.node if nod.name in {f"/quantizer/Constant_{i}" for i in (1,2,3,4)}}
        self.quantizer=tuple(parts[f"/quantizer/Constant_{i}"] for i in (1,2,3,4))

    def forward(self,body):
        pose=(self.rest+self.support*(body[:,:29]-self.rest)).clamp(self.lo,self.hi)
        up=F.normalize(-body[:,58:61],dim=1,eps=1e-6)
        axis=F.normalize(self.forward_axis-up[:,:1]*up,dim=1,eps=1e-6)
        ux,uy,uz=up.unbind(1)
        ax,ay,az=axis.unbind(1)
        side=torch.stack((uy*az-uz*ay,uz*ax-ux*az,ux*ay-uy*ax),dim=1)
        rotation=torch.stack((axis,side),dim=-1).flatten(1)
        x=torch.cat((pose.index_select(1,self.body_order),rotation),dim=1)
        bias,scale,offset,den=self.quantizer
        return (torch.tanh(self.net(x)+bias)*scale-offset).round()/den


class QuietBrake(nn.Module):
    def __init__(self,rest,mean,scale):
        super().__init__()
        self.register_buffer("rest",rest)
        self.register_buffer("mean",mean)
        self.register_buffer("scale",scale)
        self.register_buffer("distance",torch.arange(1,5,dtype=torch.float32)[None,:,None]*.0625)
        self.body=nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.net=nn.Sequential(nn.Linear(32+64*3+1,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))

    def forward(self,body,previous,velocity,proposal,quiet_age,available):
        frozen=proposal[:,0]
        age=quiet_age.clamp(0,4)
        physical=self.body(((body-self.mean)/self.scale).clamp(-7,7))
        intent=self.net(torch.cat((physical,previous-self.rest,velocity,frozen-self.rest,age),dim=1))
        strength=torch.sigmoid(intent)*available
        target=self.rest+(frozen-self.rest)*strength
        before=self.rest+(previous-self.rest)*available
        delta=target-before
        refs=(before[:,None]+delta[:,None].clamp(-self.distance,self.distance)).clamp(-1,15/16)
        grid=(refs*16).round()/16
        if self.training:
            return refs+(grid-refs).detach(),intent
        return grid


def inputs(folder,split,device):
    with np.load(folder/("transitions-"+split+".npz"),allow_pickle=False) as data:
        return tuple(torch.as_tensor(data[name],device=device,dtype=torch.float32) for name in (*NAMES,"target","hold"))


@torch.inference_mode()
def compare(model,data):
    frames=model(*data[:6])
    target=data[6]
    mae=(frames-target).abs().mean()
    steady=data[4].reshape(-1)>=1.5
    onset=data[4].reshape(-1)<.48
    return dict(objective=float(mae),onset_mae=float((frames[onset]-target[onset]).abs().mean()),
                late_mae=float((frames[steady]-target[steady]).abs().mean()))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(args):
    torch.manual_seed(904)
    torch.set_num_threads(3)
    device=torch.device(args.device)
    fit=inputs(args.out,"train",device)
    dev=inputs(args.out,"development",device)
    rest=np.load(args.reference/"listening-rest.npy",allow_pickle=False)
    model=QuietBrake(torch.from_numpy(rest),fit[0].mean(0),fit[0].std(0).clamp_min(.04)).to(device)
    if args.export_existing:
        progression = {}
        for line in args.export_existing.read_text().splitlines():
            if line.startswith("Dev "):
                _, step, value = line.strip().split(" ",2)
                progression[step]=ast.literal_eval(value)
        step=int(min(progression,key=lambda step: progression[step]["objective"]+.35*progression[step]["onset_mae"]))
        state=torch.load(args.out/"listening-stop.pt",map_location="cpu",weights_only=True)
    else:
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.012)
        onset=torch.nonzero(fit[4].flatten()<.48,as_tuple=True)[0]
        progression={}
        winner=None
        for i in range(1,1401):
            model.train()
            common=torch.randint(len(fit[0]),(64,),device=device)
            near=onset[torch.randint(len(onset),(64,),device=device)]
            idx=torch.cat((common,near))
            batch=tuple(t[idx] for t in fit)
            frames,hold=model(*batch[:6])
            error=F.smooth_l1_loss(frames,batch[6],beta=.06)
            delta=frames.diff(dim=1,prepend=batch[1][:,None])
            actual=batch[6].diff(dim=1,prepend=batch[1][:,None])
            error=error+.15*F.l1_loss(delta,actual)+.045*F.binary_cross_entropy_with_logits(hold.flatten(),batch[7])
            opt.zero_grad()
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
            opt.step()
            if i in (200,400,700,1000,1400):
                model.eval()
                score=compare(model,dev)
                progression[str(i)]=score
                print("Dev",i,score,flush=True)
                rank=score["objective"]+.35*score["onset_mae"]
                if winner is None or rank<winner[0]:
                    winner=(rank,i,{k:t.detach().cpu().clone() for k,t in model.state_dict().items()})
            if i==700:
                for group in opt.param_groups:
                    group["lr"]*=.4
        _,step,state=winner
        torch.save(state,args.out/"listening-stop.pt")
    model=model.cpu().eval()
    model.load_state_dict(state)
    dest=args.out/"listening-stop.onnx"
    probes=[t[:32].cpu() for t in dev[:6]]
    torch.onnx.export(model,tuple(x[:1] for x in probes),str(dest),dynamo=False,
                      opset_version=17,input_names=list(NAMES),output_names=["frames"])
    adapter=ort_session(dest)
    with torch.inference_mode():
        expected=model(*probes).numpy()
    actual=np.concatenate([adapter.run(["frames"],{k:v[i:i+1].numpy() for k,v in zip(NAMES,probes)})[0]
                           for i in range(len(expected))])
    stop_error=float(np.max(np.abs(actual-expected)))
    if stop_error>1/16+1e-6 or not np.array_equal(actual*16,np.rint(actual*16)):
        raise ValueError("Quiet-stop export is invalid")
    # Validate the static pruning against the canonical native graph, not its own tensor copy.
    config_path=args.out/"anchor-config.json"
    config=json.loads(config_path.read_text())
    support=config["support_blend"]
    with np.load(args.geometry,allow_pickle=False) as g:
        limits=g["limits"].astype("f4")+np.array([.005,-.005],dtype="f4")
    anchor=StaticAnchor(ASSETS/"model_encoder.onnx",support,limits).eval()
    anchor_path=args.out/"listening-anchor.onnx"
    torch.onnx.export(anchor,(probes[0][:1],),str(anchor_path),
                      dynamo=False,opset_version=17,input_names=["body"],output_names=["anchor"])
    anchor_ort=ort_session(anchor_path)
    full=ort_session(ASSETS/"model_encoder.onnx")
    equality=[]
    for body in dev[0][::max(1,len(dev[0])//64)].cpu().numpy():
        expected=full.run(["encoded_tokens"],{"obs_dict":features(body,support,limits)})[0]
        actual=anchor_ort.run(["anchor"],{"body":body[None]})[0]
        difference=np.abs(expected-actual)
        if not np.array_equal(actual*16,np.rint(actual*16)) or difference.max()>1/16+1e-6:
            raise ValueError("Folded anchor differs by more than one native bin")
        equality.extend(difference.reshape(-1).tolist())
    np.save(args.out/"listening-rest.npy",rest)
    config.update(anchor_sha256=sha(anchor_path),stop_sha256=sha(dest),
                  anchor_bytes=anchor_path.stat().st_size,stop_bytes=dest.stat().st_size,
                  anchor_onnx_development_comparisons=len(equality)//64,
                  anchor_exact_token_fraction=float(np.mean(np.array(equality)==0)),
                  anchor_max_native_difference=float(np.max(equality)),
                  stop_onnx_max_native_difference=stop_error,
                  rest_sha256=sha(args.out/"listening-rest.npy"))
    config_path.write_text(json.dumps(config,indent=2))
    info=dict(steps=1400,chosen_step=step,transition_parameters=sum(v.numel() for v in model.parameters()),
              train=len(fit[0]),dev=len(dev[0]),development=progression,**config)
    (args.out/"training.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("out","reference","geometry"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--export-existing",type=Path,help="Export the chosen state from a completed fitting log")
    train(p.parse_args())

