"""Export the released GELINA text encoder and one cached AR step to portable ONNX.
The original sampling pattern is 15 speech steps per gesture step. The gesture
embedding is exposed before the human-pose decoder for the SONIC head experiment.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from action_head.weights import state_dict

BASE=Path("assets/backbone-trials")
CHECK=BASE/"gelina/checkpoints"
OUT=BASE/"gelina-arm"


class Weights(nn.Module):
    def __init__(self,state):
        super().__init__()
        for name,t in state.items():
            self.register_buffer(name.removeprefix("model.").replace(".","__"),t.float())
    def w(self,k):
        return getattr(self,k.replace(".","__"))
    def linear(self,x,k):
        return F.linear(x,self.w(k+".weight"),getattr(self,(k+".bias").replace(".","__"),None))
    def norm(self,x,k):
        return F.layer_norm(x,(1024,),self.w(k+".weight"),self.w(k+".bias"),eps=1e-5)
    def mlp(self,x,k):
        a,b=self.linear(self.norm(x,k+"norm2"),k+"cmix.p_in").chunk(2,-1)
        return x+self.linear(F.silu(a)*b,k+"cmix.p_out")


class Text(Weights):
    def forward(self,ids):
        x=F.embedding(ids,self.w("txt_embed.weight"))
        for i in range(6):
            k=f"txt_encoder.sa.{i}."
            q,k1,v=self.linear(self.norm(x,k+"norm1"),k+"tmix.qkv").chunk(3,-1)
            def heads(y):return y.reshape(-1,4,256).transpose(0,1)
            freq=self.w(k+"tmix.rotary.freqs")
            ang=torch.arange(x.shape[0],device=x.device)[:,None]*freq[None,:]
            def rotate(y):
                a=y[...,:128].reshape(4,-1,64,2)
                u,v=a.unbind(-1)
                rot=torch.stack((u*ang.cos()-v*ang.sin(),v*ang.cos()+u*ang.sin()),-1).flatten(-2)
                return torch.cat((rot,y[...,128:]),-1)
            attention=(rotate(heads(q))@rotate(heads(k1)).transpose(-1,-2)/16).softmax(-1)
            x=self.mlp(x+(attention@heads(v)).transpose(0,1).reshape(-1,1024),k)
        k="attentive_rnn.cross_att."
        key=self.norm(self.linear(x,k+"k"),k+"ln_k")
        value=self.norm(self.linear(x,k+"v"),k+"ln_v")
        pos=self.w(k+"pos_embed.embed.weight")[:x.shape[0]]
        pos=F.conv1d(pos.T.unsqueeze(0),self.w(k+"pos_embed.dw_conv.weight"),
                     self.w(k+"pos_embed.dw_conv.bias"),padding=15,groups=1024).squeeze(0).T
        return key,value,pos


class Decode(Weights):
    def step_layer(self,x,p,cache,conv):
        z=self.norm(x,p+"norm1"); k=p+"tmix."
        projected=torch.cat([self.linear(z,k+name+"_proj") for name in ("q","k","v")],-1)
        window=torch.cat((conv[:,1:],projected.reshape(2048,1)),1)
        out=[];offset=0
        for name,n in zip(("q","k","v"),(512,512,1024)):
            w=self.w(k+name+"_conv1d.weight").squeeze(1);b=self.w(k+name+"_conv1d.bias")
            out.append(F.silu((window[offset:offset+n]*w).sum(-1)+b))
            offset+=n
        q,key,v=[y.reshape(8,-1) for y in out]
        decay=(F.logsigmoid(self.linear(self.linear(z,k+"gk_proj.0"),k+"gk_proj.1"))/16).exp().reshape(8,64,1)
        state=cache*decay+key[:,:,None]*v[:,None,:]
        o=((q/8)[:,None,:]@state).squeeze(1)
        o=o*torch.rsqrt(o.square().mean(-1,keepdim=True)+1e-5)*self.w(k+"g_norm_swish_gate.weight")
        x=x+self.linear(o.flatten()*F.silu(self.linear(z,k+"g_proj")),k+"o_proj")
        return self.mlp(x,p),state,window

    def forward(self,embedding,keys,values,position,cache,conv):
        x=embedding; states=[];histories=[]
        for i in range(6):
            x,s,c=self.step_layer(x,f"attentive_rnn.encoder.{i}.",cache[i],conv[i]);states.append(s);histories.append(c)
        p="attentive_rnn.cross_att."
        q=self.norm(self.linear(x,p+"q"),p+"ln_q")
        z=(keys@q/32).softmax(0)@position
        z,s,c=self.step_layer(z,p+"pos_net.",cache[6],conv[6]);states.append(s);histories.append(c)
        x=x+(position@z/32).softmax(0)@values
        for i in range(6):
            x,s,c=self.step_layer(x,f"attentive_rnn.decoder.{i}.",cache[i+7],conv[i+7]);states.append(s);histories.append(c)
        return (x,self.w("logits_head_speech.model.weight")[0]@x,
                self.w("logits_head_motion.model.weight")[0]@x,torch.stack(states),torch.stack(histories))


def audio_export():
    import yaml
    sys.path.insert(0,str((BASE/"gelina-src/external/WavTokenizer").resolve()))
    from types import ModuleType
    package=ModuleType("decoder");package.__path__=[str((BASE/"gelina-src/external/WavTokenizer/decoder").resolve())]
    sys.modules["decoder"]=package
    from decoder.models import VocosBackbone
    d=CHECK/"wavtokenizer"
    args=yaml.safe_load(next(d.glob("*.yaml")).read_text())["model"]["init_args"]
    weights=state_dict(next(d.glob("*.ckpt")))
    class Spectrum(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("book",weights["feature_extractor.encodec.quantizer.vq.layers.0._codebook.embed"])
            self.backbone=VocosBackbone(**args["backbone"]["init_args"]).eval()
            self.backbone.load_state_dict({k[9:]:v for k,v in weights.items() if k.startswith("backbone.")})
            self.head=nn.Linear(768,1282)
            self.head.load_state_dict({k[9:]:v for k,v in weights.items() if k.startswith('head.out.')})
        def forward(self,ids):
            f=F.embedding(ids,self.book).T[None]
            x=self.backbone(f,bandwidth_id=torch.zeros(1,dtype=torch.long))
            return self.head(x)[0]
    torch.onnx.export(Spectrum().eval(),(torch.zeros(60,dtype=torch.long),),str(OUT/"wave.onnx"),
              opset_version=17,input_names=["ids"],output_names=["spectrum"],dynamic_axes={"ids":{0:"time"},"spectrum":{0:"time"}})


def main():
    from onnxruntime.quantization import quantize_dynamic,QuantType
    OUT.mkdir(exist_ok=True)
    state=state_dict(next(CHECK.glob("gelina_beat*")))
    torch.set_num_threads(3)
    for name,model,args,names,outputs,dynamic in [
       ("text",Text(state),(torch.zeros(20,dtype=torch.long),),["ids"],["keys","values","position"],{n:{0:"words"} for n in ("ids","keys","values","position")}),
       ("step",Decode(state),(torch.zeros(1024),*(torch.zeros(20,1024) for _ in range(3)),torch.zeros(13,8,64,128),torch.zeros(13,2048,4)),
        ["embedding","keys","values","position","cache","conv"],["hidden","speech_logits","motion_logits","next_cache","next_conv"],{n:{0:"words"} for n in ("keys","values","position")})]:
        path=OUT/(name+".onnx")
        if not path.exists():
            torch.onnx.export(model.eval(),args,str(path),opset_version=17,input_names=names,output_names=outputs,dynamic_axes=dynamic)
        if not (OUT/(name+"-int8.onnx")).exists():
            quantize_dynamic(path,OUT/(name+"-int8.onnx"),weight_type=QuantType.QInt8,op_types_to_quantize=["MatMul","Gemm"])
        print("exported",name,flush=True)
    np.savez(OUT/"embeddings.npz",speech=state["model.rvq_embed_speech.weight"][0].numpy().astype("f2"),
             motion=state["model.rvq_embed_motion.weight"][0].numpy().astype("f2"))
    if not (OUT/"wave.onnx").exists():audio_export()


if __name__=="__main__":
    main()

