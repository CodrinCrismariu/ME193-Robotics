"""Export the trained four-frame co-speech policy for ONNX Runtime on the Uno Q."""
from pathlib import Path
import numpy as np
import torch
from motion.block_motion import BlockMotion,PAST,BLOCK,CHANNELS,FEATURES
from head_display.export_motion import Stage


def export_quiet_encoder(out, joints=17):
    # Fold stationary reference velocities and the upright root
    # orientation into the pretrained G1 encoder's first affine layer.
    from training.prepare_motion import BatchEncoder
    from motion.sonic import REST,g1_observations
    encoder=BatchEncoder()
    def inputs(upper):
        q=REST.copy()
        q[-joints:]=upper
        obs=g1_observations(q[None],np.array([[1.,0,0,0]]),[0])
        return np.concatenate((obs[:,4:584].reshape(10,58),obs[:,601:661].reshape(10,6)),axis=1).ravel()
    base=inputs(np.zeros(joints))
    basis=np.stack([inputs(v)-base for v in np.eye(joints)])
    net=encoder.net
    original=net[0]
    small=torch.nn.Linear(joints,original.out_features)
    with torch.no_grad():
        small.weight.copy_(original.weight@torch.from_numpy(basis).T)
        small.bias.copy_(original(torch.from_numpy(base)))
    net[0]=small
    class QuietEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__();self.net=net
        def forward(self,pose):
            bias,scale,offset,den=encoder.params
            return torch.round(torch.tanh(self.net(pose)+bias)*scale-offset)/den
    torch.onnx.export(QuietEncoder().eval(),torch.zeros(4,joints),out/"block-pose.onnx",
                      input_names=["pose"],output_names=["tokens"],opset_version=17,
                      dynamic_axes={"pose":{0:"frames"},"tokens":{0:"frames"}})


def export(checkpoint,out):
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    channels=state.get("channels",CHANNELS)
    net=BlockMotion(state["width"],channels).eval()
    net.load_state_dict(state["weights"])
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    context=Stage("heads",net)
    torch.onnx.export(context,(torch.zeros(1,PAST+BLOCK,FEATURES),torch.zeros(1,PAST,channels)),
                      out/"block-cond.onnx",input_names=["features","history"],output_names=["condition","continuation","activity"],opset_version=17)
    torch.onnx.export(net,(torch.zeros(1,BLOCK,channels),torch.ones(1),torch.zeros(1,net.width)),
                      out/"block-velocity.onnx",input_names=["noisy","time","condition"],output_names=["out"],opset_version=17)
    np.savez(out/"block-scales.npz",mean=net.mean.numpy(),scale=net.scale.numpy())
    export_quiet_encoder(out,channels-64)
    print(state["parameters"],state["step"],state["validation"])


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint",type=Path);ap.add_argument("output",type=Path)
    args=ap.parse_args();export(args.checkpoint,args.output)

