"""Export both trained motion generators for CPU-only inference on the Uno Q."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from motion.action_diffusion import ActionDiffusion
from motion.cospeech import SpeechMotion


class Stage(nn.Module):
    def __init__(self, method, net):
        super().__init__()
        self.method = method
        self.net = net

    def forward(self, *args):
        return getattr(self.net, self.method)(*args)


def export(net, method, args, names, output, dynamic):
    torch.onnx.export(Stage(method, net).eval(), args, output, opset_version=17,
                      input_names=names, output_names=["out"], dynamic_axes=dynamic)


def main(out):
    root = Path(__file__).resolve().parents[1]
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    speech = SpeechMotion.load(root/"checkpoints/cospeech.pt")
    action = ActionDiffusion.load(root/"checkpoints/motion.pt")
    width, knots = action.config["width"], action.config["steps"]
    sw = speech.config["width"]
    export(speech, "condition", (torch.zeros(1, 32, 394),), ["features"], out/"speech-cond.onnx",
           {"features": {1: "frames"}, "out": {1: "frames"}})
    export(speech, "velocity", (torch.zeros(2,32,81), torch.ones(2), torch.zeros(2,32,sw)),
           ["x","t","condition"], out/"speech-velocity.onnx",
           {k:{1:"frames"} for k in ("x","condition","out")})
    export(action, "condition", (torch.ones(1,8,dtype=torch.long),), ["ids"], out/"action-cond.onnx",
           {"ids":{1:"words"}})
    export(action, "denoise", (torch.zeros(1,knots,64),torch.ones(1),torch.zeros(1,width)),
           ["x","t","condition"], out/"action-denoise.onnx", {})
    np.savez(out/"scales.npz", sm=speech.mean.numpy(), ss=speech.scale.numpy(),
             am=action.mean.numpy(), ac=action.scale.numpy(), knots=knots)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)
