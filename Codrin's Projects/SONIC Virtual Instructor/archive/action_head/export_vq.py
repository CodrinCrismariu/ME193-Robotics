"""Export the publisher's GLM speech tokenizer in CPU-compatible quantized stages."""
import os
os.environ["USE_TF"]="0"
os.environ["USE_FLAX"]="0"
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from onnxruntime.quantization import QuantType,quantize_dynamic
from action_head.vibes_codec import TRIALS
sys.path[:0]=[str(TRIALS/p) for p in ('hf44','codec-py','glm-src')]
from transformers import WhisperFeatureExtractor
from speech_tokenizer.modeling_whisper import WhisperVQEncoder


def export():
    torch.set_num_threads(3)
    out=TRIALS/'vq-onnx';out.mkdir(exist_ok=True)
    encoder=WhisperVQEncoder.from_pretrained(TRIALS/'glm-codec',attn_implementation='eager').eval()
    class Front(nn.Module):
        def __init__(self):
            super().__init__();self.conv1=encoder.conv1;self.conv2=encoder.conv2
            self.pos=encoder.embed_positions
        def forward(self,mel):
            h=F.gelu(self.conv2(F.gelu(self.conv1(mel)))).transpose(1,2)
            return h+self.pos.weight[:h.size(1)]
    torch.onnx.export(Front().eval(),torch.zeros(1,128,120),out/'front.onnx',opset_version=17,
            input_names=['mel'],output_names=['values'],dynamic_axes={'mel':{2:'mel_frames'},'values':{1:'frames'}})
    class Layers(nn.Module):
        def __init__(self,i):
            super().__init__();self.layers=encoder.layers[i:i+2]
        def forward(self,values,mask):
            for layer in self.layers:values=layer(values,mask,layer_head_mask=None)[0]
            return values
    for i in range(0,16,2):
        dest=out/f'layers-{i}.onnx'
        if dest.exists():continue
        unquantized=out/'pair.float'
        torch.onnx.export(Layers(i).eval(),(torch.zeros(1,60,1280),torch.zeros(1,1,60,60)),unquantized,
                input_names=['values','mask'],output_names=['output'],opset_version=17,
                dynamic_axes={'values':{1:'frames'},'mask':{2:'frames',3:'frames'},'output':{1:'frames'}})
        quantize_dynamic(unquantized,dest,weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gemm'])
        unquantized.unlink();print('exported',i,flush=True)
    np.save(out/'codebook.npy',encoder.codebook.weight.detach().numpy().astype('f2'))
    np.save(out/'mel.npy',WhisperFeatureExtractor(feature_size=128).mel_filters.astype('f4'))

if __name__=='__main__':export()

