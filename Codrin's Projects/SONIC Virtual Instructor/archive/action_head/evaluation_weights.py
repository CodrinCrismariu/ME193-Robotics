"""Load legacy weight-normalization names into the current PyTorch parametrization."""
import torch
from safetensors.torch import load_file


def load_evaluator(cls, folder):
    safe=folder/'model.safetensors'
    weights=load_file(safe) if safe.is_file() else torch.load(folder/'pytorch_model.bin',map_location='cpu',weights_only=True)
    model=cls(cls.config_class.from_pretrained(folder,local_files_only=True))
    expected=set(model.state_dict())
    for key in list(weights):
        for old,new in (('.weight_g','.parametrizations.weight.original0'),('.weight_v','.parametrizations.weight.original1')):
            if key.endswith(old) and key[:-len(old)]+new in expected:
                weights[key[:-len(old)]+new]=weights.pop(key)
    model.load_state_dict(weights,strict=True)
    return model.eval()

