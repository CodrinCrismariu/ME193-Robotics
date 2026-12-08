"""Read tensor weights without importing the Lightning checkpoint's training classes."""
import collections
import pickle
from types import SimpleNamespace
import torch


class Metadata:
    def __new__(cls,*args,**kwargs):
        return super().__new__(cls)

    def __init__(self,*args,**kwargs):
        pass

    def __setstate__(self,state):
        pass


class TensorOnly(pickle.Unpickler):
    def find_class(self,module,name):
        if module == "torch._utils" and name in ("_rebuild_tensor_v2","_rebuild_tensor","_rebuild_parameter","_rebuild_parameter_with_state"):
            return getattr(torch._utils,name)
        if module=="collections" and name=="OrderedDict":
            return collections.OrderedDict
        if module=="builtins" and name in ("set","slice","dict","list","tuple"):
            return super().find_class(module,name)
        return Metadata


def state_dict(path):
    reader=SimpleNamespace(__name__="tensor_only",Unpickler=TensorOnly,load=pickle.load)
    return torch.load(path,mmap=True,map_location="cpu",pickle_module=reader,weights_only=False)["state_dict"]

