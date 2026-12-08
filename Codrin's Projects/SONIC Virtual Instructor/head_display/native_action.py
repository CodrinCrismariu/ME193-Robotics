"""Stateful 12.5 Hz SONIC head; shares the deployed streaming audio frontend."""
from pathlib import Path
import numpy as np
import onnxruntime as ort
from head_display.block_runtime import BlockState


class NativeActionPolicy:
    def __init__(self, folder):
        folder=Path(folder)
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        opts.add_session_config_entry("session.intra_op.allow_spinning","0")
        self.model=ort.InferenceSession(str(folder/"native-action-head.onnx"),opts,providers=["CPUExecutionProvider"])
        self.feature_count=self.model.get_inputs()[0].shape[-1]
        self.initial=np.load(folder/"native-action-head.initial.npy",allow_pickle=False)

    def start(self, rng):
        return NativeActionState(self)


class NativeActionState(BlockState):
    def __init__(self, policy):
        self.policy=policy
        self.previous=policy.initial.copy()
        self.hidden=np.zeros((1,1,128),"f4")
        self.word_seconds=.32

    def snapshot(self):
        return self.previous.copy(),self.hidden.copy(),self.word_seconds

    def resume(self, state):
        self.previous,self.hidden,self.word_seconds=state

    def predict(self, features, quiet_reference=False):
        outputs=[]
        for row in np.asarray(features,dtype="f4"):
            previous=self.previous
            code,self.hidden=self.policy.model.run(None,dict(features=row[None,None],previous=previous[None,None],state=self.hidden))
            self.previous=code[0,0]
            mix=np.arange(1,5,dtype='f4')[:,None]/4
            outputs.append(np.rint((previous+mix*(self.previous-previous))*16)/16)
        return np.concatenate(outputs).astype('<f4')

