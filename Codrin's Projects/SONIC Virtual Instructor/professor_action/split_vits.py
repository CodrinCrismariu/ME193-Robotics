"""Split the trained Piper graph at its vocoder input and check streamed decoding on identical latents."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper


def split(folder):
    model_path=folder/"professor.onnx"
    graph=onnx.load(model_path)
    pre,=[node for node in graph.graph.node if node.op_type=="Conv" and "dec.conv_pre.weight" in node.input]
    cut=pre.input[0]
    weight=next(t for t in graph.graph.initializer if t.name=="dec.conv_pre.weight")
    if cut not in {v.name for v in graph.graph.value_info}:
        graph.graph.value_info.append(helper.make_tensor_value_info(cut,TensorProto.FLOAT,[1,weight.dims[1],"frames"]))
    durations,=[n.output[0] for n in graph.graph.node if n.op_type=="Ceil"]
    if durations not in {v.name for v in graph.graph.value_info}:
        graph.graph.value_info.append(helper.make_tensor_value_info(durations,TensorProto.FLOAT,[1,1,"phonemes"]))
    extractor=onnx.utils.Extractor(graph)
    names=[i.name for i in graph.graph.input]
    out=[o.name for o in graph.graph.output]
    enc=folder/"acoustic.onnx"
    dec=folder/"vocoder.onnx"
    onnx.save(extractor.extract_model(names,[cut,durations]),enc)
    onnx.save(extractor.extract_model([cut],out),dec)
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    voc=ort.InferenceSession(str(dec),opts,providers=["CPUExecutionProvider"])
    rng=np.random.default_rng(734)
    config=json.loads((folder/"professor.onnx.json").read_text(encoding="utf8"))
    hop=config.get("hop_length",256)
    first,context=28,20
    acoustic=ort.InferenceSession(str(enc),opts,providers=["CPUExecutionProvider"])
    ids=np.array([[1,0,14,0,15,0,3,0,22,0,2]],dtype=np.int64)
    latent,dwell=acoustic.run(None,dict(input=ids,input_lengths=np.array([ids.shape[1]],"int64"),
                                        scales=np.array([.667,1.,.8],"f4")))
    if dwell.size!=ids.size or int(dwell.sum())!=latent.shape[-1]:
        raise ValueError("Phoneme durations do not match the generated acoustic frames")
    errors=[]
    for frames in (27,29,62,138,280):
        latent=rng.normal(0,.85,size=(1,weight.dims[1],frames)).astype("f4")
        def decode(z):
            return voc.run(None,{cut:np.ascontiguousarray(z)})[0].reshape(-1)
        full=decode(latent)
        if len(full)!=hop*frames:
            raise ValueError("Unexpected vocoder output length")
        end=min(first,frames);left=max(0,end-context)
        a=decode(latent[:,:,:min(end+context,frames)])[:end*hop]
        b=decode(latent[:,:,left:])[(end-left)*hop:] if end<frames else np.empty(0,dtype="f4")
        errors.append(float(np.max(np.abs(full-np.concatenate((a,b))))))
    if max(errors)>3e-5:
        raise ValueError(f"Streamed waveform changed: {errors}")
    def sha(f):
        with f.open("rb") as src:return hashlib.file_digest(src,"sha256").hexdigest()
    result=dict(source_sha256=sha(model_path),acoustic_sha256=sha(enc),vocoder_sha256=sha(dec),
                duration_output=durations,hop_length=hop,first_frames=first,context_frames=context,max_abs_error=max(errors),tested_frames=[27,29,62,138,280])
    tmp=folder/"streaming.tmp";tmp.write_text(json.dumps(result,indent=2));tmp.replace(folder/"streaming.json")
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    split(parser.parse_args().folder)

