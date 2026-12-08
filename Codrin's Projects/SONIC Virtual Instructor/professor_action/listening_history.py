"""Encode a stationary SONIC block in the deployed action transformer's own vocabulary."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from professor_action.token_model import Codec


def main(args):
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    codec = Codec(blob["vocab"])
    codec.load_state_dict(blob["codec"])
    deployed = onnx.load(str(args.model))
    weights = {x.name: x for x in deployed.graph.initializer}
    for key in ("c0", "c1", "mean"):
        np.testing.assert_array_equal(numpy_helper.to_array(weights["codec."+key]), getattr(codec,key).numpy())
    rest = torch.from_numpy(np.load(args.rest,allow_pickle=False).astype("f4")).view(1,1,64).expand(1,4,64)
    with torch.no_grad():
        pair = codec.encode(rest)
        distance = (codec(pair)-rest).abs().mean().item()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez(args.out, ids=pair[0].numpy(), vocab=blob["vocab"], decoded_mae=distance, pcm_blocks=True,
             model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())
    print("Stationary block IDs", pair.tolist(), "decoded MAE", distance)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","model","rest","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    main(ap.parse_args())
