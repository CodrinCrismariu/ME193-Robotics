"""Extract the context-independent, learned lexical head from a trained cue tagger."""
import argparse
import hashlib
from pathlib import Path
import shutil

import onnx
from onnx import helper

from professor_action.reach_cues import read, write


def export(source, bundle):
    bundle.mkdir(parents=True, exist_ok=True)
    for name in ("contact-language.onnx", "contact-language.json"):
        shutil.copyfile(source / name, bundle / name)
    original = source / "reach-word-cues.onnx"
    trunk = onnx.load(original)
    logits = [node for node in trunk.graph.node if node.op_type == "Softmax" and "/lexical/" in node.input[0]]
    if len(logits) != 1:
        raise ValueError("Expected exactly one trained lexical landmark head")
    combined = [node for node in trunk.graph.node if "probs" in node.output]
    if len(combined) != 1:
        raise ValueError("Unexpected cue output")
    combined[0].CopyFrom(helper.make_node("Identity", list(logits[0].output), ["probs"], name="LiteralLandmark"))
    onnx.checker.check_model(trunk)
    out = bundle / "reach-word-cues.onnx"
    onnx.save(trunk,out)
    write(bundle / "reach-word-cues.json",dict(read(source / "reach-word-cues.json"),threshold=1.,require_known_word=True))
    print(dict(source_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
               lexical_sha256=hashlib.sha256(out.read_bytes()).hexdigest()),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("bundle",type=Path)
    args = parser.parse_args()
    export(args.source,args.bundle)
