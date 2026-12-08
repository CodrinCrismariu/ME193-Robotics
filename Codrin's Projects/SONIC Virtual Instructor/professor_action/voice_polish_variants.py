"""Test small duration and acoustic-model adjustments without replacing the live voice."""
import argparse
import json
from pathlib import Path
import torch


def stage(run):
    base=Path("checkpoints/piper-articulation")
    original=Path("data/professor-action/voice_refresh/playback/models/piper70").resolve(strict=True)
    models=run/"variants/playback/models"
    models.mkdir(parents=True,exist_ok=True)
    (models/"baseline").symlink_to(original,target_is_directory=True)
    cadence=models/"cadence"
    cadence.mkdir()
    for name in ("professor.onnx","acoustic.onnx","vocoder.onnx","streaming.json"):
        (cadence/name).symlink_to(original/name)
    config=json.loads((original/"professor.onnx.json").read_text())
    config["inference"].update(length_scale=1.035,noise_w=.58)
    (cadence/"professor.onnx.json").write_text(json.dumps(config,indent=2)+"\n")

    mix=models/"acoustic"
    mix.mkdir()
    checkpoint=torch.load(base/"epoch-035/weights.ckpt",map_location="cpu",mmap=True,weights_only=True)
    tuned=torch.load(run/"candidate/epoch-004/weights.ckpt",map_location="cpu",mmap=True,weights_only=True)["state_dict"]
    weights=checkpoint["state_dict"]
    if weights.keys()!=tuned.keys():
        raise ValueError("Voice checkpoints have different tensor names")
    selected=[name for name in weights if name.startswith(("model_g.enc_p.","model_g.dp.","model_g.flow."))]
    if not selected:
        raise ValueError("The generator does not have the expected acoustic modules")
    for name in selected:
        weights[name]=torch.lerp(weights[name],tuned[name],.22)
    torch.save(checkpoint,mix/"weights.ckpt")
    (mix/"professor.onnx.json").write_bytes((original/"professor.onnx.json").read_bytes())
    print(f"Blended {len(selected)} acoustic tensors with the original vocoder",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    stage(parser.parse_args().run)
