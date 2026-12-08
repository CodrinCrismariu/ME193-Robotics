"""Export the trained scratch LM with named float32 weights for NumPy inference."""
from pathlib import Path
import argparse
import numpy as np
from language import LanguageModel

ROOT=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",type=Path,default=ROOT/"checkpoints/small/sft.pt")
    ap.add_argument("--output",type=Path,default=ROOT/"checkpoints/edge.npz")
    args=ap.parse_args()
    lm=LanguageModel.load(args.checkpoint)
    cfg=lm.config
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez(args.output,dimensions=np.array([cfg.layers,cfg.heads,cfg.context]),
             **{name:t.cpu().numpy() for name,t in lm.state_dict().items()})


if __name__=="__main__":
    main()

