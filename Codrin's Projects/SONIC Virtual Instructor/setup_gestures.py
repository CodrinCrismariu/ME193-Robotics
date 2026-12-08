"""Install the isolated frozen speech encoders and verify all pretrained model files."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import venv
import fetch_gesture_prior
import fetch_performance

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-echo",action="store_true",help="Also download the older ECHO-G research baseline.")
    args=parser.parse_args()
    folder=ROOT/".gesture-env"
    python=folder/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(folder)
    pip=[str(python),"-m","pip","--disable-pip-version-check","--timeout","90","--retries","4","install"]
    torch_index=[] if sys.platform=="darwin" else ["--index-url","https://download.pytorch.org/whl/cpu"]
    subprocess.run(pip+["torch==2.8.0"]+torch_index,check=True)
    subprocess.run(pip+["transformers==5.2.0","scipy==1.15.3","soundfile==0.13.1","numpy==2.2.6",
                        "pyyaml","soxr","librosa==0.11.0"],check=True)
    fetch_performance.main([])
    if args.legacy_echo:
        fetch_gesture_prior.main()
    subprocess.run([str(python),"-c",
                    "from transformers import HubertForCTC, CLIPTextModelWithProjection, CLIPTokenizer"],check=True)
    print("Verified the SemTalk encoder environment, motion networks and stock narrator.")


if __name__=="__main__":
    main()

