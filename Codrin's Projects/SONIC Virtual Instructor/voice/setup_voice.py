"""Install the Qwen voice worker and verify its pinned, downloadable model files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import venv

from setup.fetch_performance import download

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--piper-only", action="store_true", help="Install only the CPU ONNX narrator in this environment.")
    parser.add_argument("--evaluation", action="store_true", help="Fetch the pinned independent speaker evaluation network and exit.")
    args = parser.parse_args()
    files = json.loads((ROOT / "setup/voice-assets.json").read_text(encoding="utf-8"))
    if args.evaluation:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(download, [item for item in files if item.get("group") == "evaluation"]))
        return
    python = sys.executable
    if args.piper_only:
        subprocess.run([python, "-m", "pip", "install", "piper-tts==1.8.0"], check=True)
        subprocess.run([python, "-m", "setup.fetch_performance", "--voice-only"], cwd=ROOT, check=True)
        return
    env = ROOT / ".voice-env"
    worker = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not worker.exists():
        venv.EnvBuilder(with_pip=True).create(env)
    pip = [str(worker), "-m", "pip", "--disable-pip-version-check", "--timeout", "120", "--retries", "5", "install"]
    cpu = [] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/cpu"]
    subprocess.run(pip + ["torch==2.8.0", "torchaudio==2.8.0"] + cpu, check=True)
    subprocess.run(pip + ["qwen-tts==0.1.1"], check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, [item for item in files if item.get("group") != "evaluation"]))
    subprocess.run([str(worker), "-c", "from qwen_tts import Qwen3TTSModel"], check=True)


if __name__ == "__main__":
    main()

