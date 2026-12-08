"""Fetch the small private simulator export into a temporary directory and replay both turns."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile

from head_display.listening_control import listening_bundle
from professor_action.spatial_conversation import main as simulate


PROJECT = Path(__file__).resolve().parents[1]
EXPORT = {
    "checkpoints/reach-word-cues-strict": (
        "contact-language.json", "contact-language.onnx", "reach-word-cues.json",
        "reach-word-cues.onnx", "reach-phrase-authorization.npz"),
    "checkpoints/moving-tracking": ("tracking.json", "robot-geometry.npz", "reach-curve.npz"),
}


def fetch_runtime(ssh, experiment, dest):
    files = [f"{directory}/{name}" for directory, names in EXPORT.items() for name in names]
    prefix = "cd " + shlex.quote(experiment) + " && "
    names = " ".join(map(shlex.quote, files))
    hashes = subprocess.check_output([*ssh, prefix + "sha256sum -- " + names], text=True)
    expected = {path: digest for digest, path in (line.split("  ", 1) for line in hashes.splitlines())}
    if set(expected) != set(files):
        raise ValueError("Remote manifest does not match the simulator export")
    archive = subprocess.check_output([*ssh, prefix + "tar -chf - -- " + names])
    actual_bytes = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as source:
        for name in files:
            member = source.getmember(name)
            if not member.isfile():
                raise ValueError("Expected a regular runtime file")
            data = source.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != expected[name]:
                raise ValueError(f"Runtime export checksum mismatch for {Path(name).name}")
            (dest/Path(name).name).write_bytes(data)
            actual_bytes += len(data)
    return expected, actual_bytes


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    ssh = ["wsl.exe", "-d", args.wsl, "--exec"] if os.name == "nt" else []
    ssh += ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    if args.socket:
        ssh += ["-S", args.socket]
    ssh += ["--", args.host]
    cases = ["shoulder-mirror-new", "hip-back-new"]
    takes = [PROJECT/"runs/professor-action/final-validation"/(key.removesuffix("-new")+"-fresh-speech") for key in cases]
    nominal = PROJECT/"checkpoints/professor-action/state-native"
    selected = listening_bundle(nominal)
    listening_files = sorted(p for p in selected.glob("listening-*") if p.is_file())
    if not (selected/"listening-rest.npy").is_file():
        listening_files.append(PROJECT/"head_display/standing-reference.npy")
    listening_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in listening_files}
    with tempfile.TemporaryDirectory(dir=args.out, prefix="sonic-runtime-") as tmp:
        runtime = Path(tmp)
        hashes, size = fetch_runtime(ssh, args.experiment, runtime)
        simulate(argparse.Namespace(language=runtime, motion=runtime,
            nominal=nominal, out=args.out,
            turn=takes, case=cases, interturn=1.))
    path = args.out/"timeline.json"
    timeline = json.loads(path.read_text())
    timeline.update(host_platform=sys.platform, weights_sha256=hashes, listening_weights_sha256=listening_hashes,
                    temporary_export_bytes=size)
    path.write_text(json.dumps(timeline,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",required=True,help="Absolute path to the private grounded-motion-v1 checkout")
    parser.add_argument("--out",type=Path,default=PROJECT/"runs/professor-action/reproduced-demo")
    parser.add_argument("--host",default="hpc")
    parser.add_argument("--socket",help="Existing authenticated OpenSSH control socket")
    parser.add_argument("--wsl",default="Ubuntu-24.04")
    run(parser.parse_args())
