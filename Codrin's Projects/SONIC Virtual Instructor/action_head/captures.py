"""Build full-body SONIC supervision from the original synchronized BEAT2 captures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from reference_track import to_control_rate
from sonic import ASSETS, ROOT, g1_observations
from whole_body import WholeBodyRetarget

SOURCE = ASSETS / "beat2"
OUT = ROOT / "data" / "action-head-fullbody"
REVIEW = ROOT / "runs" / "action-head"
TAKES = [
    ("Explanation", "4_lawrence_0_3_3", 2.0, 8.0),
    ("Pause", "4_lawrence_0_8_8", 59.6, 8.0),
    ("Restart", "5_stewart_0_81_81", 20.4, 8.0),
]
_WORKER = None


def capture(ident, start=0., duration=None):
    with np.load(SOURCE / "pose" / (ident + ".npz"), allow_pickle=False) as raw:
        hz = int(raw["mocap_frame_rate"])
        if hz != 30:
            raise ValueError(f"{ident} has an unsupported pose rate {hz}")
        a = round(start*hz)
        b = None if duration is None else a+round(duration*hz)
        return {"poses": raw["poses"][a:b].reshape(-1,55,3),
                "translation": raw["trans"][a:b]}


def process(entry):
    global _WORKER
    dest = OUT / (entry["id"] + ".npz")
    if dest.is_file():
        return entry["id"]
    if _WORKER is None:
        import torch
        from prepare_motion import BatchEncoder
        torch.set_num_threads(1)
        model = mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
        _WORKER = WholeBodyRetarget(model), BatchEncoder()
    retarget, encoder = _WORKER
    source = capture(entry["id"])
    # Retarget in one continuous take so foot-contact anchors and trunk calibration
    # are shared across gestures and pauses. Only labels use future reference poses.
    joints, roots, _, metrics = retarget(source)
    q, mats = to_control_rate(joints, roots, 30.)
    roots = Rotation.from_matrix(mats).as_quat()[:,[3,0,1,2]]
    with np.load(ROOT/"data/cospeech_clips"/(entry["id"]+".npz")) as old:
        features = old["features"]
    ticks = np.arange(len(features))*4
    if ticks[-1] >= len(q):
        raise ValueError(f"{entry['id']} audio and mocap lengths differ")
    batches = []
    for i in range(0, len(ticks), 256):
        obs = g1_observations(q, roots, ticks[i:i+256])
        if i == 0:
            encoder.verify(obs[:2])
        batches.append(encoder(obs))
    codes = np.concatenate(batches)
    if not np.isfinite(codes).all() or np.any(np.abs(16*codes-np.rint(16*codes))>1e-5):
        raise ValueError("Invalid SONIC code")
    temp = dest.with_suffix(".partial.npz")
    np.savez_compressed(temp, target=codes.astype("f2"), joints=q[ticks].astype("f2"),
                        quality=json.dumps(metrics))
    os.replace(temp, dest)
    return entry["id"]


def prepare(workers):
    OUT.mkdir(exist_ok=True, parents=True)
    source = json.loads((SOURCE/"manifest.json").read_text())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(process, source), 1):
            if i % 10 == 0:
                print(f"Retargeted {i}/{len(source)}", flush=True)
    features, targets, joints, ends = [], [], [], []
    for entry in source:
        ident = entry["id"]
        with np.load(OUT/(ident+".npz")) as full, np.load(ROOT/"data/cospeech_clips"/(ident+".npz")) as old:
            features.append(old["features"])
            targets.append(full["target"])
            joints.append(full["joints"])
            ends.append((ends[-1] if ends else 0)+len(targets[-1]))
    joints=np.concatenate(joints)
    np.savez_compressed(OUT/"joints.npz",joints=joints)
    np.savez_compressed(OUT/"training.npz", features=np.concatenate(features),
                        target=np.concatenate(targets), upper=joints[:,12:], ends=ends,
                        train=np.array([e["split"]=="train" for e in source]),
                        ids=np.array([e["id"] for e in source]))
    print(f"Saved {ends[-1]} full-body frames", flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    prepare(args.workers)

