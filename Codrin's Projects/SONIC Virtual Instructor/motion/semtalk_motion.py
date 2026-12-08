"""Run the released SemTalk rhythm, semantic and full-body motion decoders on CPU."""
import hashlib
import json
import os
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F
from filelock import FileLock
import yaml

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "semtalk"
SOURCE = ASSETS / "source"
CACHE = ROOT / "runs" / ".semtalk-conditions"
CONDITION_VERSION = b"semtalk-hubert-ctc-clip-speechclock-v1"
JOINTS = dict(upper=[3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
              lower=[0, 1, 2, 4, 5, 7, 8, 10, 11], hands=list(range(25, 55)))


def condition_path(reply, voice):
    key = hashlib.sha256(CONDITION_VERSION + reply.encode("utf-8") + Path(voice).read_bytes()).hexdigest()
    return CACHE / (key + ".npz")


def prepare_conditions(requests):
    """The cache stores audio/text features only. Generation always runs on those features."""
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = [condition_path(reply, voice) for reply, voice in requests]
    if all(path.is_file() for path in paths):
        return paths
    with FileLock(str(CACHE / "encoder.lock")), tempfile.TemporaryDirectory(dir=CACHE) as scratch:
        jobs = {}
        for (reply, voice), path in zip(requests, paths):
            if not path.is_file() and path not in jobs:
                jobs[path] = dict(reply=reply, voice=str(Path(voice).resolve()), output=str(Path(scratch) / path.name))
        if jobs:
            manifest = Path(scratch) / "utterances.json"
            manifest.write_text(json.dumps(list(jobs.values())), encoding="utf-8")
            python = ROOT / ".gesture-env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            env = {**os.environ, "TOKENIZERS_PARALLELISM":"false", "HF_HUB_OFFLINE":"1",
                   "HF_HUB_DISABLE_PROGRESS_BARS":"1", "PYTHONUTF8":"1"}
            run = subprocess.run([os.environ.get("INSTRUCTOR_GESTURE_PYTHON", str(python)), "-m", "motion.semtalk_features", str(manifest)],
                                 cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
            if run.returncode:
                raise RuntimeError("SemTalk speech encoding failed. " + run.stderr[-2600:])
            for path, job in jobs.items():
                Path(job["output"]).replace(path)
    return paths


class VocabularyReader(pickle.Unpickler):
    """Read the pinned BEAT2 vocabulary without importing the upstream training CLI."""
    def find_class(self, module, name):
        if (module, name) == ("__main__", "Vocab"):
            return SimpleNamespace
        if (module, name) in {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected vocabulary type {module}.{name}")


def prepare_context():
    """Four identical start frames from one average posture across training recordings."""
    output = ROOT / "checkpoints" / "semtalk_context.npz"
    if output.is_file():
        return np.load(output)["context"]
    report = json.loads((ROOT / "data" / "cospeech_summary.json").read_text(encoding="utf-8"))
    rotations, translations = [], []
    captures = [c["id"] for c in report["clips"] if c["split"] == "train" and c["speaker"] == "2"]
    for capture in captures:
        with np.load(ROOT / "assets" / "beat2" / "pose" / (capture + ".npz")) as record:
            sample = record["poses"][::30].reshape(-1, 55, 3)
            rotations.append(Rotation.from_rotvec(sample.reshape(-1, 3)).as_matrix().reshape(-1, 55, 3, 3).mean(0))
            translations.append(record["trans"][::30].mean(0))
    u, _, vh = np.linalg.svd(np.mean(rotations, axis=0))
    correction = np.tile(np.eye(3), (55, 1, 1))
    correction[:, 2, 2] = np.linalg.det(u @ vh)
    pose6d = (u @ correction @ vh)[:, :2, :].reshape(-1)
    context = np.r_[pose6d, np.mean(translations, axis=0), np.ones(4)].astype(np.float32)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as stream:
        np.savez(stream, context=context, recordings=len(captures))
    Path(stream.name).replace(output)
    return context


def load_weights(module, file):
    state = torch.load(file, map_location="cpu", mmap=True, weights_only=True)["model_state"]
    module.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True, assign=True)
    return module.eval()


def matrices(rep):
    a, b = rep.split(3, dim=-1)
    x = F.normalize(a, dim=-1)
    y = F.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack((x, y, torch.cross(x, y, dim=-1)), dim=-2)


def integrate_translation(values):
    velocity = values[..., :3]
    result = torch.zeros_like(velocity)
    result[:, :, 1] = velocity[:, :, 1]
    result[:, 1:, [0, 2]] = torch.cumsum(velocity[:, :-1, [0, 2]], dim=1) / 30
    return result


class Performance:
    def __init__(self):
        weights = ASSETS / "weights"
        if not (weights / "best_semtalk_sparse.bin").is_file():
            raise FileNotFoundError("Install the published SemTalk motion assets using python -m setup.fetch_performance.")
        if str(SOURCE) not in sys.path:
            sys.path.insert(0, str(SOURCE))
        from models.semtalk import semtalk_base, semtalk_sparse
        from models.rvq import RVQVAE
        from models.motion_representation import VAEConvZero
        torch.set_num_threads(4)
        with (ASSETS / "vocabulary" / "weights" / "vocab.pkl").open("rb") as stream:
            vocabulary = VocabularyReader(stream).load()
        self.vocab = vocabulary.word2index
        runtime = ASSETS / "runtime"
        (runtime / "weights").mkdir(parents=True, exist_ok=True)
        converted = runtime / "weights" / "vocab.pkl"
        with FileLock(str(runtime / "vocab.lock")):
            if not converted.is_file():
                with converted.with_suffix(".tmp").open("wb") as out:
                    pickle.dump(SimpleNamespace(word_embedding_weights=vocabulary.word_embedding_weights), out)
                converted.with_suffix(".tmp").replace(converted)
        config = yaml.safe_load((SOURCE / "configs" / "semtalk_sparse.yaml").read_text(encoding="utf-8"))
        args = SimpleNamespace(**config)
        args.data_path = str(runtime) + os.sep
        self.base = load_weights(semtalk_base(args), weights / "best_semtalk_base.bin")
        self.semantic = load_weights(semtalk_sparse(args), weights / "best_semtalk_sparse.bin")
        self.vq = {}
        levels = {"upper":(78, 500), "hands":(180, 500), "lower":(61, 600), "face":(106, 600)}
        for name, (size, epoch) in levels.items():
            args.vae_test_dim = size
            self.vq[name] = load_weights(RVQVAE(args), weights / "pretrained_vq" / f"rvq_{name}_{epoch}.bin")
        args.vae_test_dim, args.vae_length, args.vae_layer = 61, 256, 4
        self.global_motion = load_weights(VAEConvZero(args), weights / "pretrained_vq" / "last_1700_foot.bin")
        self.start = torch.from_numpy(prepare_context())

    def decode_parts(self, indices, face=False):
        output = {name: self.vq[name].decode(codes) for name, codes in indices.items() if face or name != "face"}
        lower = output["lower"]
        count = lower.shape[1]
        all_joints = torch.tensor([1., 0., 0., 0., 1., 0.]).expand(1, count, 55, 6).clone()
        for name, joints in JOINTS.items():
            data = output[name][..., :6 * len(joints)].reshape(1, count, len(joints), 6)
            all_joints[:, :, joints] = matrices(data)[..., :2, :].reshape_as(data)
        if face:
            all_joints[:, :, 22] = matrices(output["face"][..., :6])[..., :2, :].reshape(1, count, 6)
        return all_joints, lower, output.get("face")

    def generate(self, reply, voice):
        path, = prepare_conditions([(reply, voice)])
        return self.decode_condition(reply, path)

    @torch.inference_mode()
    def decode_condition(self, reply, path):
        """Decode one continuous sequence from aligned speech and text features."""
        with np.load(path, allow_pickle=False) as data:
            hubert = torch.from_numpy(data["hubert"].astype(np.float32))[None]
            beat = torch.from_numpy(data["rhythm"])[None]
            words = torch.tensor([self.vocab.get(str(w), 3) if w else 3 for w in data["tokens"]])[None]
            clip = torch.from_numpy(data["clip"])
            emotion = torch.from_numpy(data["emotion"])[None]
            count, seconds = int(data["count"]), float(data["seconds"])
            timing = str(data["timing"])
            word_spans = json.loads(str(data["words"]))
        window, overlap = 64, 4
        seed = self.start.expand(1, overlap, -1)
        mask = torch.ones(1, window, 337)
        mask[:, :overlap] = 0
        # In BEAT2's 25-speaker embedding map Scott (raw speaker 2) is index 1.
        speaker = torch.ones(1, window, 1, dtype=torch.long)
        sequences = {k: [] for k in self.vq}
        gating = []
        for i in range(len(clip)):
            sl = slice(i * (window-overlap), i * (window-overlap) + window)
            motion = torch.zeros(1, window, 337)
            motion[:, :overlap] = seed
            shared = dict(in_word=words[:, sl], mask=mask, in_id=speaker, in_motion=motion, hubert=hubert[:, sl])
            base = self.base(in_audio=beat[:, sl], **shared)
            semantic = self.semantic(feat_clip_text=clip[i:i+1], emotion=emotion, **shared)
            gate = semantic["gate"].argmax(-1, keepdim=True).bool()
            selected = {}
            for name in self.vq:
                key = "cls_" + name
                codes = base[key].argmax(dim=2)
                if name != "face":
                    codes = torch.where(gate, semantic[key].argmax(dim=2), codes)
                selected[name] = codes
                sequences[name].append(codes[:, int(i > 0):])
            gating.append(gate[:, int(i > 0):])
            if i + 1 < len(clip):
                body, lower, _ = self.decode_parts(selected)
                positions = integrate_translation(lower[..., 54:57])
                seed = torch.cat((body.flatten(2), positions, lower[..., 57:61]), dim=-1)[:, -overlap:]
        all_joints, lower, face = self.decode_parts({k:torch.cat(v, dim=1) for k,v in sequences.items()}, face=True)
        global_input = lower.clone()
        global_input[..., :54] = all_joints[:, :, JOINTS["lower"]].flatten(2)
        global_input[..., 54:57] = 0.
        global_values = self.global_motion(global_input)["rec_pose"][..., 54:57]
        translation = integrate_translation(global_values)[0, :count].numpy()
        matrix = matrices(all_joints[0, :count]).numpy()
        poses = Rotation.from_matrix(matrix.reshape(-1,3,3)).as_rotvec().reshape(count, 55, 3).astype(np.float32)
        gate = torch.cat(gating, dim=1)[0, :, 0].repeat_interleave(4)[:count].numpy()
        result = dict(poses=poses, translation=translation, contact=lower[0, :count, 57:61].numpy(),
                      gate=gate, expressions=face[0, :count, 6:].numpy())
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError("SemTalk produced a non-finite performance.")
        details = dict(speech_seconds=round(seconds, 3), spoken_words=len(reply.split()), word_timing=timing,
                       word_spans=word_spans, semantic_gate_fraction=round(float(gate.mean()), 3),
                       gesture_model="SemTalk single speaker, rhythm and sparse semantic networks", source_fps=30)
        return result, details

