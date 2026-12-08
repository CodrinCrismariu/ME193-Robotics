"""Generate G1 references with the pinned, audio-only ECHO-G release."""

from io import BytesIO
import json
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation
import soundfile as sf
import soxr
import torch

from gesture_features import BASE, interpolate_features, speech_encoder
from echo_g.evaluation.rotation import rotation_6d_to_matrix
from echo_g.flow import sample_euler
from echo_g.inference import load_model_and_config
from echo_g.utils import sha256


def quantize_cpu_linears(model):
    """Quantize supported Linear layers in memory without changing the checkpoint."""
    from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic

    return quantize_dynamic(model, {torch.nn.Linear: per_channel_dynamic_qconfig}, inplace=True)


class AudioOnlyEcho:
    def __init__(self, device, *, cpu_int8=False):
        source = BASE / "source"
        release = json.loads((source / "manifests/audio_only.json").read_text(encoding="utf8"))
        encoders = json.loads((source / "manifests/condition_encoders.json").read_text(encoding="utf8"))
        weight = release["weights"][0]
        checkpoint = BASE / "weights" / weight["file"]
        encoder = encoders["encoders"]["wav2vec"]
        required = [(checkpoint, weight["sha256"])]
        required.extend(
            (BASE / encoder["local_dir"] / name, record["sha256"])
            for name, record in encoder["files"].items()
        )
        for path, expected in required:
            if not path.is_file():
                raise RuntimeError(f"Missing pinned audio-only ECHO-G asset: {path}")
            if sha256(path) != expected:
                raise RuntimeError(f"Checksum mismatch for audio-only ECHO-G asset: {path}")

        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 2))
        self.model, self.config, mean, std, _ = load_model_and_config(
            checkpoint, source / release["config"], self.device
        )
        self.mean, self.std = mean.to(self.device), std.to(self.device)
        self.processor, self.encoder = speech_encoder(self.device)
        self.precision = "fp32"
        if cpu_int8:
            if self.device.type != "cpu":
                raise ValueError("Dynamic INT8 requires a CPU device")
            self.encoder = quantize_cpu_linears(self.encoder)
            self.model = quantize_cpu_linears(self.model)
            self.precision = "dynamic-int8"

    @torch.inference_mode()
    def reference(self, wav, seed):
        samples, rate = sf.read(BytesIO(wav), dtype="float32")
        if rate != 16000:
            samples = soxr.resample(samples, rate, 16000, quality="HQ")
        duration = len(samples) / 16000
        fps = self.config.data.fps
        starts = [0]
        while duration - starts[-1] > 19:
            starts.append(starts[-1] + 17)

        feature_time = motion_time = 0.0
        joints = quaternions = None
        for start in starts:
            waveform = samples[start * 16000:(start + 19) * 16000]
            begun = time.monotonic()
            signal = self.processor(waveform, sampling_rate=16000, return_tensors="pt").input_values
            hidden = self.encoder.wav2vec2(signal.to(self.device)).last_hidden_state.float()
            audio = interpolate_features(hidden, round(len(waveform) * fps / 16000)).half().float()
            feature_time += time.monotonic() - begun

            begun = time.monotonic()
            pose, rotation = self.sample(audio, seed + start)
            motion_time += time.monotonic() - begun
            if joints is None:
                joints, quaternions = pose, rotation
                continue

            frame = start * fps
            overlap = min(len(joints) - frame, len(pose))
            mix = np.linspace(0, 1, overlap)[:, None]
            joint_blend = (1 - mix) * joints[frame:frame + overlap] + mix * pose[:overlap]
            previous = quaternions[frame:frame + overlap]
            following = rotation[:overlap]
            following = np.where((previous * following).sum(1, keepdims=True) < 0, -following, following)
            blend = (1 - mix) * previous + mix * following
            blend /= np.linalg.norm(blend, axis=1, keepdims=True)
            joints = np.concatenate((joints[:frame], joint_blend, pose[overlap:]))
            quaternions = np.concatenate((quaternions[:frame], blend, rotation[overlap:]))

        return joints, quaternions, dict(conditioning="audio-only", precision=self.precision,
                                         speech_seconds=duration,
                                         feature_s=feature_time, motion_s=motion_time, chunks=len(starts))

    def sample(self, audio, seed):
        frames = len(audio)
        batch = dict(
            audio=audio[None],
            text=audio.new_zeros((1, 1, self.config.model.text_dim)),
            motion_mask=torch.ones((1, frames), dtype=torch.bool, device=self.device),
            text_padding_mask=torch.zeros((1, 1), dtype=torch.bool, device=self.device),
            time_distance=audio.new_zeros((1, frames, 1)),
        )
        generator = torch.Generator().manual_seed(seed)
        noise = torch.randn((1, frames, self.model.motion_dim), generator=generator).to(self.device)
        poses = sample_euler(self.model, batch, self.config.sampling.integration_steps,
                             self.config.sampling.guidance_scale, noise)[0]
        poses = poses * self.std + self.mean
        if not torch.isfinite(poses).all():
            raise ValueError("ECHO-G produced nonfinite motion.")
        rotation = Rotation.from_matrix(rotation_6d_to_matrix(poses[:, :6]).cpu().numpy())
        return poses[:, 10:39].cpu().numpy(), rotation.as_quat()[:, [3, 0, 1, 2]]
