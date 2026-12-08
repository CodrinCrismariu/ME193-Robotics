"""Retarget continuous speech articulation fitted to a consenting speaker's video."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from character.clay_portrait.bind_acoustics import RATE

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "checkpoints/vincent-reference-mouth.npz"
# Audio context extends 80 ms on either side of a sample. The regression learns
# which context samples anticipate a sound and which belong to its release.
OFFSETS = (-4, 0, 4)


def speech_features(acoustic):
    mel = acoustic.mel
    n = len(mel)
    mouth = np.zeros((n, 51), dtype=np.float32)
    mouth[:, acoustic.oral_ids] = acoustic.channels
    oral = np.column_stack((
        mouth[:, 24], mouth[:, 26], mouth[:, 31], mouth[:, 37], mouth[:, 33:35].mean(1),
        mouth[:, 35:37].mean(1), mouth[:, 43:45].mean(1), mouth[:, 45:47].mean(1),
        mouth[:, 47:49].mean(1), acoustic.geometry, acoustic.dental, acoustic.seal,
    ))
    groups = [oral, acoustic.phone_hidden, acoustic.phone_posterior, mel.reshape(n, 8, 5).mean(2)]
    clock = np.arange(n)
    features = []
    widths = []
    for group in groups:
        block = np.column_stack([group[np.clip(clock + offset, 0, n - 1)] for offset in OFFSETS])
        features.append(block)
        widths.append(block.shape[1])
    return np.column_stack(features).astype(np.float32), np.asarray(widths)


def sample_channels(rows, times, rate=RATE):
    frames = np.clip(np.asarray(times) * rate, 0, len(rows) - 1)
    left = frames.astype(int)
    mix = frames - left
    return rows[left] * (1 - mix[:, None]) + rows[np.minimum(left + 1, len(rows) - 1)] * mix[:, None]


def bilabial_contact(acoustic):
    """The acoustic aligner distinguishes a lip seal from a pause or a breath."""
    count = len(acoustic.seal)
    result = np.zeros(count)
    clock = np.arange(count) / RATE
    if not acoustic.events:
        return result
    for event in acoustic.events:
        if event['phone'] not in ('B', 'P', 'M'):
            continue
        start, end = event['start'], event['end']
        nearest = (clock >= start - .045) & (clock <= end + .035)
        # Restrict a seal to the aligned consonant. Nearby pauses may share the
        # acoustic contact channel but have a different observed resting shape.
        allowed = np.clip(1 - np.maximum(start - clock, 0) / .045 - np.maximum(clock - end, 0) / .035, 0, 1)
        result[nearest] = np.maximum(result[nearest], (acoustic.seal * allowed)[nearest])
    return result


def exposure_contacts(acoustic, times):
    contact = bilabial_contact(acoustic)
    sampled = sample_channels(contact[:, None], times)[:, 0]
    if len(times) < 2:
        return sampled
    dt = float(np.median(np.diff(times)))
    clock = np.arange(len(contact)) / RATE
    for event in acoustic.events:
        if event["phone"] in ("M", "B", "P"):
            lo, hi = event["start"], event["end"]
            within = np.flatnonzero((clock >= lo) & (clock <= hi))
            if len(within):
                centre = (lo + hi) / 2
                # A slow camera can miss the entire consonant between two frames.
                # Preserve its strongest acoustic contact at the nearest exposure.
                peak = within[np.lexsort((np.abs(clock[within]-centre), -contact[within]))[0]]
                frame = int(np.argmin(abs(times - clock[peak])))
                if abs(times[frame] - clock[peak]) <= dt / 2 + 1e-6:
                    sampled[frame] = max(sampled[frame], contact[peak])
    return sampled


def pause_targets(measured, times, events, rest, pause_shape, end):
    phases = np.linspace(0, 1, len(pause_shape))
    for event in events:
        if event["phone"] != "SIL":
            continue
        start, stop = event["start"], event["end"]
        duration = stop - start
        first, last = start <= .001, stop >= end - .025
        if duration < .18 and not (first or last):
            continue
        seen = (times >= start) & (times <= stop)
        t = times[seen]
        if not len(t):
            continue
        if first or last:
            distance = stop-t if first else t-start
            target = rest
        else:
            distance = np.minimum(t-start, stop-t)
            target = np.column_stack([np.interp((t-start)/duration, phases, y)
                                      for y in pause_shape.T])
        blend = np.clip(distance / min(.095, duration), 0, 1)
        blend = (blend * blend * (3 - 2 * blend))[:, None]
        measured[seen] += blend * (target-measured[seen])


def jaw_envelope(minimum, times, sigma):
    """The mandible can begin lowering before the lips separate and remain open during a seal."""
    if len(times) < 2 or sigma <= 0:
        return minimum.copy()
    dt = float(np.median(np.diff(times)))
    result = minimum.copy()
    for offset in range(1, min(len(times), 1 + int(np.ceil(3 * sigma / dt)))):
        weight = np.exp(-.5 * (offset * dt / sigma) ** 2)
        result[offset:] = np.maximum(result[offset:], weight * minimum[:-offset])
        result[:-offset] = np.maximum(result[:-offset], weight * minimum[offset:])
    return result


def targets(wave, acoustic, times, profile_path=PROFILE):
    """Return speaker-relative trajectories, or None for an unregistered voice."""
    metadata = Path(wave).with_name("voice.json")
    if not Path(profile_path).is_file() or not metadata.is_file():
        return None
    voice = json.loads(metadata.read_text(encoding="utf8"))
    with np.load(profile_path, allow_pickle=False) as model:
        if voice.get("reference_sha256") != str(model["reference_sha256"]):
            return None
        if "output_sha256" in voice:
            with open(wave, "rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != voice["output_sha256"]:
                    return None
        return articulation(acoustic, times, model)


def articulation(acoustic, times, model):
    """Predict the selected avatar's articulation from acoustic timing and phonemes."""
    x, _ = speech_features(acoustic)
    y = (x - model["x_center"]) @ model["readout"] + model["y_center"]
    y = gaussian_filter1d(y, float(model["smoothing"]), axis=0, mode="nearest")
    y = np.clip(y, model["low"], model["high"])
    rest = model["rest"]
    times = np.asarray(times)
    measured = sample_channels(y, times)
    pause_targets(measured, times, acoustic.events, rest, model["pause_shape"], len(y)/RATE)
    tail = np.clip((np.asarray(times) - (len(y)-1)/RATE) / .12, 0, 1)
    measured += (rest - measured) * tail[:, None]
    contact = exposure_contacts(acoustic, times)
    # The jaw can stay in motion while the lip surfaces make contact.
    measured[:, [0, 5, 6]] *= (1 - contact[:, None])
    measured[:, 3] -= rest[3]
    measured[:, 4] -= rest[4]
    measured[:, 2] -= rest[2]
    rims = [np.interp(measured[:, 0], model["dental_open"], fraction)
            for fraction in model["dental_rims"].T]
    # In /f/ and /v/ the lower lip rises to the upper incisors. The acoustic
    # model estimates that contact continuously across the surrounding vowel.
    dental = sample_channels(acoustic.dental[:, None], times)[:, 0] * (1-contact)
    rims[0] += dental * (1 - rims[0])
    rims[1] *= 1 - dental
    oral_space = measured[:, 0] * (1 - rims[0] - rims[1])
    clearance = jaw_envelope(oral_space, times, float(model["jaw_sigma"]))
    return np.column_stack((measured, contact, *rims, clearance)).astype(np.float32)
