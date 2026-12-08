"""Map the existing acoustic speaker readout to the exported native morph basis."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import soundfile as sf

from character.clay_portrait.bind_acoustics import AcousticTake
from character.human_base.mouth_profile import PROFILE, articulation, targets


@lru_cache(maxsize=6)
def _acoustic(path,stamp):
    return AcousticTake(path)


def acoustic_take(wave):
    wave=Path(wave)
    return _acoustic(wave,wave.stat().st_mtime_ns)


def aligned_spoken_words(wave):
    from character.clay_portrait.bind_acoustics import transcript
    tags,_=transcript(Path(wave))
    spans={}
    for event in acoustic_take(wave).events:
        i=event.get("word_index",-1)
        if i<0:continue
        if i not in spans:spans[i]=[event["start"],event["end"]]
        else:spans[i][1]=max(spans[i][1],event["end"])
    return [(spans[i][0],spans[i][1],word) for i,word in enumerate(tags) if i in spans]


def native_weights(t, rig):
    rest = rig["rest"]
    scale = rest[1]
    desired = np.tile(rest, (len(t), 1))
    desired[:, [0, 1, 5, 6]] = scale * t[:, [0, 1, 5, 6]]
    desired[:, [2, 3]] += scale * t[:, [2, 3]]
    desired[:, 4] = np.maximum(rest[4] + scale * t[:, 4] * rig["gap_per_chin"], scale * t[:, 10])
    desired[:, 7] = scale * t[:, 0] * t[:, 8] + rest[7] * t[:, 7]
    desired[:, 8] += scale * t[:, 4]
    desired[:, [0, 5, 6]] = np.maximum(.00016, desired[:, [0, 5, 6]])
    residual = desired - rest
    response = rig["response"]
    delta = np.linalg.solve(response, residual.T).T
    jaw = np.clip(delta[:, 0], 0, .28)
    limited = np.abs(jaw - delta[:, 0]) > 1e-6
    if limited.any():
        remaining = residual[limited] - jaw[limited, None] * response[:, 0]
        delta[limited, 1:] = np.linalg.lstsq(response[:, 1:], remaining.T, rcond=None)[0].T
    delta[:, 0] = jaw
    delta[:, -1] = np.clip(delta[:, -1], -rig["chin_limit"], rig["chin_limit"])
    return delta / rig["scales"]


def timeline(wave, calibration, fps=25, *, dubbed=False):
    wave = Path(wave)
    duration = sf.info(wave).duration
    times = np.arange(1 + int(np.ceil(duration * fps))) / fps
    acoustic = acoustic_take(wave)
    if dubbed:
        # A selected stock voice can drive the avatar without asserting speaker identity.
        with np.load(PROFILE, allow_pickle=False) as model:
            measured = articulation(acoustic, times, model)
    else:
        measured = targets(wave, acoustic, times)
    if measured is None:
        raise ValueError("The voice metadata does not match the professor's registered reference and audio.")
    with np.load(calibration, allow_pickle=False) as rig:
        weights = native_weights(measured, rig)
    if not np.isfinite(weights).all():
        raise ValueError("Invalid facial trajectory.")
    starts = {}
    for event in acoustic.events:
        if event.get("word_index", -1) >= 0:
            starts.setdefault(str(event["word_index"]), event["start"])
    return {"word_starts": starts, "fps": fps, "seconds": duration, "weights": np.round(weights, 5).tolist()}
