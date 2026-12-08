"""Run one co-speech token sequence against a portable causal state."""
from base64 import b64decode, b64encode
import math

import numpy as np


MAX_STEPS = 180
MAX_REQUEST_BYTES = 560_000


def encode(array, dtype):
    return b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def decode(value, dtype, shape):
    size = math.prod(shape) * np.dtype(dtype).itemsize
    if not isinstance(value, str) or len(value) != 4 * ((size + 2) // 3):
        raise ValueError("Invalid token array length")
    raw = b64decode(value, validate=True)
    if len(raw) != size:
        raise ValueError("Invalid token array length")
    array = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    if not np.isfinite(array).all():
        raise ValueError("Token arrays must contain finite values")
    return array


def eligible(state):
    return (getattr(state.policy, "motion_key", None) is not None
            and state.policy.plan_model is not None and state.plan is None
            and not state.stages and not state.demonstrating)


def export_state(state):
    return dict(tick=state.tick, features=encode(state.features, "<f4"),
                history=encode(state.history, "<i8"), valid=encode(state.valid, "u1"),
                last=encode(state.last, "<i8"), instruction=encode(state.instruction, "<f4"),
                rng=state.rng.bit_generator.state)


def read_state(policy, document):
    state = policy.start(np.random.default_rng(0))
    tick = document["tick"]
    if type(tick) is not int or not 0 <= tick <= 100_000:
        raise ValueError("Invalid motion clock")
    features = decode(document["features"], "<f4", state.features.shape)
    history = decode(document["history"], "<i8", state.history.shape)
    valid = decode(document["valid"], "u1", state.valid.shape)
    last = decode(document["last"], "<i8", state.last.shape)
    if (np.any(history < 0) or np.any(history > policy.vocab) or np.any(last < 0)
            or np.any(last > policy.vocab) or np.any(valid > 1)):
        raise ValueError("Invalid motion history")
    state.tick = tick
    state.features = features
    state.history = history
    state.valid = valid.astype(bool)
    state.last = last
    state.instruction = decode(document["instruction"], "<f4", state.instruction.shape)
    state.rng.bit_generator.state = document["rng"]
    return state


def render(policy, request):
    count = request["count"]
    if request["model"] != policy.motion_key or not policy.plan_model:
        raise ValueError("Display motion bundle differs from the Uno model")
    if type(count) is not int or not 0 < count <= MAX_STEPS:
        raise ValueError("Invalid number of motion steps")
    state = read_state(policy, request["state"])
    features = decode(request["features"], "<f4", (count, policy.feature_count))
    if policy.pcm_history:
        speaking = decode(request["speaking"], "u1", (count,))
        if np.any(speaking > 1):
            raise ValueError("Invalid speech activity")
        frames = state.predict_voiced(features, speaking.astype(bool))
    else:
        frames = state.predict(features)
    return dict(model=policy.motion_key, state=export_state(state), frames=encode(frames, "<f4"))


def predict(state, features, speaking, exchange):
    """Commit remote state only after the whole phrase and its clock are valid."""
    count = len(features)
    if not eligible(state) or not 0 < count <= MAX_STEPS:
        return None
    payload = dict(model=state.policy.motion_key, count=count, state=export_state(state),
                   features=encode(features, "<f4"))
    if state.policy.pcm_history:
        payload["speaking"] = encode(speaking, "u1")
    reply = exchange(payload)
    if reply["model"] != state.policy.motion_key:
        raise ValueError("Display replied with the wrong motion model")
    candidate = read_state(state.policy, reply["state"])
    frames = decode(reply["frames"], "<f4", (4 * count, 64))
    retained = max(0, len(state.valid) - count)
    history_kept = all(np.array_equal(getattr(candidate, name)[:retained], getattr(state, name)[count:])
                       for name in ("features", "history", "valid"))
    if (candidate.tick != state.tick + count or not history_kept
            or not np.array_equal(candidate.instruction, state.instruction)
            or np.any(frames < -1) or np.any(frames > 15/16)
            or not np.array_equal(frames*16, np.rint(frames*16))):
        raise ValueError("Invalid display motion continuation")
    state.resume((candidate.history, candidate.features, candidate.valid, candidate.last, state.word_seconds))
    state.tick = candidate.tick
    state.rng.bit_generator.state = candidate.rng.bit_generator.state
    return frames
