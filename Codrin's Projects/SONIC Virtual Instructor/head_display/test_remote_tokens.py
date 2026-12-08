from concurrent.futures import Future
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from head_display.remote_tokens import export_state, predict, render
from head_display.token_runtime import TokenPolicy
from motion.speech_features import estimate_words


BUNDLE = Path(__file__).resolve().parents[1]/"checkpoints/professor-action/state-native"


@pytest.fixture(scope="module")
def policy():
    if not (BUNDLE/"action-tokens.onnx").is_file():
        pytest.skip("Need the selected native motion bundle")
    return TokenPolicy(BUNDLE)


def test_display_phrase_matches_local_continuation_and_silence(policy, tmp_path):
    rng = np.random.default_rng(222)
    local = policy.start(np.random.default_rng(83))
    remote = policy.start(np.random.default_rng(83))
    for index, text in enumerate(("Feedback measures change.", "Try the next measurement.")):
        clips = [tmp_path/f"{index}-{source}" for source in ("local", "remote")]
        for clip in clips:
            clip.mkdir()
        speaking = np.r_[np.ones(8, bool), np.zeros(5, bool), np.ones(7, bool)]
        prosody = rng.uniform(.01,.2,(len(speaking),7)).astype("f4")
        prosody[~speaking] = 0
        words = estimate_words(text,.32)
        vectors = rng.normal(0,.05,(len(words),384)).astype("f4")
        info = dict(word_vectors=vectors,
                    motion_features=dict(rate=24_000, samples=37_920, acoustics=prosody, speaking=speaking))
        ready = Future()
        ready.set_result(info)
        args = (ready, lambda: None, Event())
        control = local.phrase(text,None,clips[0],*args,use_display_words=True)
        result = remote.phrase(text,None,clips[1],*args,use_display_words=True,
                               predict_hosted=lambda features,mask:
                               predict(remote,features,mask,lambda request:render(policy,request)))
        assert np.array_equal(result,control)
        assert export_state(local)==export_state(remote)
        assert local.word_seconds == remote.word_seconds
    assert np.array_equal(local.settle(),remote.settle())


def test_rejected_display_frames_leave_history_and_sampling_intact(policy):
    state = policy.start(np.random.default_rng(370))
    local = policy.start(np.random.default_rng(370))
    features = np.zeros((5,394),"f4")
    speaking = np.ones(len(features),bool)
    first = predict(state,features,speaking,lambda request:render(policy,request))
    assert np.array_equal(local.predict(features),first)
    previous = export_state(state)

    def wrong_frame_count(payload):
        result = render(policy,payload)
        result["frames"] = result["frames"][:-12]
        return result

    with pytest.raises(ValueError,match="array length"):
        predict(state,features,speaking,wrong_frame_count)
    assert export_state(state)==previous
    assert np.array_equal(local.predict(features),state.predict(features))
    assert np.array_equal(local.settle(),state.settle())
