"""Protect quiet consonants when trimming Pocket's generated padding."""
import numpy as np

from professor_action.display_voice import filter_voice, trim_pocket_padding


def test_pocket_keeps_soft_sounds_and_a_longer_sentence_pause():
    rate = 1000
    speech = np.array([24]*30 + [-1400]*70 + [23]*30, dtype="int16")
    audio = np.r_[np.zeros(430, dtype="int16"), speech, np.zeros(580,dtype="int16")]

    for complete_sentence, pause in ((False,65),(True,140)):
        trimmed, lead, tail = trim_pocket_padding(audio,rate,complete_sentence)
        assert lead == 365
        assert tail == 580-pause
        np.testing.assert_array_equal(trimmed[65:65+len(speech)],speech)
        assert len(trimmed) == 65+len(speech)+pause

def test_voice_filter_preserves_the_sample_clock_and_matches_rms():
    seconds = np.arange(24000) / 24000.
    audio = np.rint(2800*np.sin(2*np.pi*175*seconds) +
                    750*np.sin(2*np.pi*4200*seconds)).astype("<i2")
    filtered = filter_voice(audio, np.array([1.2, -.2]))
    assert filtered.dtype == audio.dtype and filtered.shape == audio.shape
    ratio = np.linalg.norm(filtered.astype("f8")) / np.linalg.norm(audio.astype("f8"))
    assert abs(20*np.log10(ratio)) < .02
    limit = np.max(np.abs(filter_voice(np.r_[32000, -32000, 32000].astype("<i2"),
                                       np.array([1., -1.])).astype("i4")))
    assert limit == 32767


def test_semantics_match_per_channel_at_word_centers_and_pauses():
    from motion.speech_features import interpolate_semantics

    centers = np.array([.1, .3, .3, .61, .8])
    times = np.r_[[-.5, .12, .4, .95], centers]
    embedding = np.random.default_rng(193).standard_normal((len(centers), 384)).astype("f4")
    expected = np.column_stack([np.interp(times, centers, row) for row in embedding.T]).astype("f4")
    np.testing.assert_array_equal(interpolate_semantics(times, centers, embedding), expected)


def test_display_word_vectors_require_the_same_encoder_and_finite_shape():
    from base64 import b64encode
    from head_display.streaming import display_word_vectors

    sentence = "A gyro measures angular rate."
    encoder = "a" * 64
    vectors = np.eye(5, 384, dtype="<f4")

    def payload(array, identity=encoder):
        return dict(encoder=identity, data=b64encode(array.tobytes()).decode("ascii"))

    np.testing.assert_array_equal(display_word_vectors(payload(vectors), sentence, encoder), vectors)
    assert display_word_vectors(payload(vectors, "b"*64), sentence, encoder) is None
    assert display_word_vectors(payload(vectors[:-1]), sentence, encoder) is None
    vectors[1, 7] = np.nan
    assert display_word_vectors(payload(vectors), sentence, encoder) is None


def test_display_instruction_vectors_preserve_native_motion_conditioning():
    from types import SimpleNamespace

    from head_display.token_runtime import TokenState

    policy = SimpleNamespace(context=8, vocab=32, clock=False, plan_model=None)
    states = [TokenState(policy, np.random.default_rng(21)) for _ in range(2)]
    prompt = "Explain the sensor, then gesture."
    vectors = np.random.default_rng(42).standard_normal((len(prompt.split()), 384)).astype("f4")

    def encode(words):
        assert [word for _,_,word in words] == prompt.split()
        return vectors

    def unexpected_encode(words):
        raise AssertionError("The same instruction was encoded a second time")

    states[0].condition(prompt, SimpleNamespace(encode=encode))
    states[1].condition(prompt, SimpleNamespace(encode=unexpected_encode), word_vectors=vectors)
    np.testing.assert_array_equal(states[0].instruction, states[1].instruction)


def test_completed_clip_features_reproduce_native_pcm_conditioning(tmp_path):
    from concurrent.futures import Future
    import json
    from threading import Event
    from types import SimpleNamespace

    import soundfile as sf
    from head_display.block_runtime import BlockState,voice_motion_features

    class Capture(BlockState):
        def __init__(self):
            self.policy=SimpleNamespace(pcm_history=True)
            self.word_seconds=.32
            self.blocks=[]

        def predict_voiced(self,features,active):
            self.blocks.append((features.copy(),active.copy()))
            return np.repeat(features[:,:64],4,axis=0)

    meaning=SimpleNamespace(encode=lambda words:np.eye(len(words),384,dtype="f4"))
    pcm_folder,features_folder=(tmp_path/name for name in ("pcm","features"))
    pcm_folder.mkdir()
    features_folder.mkdir()
    rate=24000
    samples=np.zeros(rate*2+257,dtype="<i2")
    for start,end in ((500,14000),(29000,45200)):
        samples[start:end]=(8500*np.sin(np.arange(end-start)*2*np.pi*122/rate)).astype("<i2")
    sf.write(pcm_folder/"voice.wav",samples,rate)
    metadata=voice_motion_features(samples,rate)
    assert any(metadata["speaking"]) and not all(metadata["speaking"])

    def run(folder, info, *, use_display_words=False, encoder=meaning):
        state=Capture()
        finished=Future()
        finished.set_result(info)
        result = state.phrase("The sensor pauses before the next reading.", encoder, folder, finished,
                              lambda:None, Event(), use_display_words=use_display_words)
        return result,state

    pcm_result,pcm_state=run(pcm_folder,{})
    carried,carried_state=run(features_folder,{"motion_features":json.loads(json.dumps(metadata))})
    np.testing.assert_array_equal(pcm_result,carried)
    for pcm,features in zip(pcm_state.blocks,carried_state.blocks,strict=True):
        np.testing.assert_array_equal(pcm[0],features[0])
        np.testing.assert_array_equal(pcm[1],features[1])
    assert pcm_state.word_seconds==carried_state.word_seconds
    assert not (features_folder/"voice.wav").exists()

    def unexpected_encode(words):
        raise AssertionError("The board recomputed valid display vectors")

    info = dict(motion_features=metadata, word_vectors=np.eye(7, 384, dtype="f4"))
    remote, _ = run(features_folder, info, use_display_words=True, encoder=SimpleNamespace(encode=unexpected_encode))
    np.testing.assert_array_equal(remote, pcm_result)
    fallback, _ = run(features_folder, {"motion_features": metadata}, use_display_words=True)
    np.testing.assert_array_equal(fallback, pcm_result)
