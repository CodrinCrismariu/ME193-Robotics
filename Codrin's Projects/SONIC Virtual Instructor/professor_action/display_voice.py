"""Render the selected professor voice beside the display and motion bridge."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
import time

import numpy as np
from scipy.signal import lfilter
import soundfile as sf

from head_display.kimodo_turn import finalize_audio
from head_display.speech_activity import samples_mask
from head_display.vits_voice import DistilledVits
from head_display.voice import digest


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "runs/uno-face/build/capture"


def trim_pocket_padding(audio, rate, complete_sentence):
    """Remove quiet clip edges, preserving low-level consonants and a short pause."""
    # A ten-millisecond RMS window ignores decoder spikes in quiet padding.
    # The threshold is about -64 dBFS for Pocket's signed 16-bit PCM.
    window=round(.01*rate)
    pcm=np.pad(audio.astype("float32"),(0,(-len(audio))%window))
    power=np.mean(pcm.reshape(-1,window)**2,axis=1)
    active=np.flatnonzero(power>21**2)
    if not len(active):
        return audio,0,0
    lead=max(0,int(active[0])*window-round(.065*rate))
    tail=min(len(audio),(int(active[-1])+1)*window+round((.14 if complete_sentence else .065)*rate))
    return audio[lead:tail],lead,len(audio)-tail


def filter_voice(audio, taps):
    """Apply a causal filter at equal RMS, with headroom for the output peaks."""
    original = audio.astype("f8")
    filtered = lfilter(taps, [1.], original)
    # A sum avoids scheduling a threaded BLAS reduction during playback.
    rms_scale = np.sqrt(np.sum(original**2) / max(1., np.sum(filtered**2)))
    peak_scale = 32767. / max(1., np.max(np.abs(filtered)))
    return np.rint(filtered * min(rms_scale, peak_scale)).astype("<i2")


class DisplayVoice:
    def __init__(self, bundle, calibration_dir=CALIBRATION, *, motion_words=False):
        self.calibration_dir = Path(calibration_dir).resolve(strict=True)
        if not (self.calibration_dir / "calibration.npz").is_file():
            raise FileNotFoundError("No professor face calibration in the display directory")
        self.reference_sha = digest(ROOT / "assets/voice/private/reference.wav")
        bundle = Path(bundle).resolve(strict=True)
        self.engine = "piper70"
        self.output_filter = None
        pocket_manifest = bundle / "display-pocket.json"
        if pocket_manifest.is_file():
            from head_display.pocket import Pocket

            receipt = json.loads(pocket_manifest.read_text(encoding="utf8"))
            config = bundle / "config.yaml"
            state = bundle / "voice-state.safetensors"
            executable = bundle / ("pocket-tts.exe" if os.name == "nt" else "pocket-tts")
            files = dict(voice_state=state, model=bundle/"model.safetensors",
                         tokenizer=bundle/"tokenizer.json", runtime=executable, config=config)
            if "output_filter" in receipt["files"]:
                files["output_filter"] = bundle / "output-filter.npz"
            if receipt["reference_sha256"] != self.reference_sha or any(
                digest(path) != receipt["files"][name] for name,path in files.items()
            ):
                raise ValueError("The Pocket bundle or the approved voice reference changed")
            if filter_path := files.get("output_filter"):
                with np.load(filter_path, allow_pickle=False) as coefficients:
                    taps = coefficients["taps"].astype("f8")
                    rate = int(coefficients["sample_rate"])
                if taps.ndim != 1 or not 1 <= len(taps) <= 257 or not np.isfinite(taps).all() or rate <= 0:
                    raise ValueError("Invalid Pocket output filter")
                self.output_filter = (taps, rate, receipt["files"]["output_filter"])
            self.engine = "pocket-full-int8"
            self.model = Pocket(bundle,config=config,state=state,executable=executable,quantize=True,threads=4)
        else:
            self.model = DistilledVits(bundle.parent, bundle, threads=2)
        self.scratch = TemporaryDirectory(prefix="instructor-voice-")
        self.root = Path(self.scratch.name)
        self.lock = Lock()
        self.turns = {}
        self.word_worker = None
        self.word_encoder = None
        try:
            if motion_words:
                from motion.speech_features import Meaning, semantic_encoder_key

                self.meaning = Meaning(threads=2)
                self.word_encoder = semantic_encoder_key()
                self.word_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="display-motion-words")
                self.word_worker.submit(self.encode_motion_words, "Ready.").result()
            with TemporaryDirectory(dir=self.root) as folder:
                self._render(Path(folder), "The first measurement gives us a reference.", True)
        except BaseException:
            self.close()
            raise

    def close(self):
        with self.lock:
            for turn in self.turns.values():
                turn.cleanup()
            self.turns.clear()
            self.scratch.cleanup()
        if self.word_worker is not None:
            self.word_worker.shutdown(wait=True, cancel_futures=True)
        if self.engine == "pocket-full-int8":
            self.model.close()

    def encode_motion_words(self, text):
        from motion.speech_features import estimate_words

        return self.pack_word_vectors(estimate_words(text, .32))

    def pack_word_vectors(self, words):
        vectors = self.meaning.encode(words).astype("<f4", copy=False)
        return b64encode(vectors.tobytes()).decode("ascii")

    def motion_instruction(self, text, word_encoder):
        if not isinstance(text, str) or not 0 < len(text) <= 640:
            raise ValueError("Invalid motion instruction")
        if self.word_worker is None or word_encoder != self.word_encoder:
            return {}
        words = [(0., 0., word) for word in text.split()]
        result = self.word_worker.submit(self.pack_word_vectors, words).result()
        return dict(text=text, encoder=word_encoder, data=result)

    def clip(self, turn, index):
        if not isinstance(turn, str) or not re.fullmatch(r"[a-f0-9]{32}", turn):
            raise ValueError("Invalid speech turn")
        if type(index) is not int or not 0 <= index <= 9999:
            raise ValueError("Invalid speech clip")
        work = self.turns.get(turn)
        if work is None:
            raise FileNotFoundError("Unknown display voice turn")
        return Path(work.name) / str(index)

    def _render(self, folder, text, opening, motion_features=False, word_encoder=None):
        words = (self.word_worker.submit(self.encode_motion_words, text)
                 if self.word_worker is not None and word_encoder == self.word_encoder else None)
        began = time.monotonic()
        trim = None
        applied_filter = None
        if self.engine == "pocket-full-int8":
            audio, rate = self.model.synthesize(text,trim_start=opening)
            complete = text.rstrip("\"'\u201d\u2019)] ").endswith((".", "!", "?"))
            audio,lead,tail = trim_pocket_padding(audio,rate,complete)
            trim = [round(lead/rate,4),round(tail/rate,4)]
            if self.output_filter is not None:
                taps, filter_rate, filter_sha = self.output_filter
                if rate != filter_rate:
                    raise ValueError("Voice filter sample rate differs from Pocket")
                filter_began = time.perf_counter()
                audio = filter_voice(audio, taps)
                applied_filter = dict(output_filter_sha256=filter_sha,
                                      output_filter_s=time.perf_counter()-filter_began)
        else:
            audio, rate = self.model.synthesize(text,trim_start=opening,first_pcm_seconds=0)
        synthesis_s = time.monotonic() - began
        wav = folder / "voice.wav"
        sf.write(wav, audio, rate, subtype="PCM_16")
        info = dict(seconds=len(audio)/rate, wall_s=synthesis_s, engine=self.engine, synthetic=True, spoken_text=text,
                    reference_sha256=self.reference_sha, output_sha256=digest(wav))
        if trim is not None:
            info["padding_trim_s"] = trim
        if applied_filter is not None:
            info.update(applied_filter)
        (folder / "voice.json").write_text(json.dumps(info))
        info["activity"] = samples_mask(audio, rate).tolist()
        if motion_features:
            from head_display.block_runtime import voice_motion_features
            pcm,pcm_rate=sf.read(wav,dtype="int16")
            info["motion_features"] = voice_motion_features(pcm,pcm_rate)
        began_face = time.monotonic()
        finalize_audio(self.calibration_dir, folder, info, 0.)
        info["face_s"] = time.monotonic() - began_face
        if words is not None:
            try:
                info["motion_words"] = dict(encoder=word_encoder, data=words.result())
            except Exception as error:
                info["motion_word_error"] = str(error)
        return info

    def synthesize(self, turn, index, text, opening=False, motion_features=False, word_encoder=None, *, word_times=False):
        if (not isinstance(text,str) or not 0<len(text.strip())<=2048
                or type(opening) is not bool or type(motion_features) is not bool or type(word_times) is not bool
                or (word_encoder is not None and (not motion_features or not isinstance(word_encoder, str)
                    or not re.fullmatch(r"[a-f0-9]{64}", word_encoder)))):
            raise ValueError("Expected a committed phrase and Boolean rendering options")
        with self.lock:
            try:
                target = self.clip(turn, index)
            except FileNotFoundError:
                self.turns[turn] = TemporaryDirectory(dir=self.root, prefix="turn-")
                if len(self.turns) > 8:
                    retired = next(iter(self.turns))
                    self.turns.pop(retired).cleanup()
                target = self.clip(turn, index)
            if target.is_dir():
                receipt = json.loads((target / "receipt.json").read_bytes())
                previous = (receipt["text"], receipt["opening"], receipt["motion_features"], receipt.get("word_encoder"))
                if previous != (text, opening, motion_features, word_encoder) or receipt.get("word_times", False) != word_times:
                    raise ValueError("The speech clip already has different text or rendering options")
                return receipt["info"]
            with TemporaryDirectory(dir=self.turns[turn].name) as workspace:
                staged = Path(workspace) / "ready"
                staged.mkdir()
                info = self._render(staged, text, opening, motion_features, word_encoder)
                if word_times:
                    from head_display.articulation import aligned_spoken_words

                    info["word_times"] = aligned_spoken_words(staged / "voice.wav")
                (staged / "receipt.json").write_text(json.dumps(dict(text=text,opening=opening,
                                                                     motion_features=motion_features, word_encoder=word_encoder, word_times=word_times, info=info)))
                staged.rename(target)
            return info


if __name__=="__main__":
    from argparse import ArgumentParser
    from http.server import ThreadingHTTPServer
    from professor_action.kimodo_bridge import handler

    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--port",type=int,required=True)
    parser.add_argument("--motion-words",action="store_true")
    parser.add_argument("--motion-token-bundle",type=Path)
    args=parser.parse_args()
    motion_policy=None
    if args.motion_token_bundle is not None:
        from head_display.token_runtime import TokenPolicy
        motion_policy=TokenPolicy(args.motion_token_bundle)
    voice=DisplayVoice(args.bundle,motion_words=args.motion_words or motion_policy is not None)
    try:
        with ThreadingHTTPServer(("127.0.0.1",args.port),handler(None,voice,motion_policy=motion_policy)) as server:
            server.serve_forever()
    finally:
        voice.close()
