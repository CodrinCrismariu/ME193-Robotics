"""Find a learned landmark cue on the clock of a committed audio phrase."""
from functools import lru_cache
import json
import math
from pathlib import Path
from zlib import crc32

import numpy as np
import onnxruntime as ort

from head_display.contact_language import KINDS, tokenize

WINDOW = 48
STRIDE = 32
PIECES = 8
BUCKETS = 384
TAGS = ("none", *KINDS)


@lru_cache(maxsize=2048)
def word_pieces(token):
    word = "^" + token + "$"
    trigrams = (word[i:i + 3] for i in range(len(word) - 2))
    return tuple(1 + crc32(gram.encode()) % BUCKETS for gram in trigrams)[:PIECES]


def encode(tokens, vocabulary):
    ids = np.zeros(WINDOW, dtype=np.int64)
    chars = np.zeros((WINDOW, PIECES), dtype=np.int64)
    for i, token in enumerate(tokens[:WINDOW]):
        ids[i] = vocabulary.get(token, 1)
        grams = word_pieces(token)
        chars[i, :len(grams)] = grams
    return ids, chars


class WordCueTagger:
    def __init__(self, folder):
        folder = Path(folder)
        data = json.loads((folder / "reach-word-cues.json").read_text(encoding="utf-8"))
        if data["tags"] != list(TAGS):
            raise ValueError("The landmark classes differ from the cue model")
        self.vocabulary = data["vocabulary"]
        self.threshold = float(data["threshold"])
        self.require_known_word = data.get("require_known_word", False)
        self.authorization = None
        if data.get("strict_phrase_authorization", False):
            from head_display.reach_authorization import PhraseAuthorization
            self.authorization = PhraseAuthorization(folder / "reach-phrase-authorization.npz")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(folder / "reach-word-cues.onnx"), opts, providers=["CPUExecutionProvider"])

    def word_scores(self, words, landmark):
        index = TAGS.index(landmark)
        tokens, owners = [], []
        for i, word in enumerate(words):
            visible = tokenize(word["word"])
            tokens.extend(visible)
            owners.extend([i] * len(visible))
        scores = np.zeros(len(words), dtype=np.float32)
        if not tokens:
            return scores
        # Overlap windows so adjacent words always provide context across a boundary.
        for base in range(0, len(tokens), STRIDE):
            left = max(0, base - (WINDOW - STRIDE) // 2)
            if base + STRIDE >= len(tokens):
                left = max(0, len(tokens) - WINDOW)
            ids, chars = encode(tokens[left:left + WINDOW], self.vocabulary)
            probs = self.net.run(["probs"], {"ids": ids[None], "chars": chars[None]})[0][0]
            end = min(base + STRIDE, len(tokens))
            positions = slice(base - left, end - left)
            selected = probs[positions, index]
            if self.require_known_word:
                selected = selected * (ids[positions] > 1)
            np.maximum.at(scores, np.asarray(owners[base:end]), selected)
        return scores


@lru_cache(maxsize=2)
def open_tagger(folder):
    if not (folder / "reach-word-cues.json").is_file() or not (folder / "reach-word-cues.onnx").is_file():
        return None
    return WordCueTagger(folder)


def select_word(tagger, words, target, threshold):
    scores = tagger.word_scores(words, target)
    for i in np.flatnonzero(scores >= threshold):
        word = words[i]
        start = float(word["start_s"])
        end = float(word["end_s"])
        if not math.isfinite(start) or not math.isfinite(end) or start > end:
            continue
        return dict(index=int(i), word=word["word"], start_s=start, end_s=end,
                    evidence=float(scores[i]), clock_source=word.get("source"),
                    method="learned landmark token tag", landmark=target)
    return None


def spoken_cue(model, parsed, clips, words, threshold=None, *, tagger=None):
    """Search only committed phrases, keeping the supplied PCM word start and end."""
    goals = parsed.get("goals") or {}
    slots = parsed.get("slots")
    if not slots or goals.get("mode") != "reach" or goals.get("intent") != "contact" or parsed.get("error"):
        return None
    target = slots[1]
    if target not in KINDS or not goals.get("contacts"):
        return None
    if tagger is None:
        tagger = open_tagger(model.folder)
        if tagger is None:
            return None
    minimum = tagger.threshold if threshold is None else float(threshold)
    if not 0. < minimum <= 1.:
        return None
    return find_spoken_cue(tagger, target, clips, words, minimum)


def find_spoken_cue(tagger, target, clips, words, threshold):
    seen = set()
    for clip in clips:
        indices = [i for i, word in enumerate(words) if i not in seen
                   and clip["start_s"] - .001 <= word["start_s"] < clip["end_s"] + .001]
        if not indices:
            continue
        seen.update(indices)
        committed = [words[i] for i in indices]
        hit = select_word(tagger, committed, target, threshold)
        if hit and tagger.authorization is not None:
            probability = tagger.authorization.probability([word["word"] for word in committed])
            if probability < tagger.authorization.threshold:
                continue
            hit["phrase_authorization"] = dict(probability=probability, minimum=tagger.authorization.threshold)
        if hit:
            hit["word_index"] = indices[hit.pop("index")]
            return hit
    return None
