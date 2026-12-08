"""Learned authorization of a committed phrase, independent of lexical cue scoring."""
from zlib import crc32

import numpy as np

from head_display.contact_language import tokenize

BUCKETS = 8192


def features(text):
    words = tokenize(text)
    padded = ["<start>", *words, "<end>"]
    counts = {}
    for n in (1,2,3):
        for i in range(len(padded)-n+1):
            k = " ".join(padded[i:i+n]).encode()
            h = crc32(k)
            j = h % BUCKETS
            counts[j] = counts.get(j,0.) + (1. if h & 0x80000000 else -1.)
    for i,word in enumerate(words[:5]):
        h = crc32(f"first {i} {word}".encode())
        j = h % BUCKETS
        counts[j] = counts.get(j,0.) + (1. if h & 0x80000000 else -1.)
    return counts


class PhraseAuthorization:
    def __init__(self, model):
        with np.load(model, allow_pickle=False) as values:
            self.weights = values["weights"]
            self.bias = float(values["bias"])
            self.threshold = float(values["threshold"])
        if self.weights.shape!=(BUCKETS,) or not np.isfinite(self.weights).all() or not np.isfinite(self.bias) or not 0.<self.threshold<=1.:
            raise ValueError("Invalid phrase-authorization bundle")

    def probability(self, words):
        values = features(" ".join(words))
        raw = self.bias + sum(self.weights[i]*value for i,value in values.items())
        return float(1. / (1. + np.exp(-np.clip(raw,-40.,40.))))
